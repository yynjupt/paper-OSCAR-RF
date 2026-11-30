import os
import torch
from torch import Tensor
import torch.nn as nn
from torch.nn import functional as F
from datetime import datetime

import collections.abc
import re

from datasets import DATASETS
from typing import Dict, List, Union

import argparse
from types import SimpleNamespace

try:
    from omegaconf import DictConfig, OmegaConf
except ImportError:
    DictConfig = dict
    OmegaConf = None


np_str_obj_array_pattern = re.compile(r"[SaUO]")


def remove_file(fpath):
    if os.path.exists(fpath):
        os.remove(fpath)


def make_save_dirs(args, dataset):
    date_folder = datetime.now().strftime('%Y-%m-%d')
    result_path = os.path.join(args.result_path, date_folder, dataset)
    checkpoint_path = os.path.join(result_path, 'checkpoints')
    os.makedirs(checkpoint_path, exist_ok=True)
    # print("create output path " + result_path)
    return result_path, checkpoint_path


def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv2d') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('Linear') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('Parameter') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


def get_optimizer(optim_config, parameters):
    if optim_config.optimizer == 'Adam':
        return torch.optim.Adam(parameters, lr=optim_config.lr, weight_decay=optim_config.weight_decay,
                                betas=(0.9, 0.999))
    if optim_config.optimizer == 'AdamW':
        return torch.optim.AdamW(parameters, lr=optim_config.lr, weight_decay=optim_config.weight_decay,
                                 betas=(0.9, 0.999), eps=optim_config.eps)
    elif optim_config.optimizer == 'RMSProp':
        return torch.optim.RMSprop(parameters, lr=optim_config.lr, weight_decay=optim_config.weight_decay)
    elif optim_config.optimizer == 'SGD':
        return torch.optim.SGD(parameters, lr=optim_config.lr, momentum=0.9)
    else:
        return NotImplementedError('Optimizer {} not understood.'.format(optim_config.optimizer))


def get_scheduler(sched_config, optimizer):
    """
    Returns a learning rate scheduler instance.

    Args:
        config:    dict, yaml configuration file imported as dictionary.
        optimizer: torch.optim.optimizer instance, optimizer to be used for training.

    Returns:
        scheduler: torch.optim.lr_scheduler instance, learning rate scheduler to be used for training
                   (None, if the learning rate scheduler is disabled).
    """

    if sched_config.enabled:
        name = sched_config.name
        settings = without_keys(sched_config, ['name', 'enabled'])

        if name == 'ReduceLROnPlateau':
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', verbose=True, **settings)
        elif name == 'CosineAnnealing':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, verbose=False, **settings)
        elif name == 'StepLR':
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, verbose=False, **settings)
        elif name == 'MultiStepLR':
            scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, **settings)
        elif name == 'ExponentialLR':
            scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, verbose=False, **settings)
        elif name == 'WarmupCosine':
            total_steps = 5000 * 322
            warmup_steps = settings.get('warmup_steps', 1000)

            scheduler1 = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=0.0001,
                end_factor=1.0,
                total_iters=warmup_steps
            )

            scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=(total_steps - warmup_steps),
                eta_min=1e-6
            )

            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer,
                schedulers=[scheduler1, scheduler2],
                milestones=[warmup_steps]
            )
        else:
            raise NotImplementedError(f"ERROR: {name} learning rate scheduler is not implemented.\n")
    else:
        scheduler = None

    return scheduler


def without_keys(d: Union[Dict, DictConfig, object], ignore_keys: List[str]) -> Union[Dict, DictConfig]:
    """
    Returns a copy of the dictionary `d` without the keys listed in `ignore_keys`.
    Handles Dict, DictConfig, and argparse.Namespace.
    """
    if hasattr(d, '__dict__') and not isinstance(d, DictConfig):
        d_dict = vars(d)
    else:
        d_dict = d

    if hasattr(d_dict, 'items'):
        d_trim = {k: v for k, v in d_dict.items() if k not in ignore_keys}
    else:
        raise TypeError(f"Expected dict, DictConfig or Namespace, but got {type(d)}")

    if OmegaConf is not None and isinstance(d, DictConfig):
        return OmegaConf.create(d_trim)

    return d_trim


################################################################
def to_device(sample: Dict, device: torch.device = torch.device('cuda')) -> Dict:
    sample_out = {}
    for key, val in sample.items():
        if isinstance(val, torch.Tensor):
            sample_out[key] = val.to(device)
        elif isinstance(val, list):
            new_val = []
            for e in val:
                if isinstance(e, torch.Tensor):
                    new_val.append(e.to(device))
                else:
                    new_val.append(e)
            sample_out[key] = new_val
        else:
            sample_out[key] = val

    return sample_out


def pad_tensor(x, l, pad_value=0):
    """
    Source: https://github.com/VSainteuf/utae-paps/blob/main/src/utils.py
    """

    padlen = l - x.shape[0]
    pad = [0 for _ in range(2 * len(x.shape[1:]))] + [0, padlen]
    return F.pad(x, pad=pad, value=pad_value)


def pad_collate(batch, pad_value=0):
    elem = batch[0]
    elem_type = type(elem)

    # === Case 1: Torch Tensor ===
    if isinstance(elem, Tensor):
        if len(elem.shape) > 0:
            sizes = [e.shape[0] for e in batch]
            m = max(sizes)
            if not all(s == m for s in sizes):
                batch = [pad_tensor(e, m, pad_value=pad_value) for e in batch]
        return torch.stack(batch, 0)

    if (
        elem_type.__module__ == "numpy"
        and elem_type.__name__ not in ["str_", "string_"]
    ):
        if elem_type.__name__ in ("ndarray", "memmap"):
            if np_str_obj_array_pattern.search(elem.dtype.str) is not None:
                raise TypeError(f"Format not managed : {elem.dtype}")
            return pad_collate([torch.as_tensor(b) for b in batch], pad_value=pad_value)
        if elem.shape == ():  # scalar
            return torch.as_tensor(batch)

    # === Case 3: dict mapping ===
    if isinstance(elem, collections.abc.Mapping):
        return {key: pad_collate([d[key] for d in batch], pad_value=pad_value) for key in elem}

    # === Case 4: namedtuple ===
    if isinstance(elem, tuple) and hasattr(elem, "_fields"):
        return elem_type(*(pad_collate(samples, pad_value=pad_value) for samples in zip(*batch)))

    # === Case 5: float ===
    if isinstance(elem, float):
        return torch.tensor(batch, dtype=torch.float64)

    # === Case 6: int ===
    if isinstance(elem, int):
        return torch.tensor(batch)

    # === Case 7: str ===
    if isinstance(elem, str):
        return batch

    # === Case 8: list/tuple sequence ===
    if isinstance(elem, collections.abc.Sequence):
        it = iter(batch)
        elem_size = len(next(it))
        if not all(len(e) == elem_size for e in it):
            raise RuntimeError("each element in list of batch should be of equal size")
        transposed = zip(*batch)
        return [pad_collate(samples, pad_value=pad_value) for samples in transposed]

    raise TypeError(f"Format not managed : {elem_type}")


def get_dataloader(
        config: DictConfig,
        phase: str,
        pin_memory: bool = True,
        drop_last: bool = False,
        use_ddp: bool = False,
        num_workers: int = 4,
) -> torch.utils.data.DataLoader:
    """
    Returns a torch.utils.data.DataLoader instance correctly configured for DDP.
    """

    dset = get_dataset(config, phase)

    variable_seq_length = getattr(dset, 'variable_seq_length', False) and config.training_settings.batch_size > 1
    collate_fn = None
    if variable_seq_length:
        import functools
        collate_fn = functools.partial(pad_collate, pad_value=config.training_settings.pad_value)

    is_train = (phase == 'train')
    if use_ddp:
        sampler = torch.utils.data.distributed.DistributedSampler(
            dset,
            shuffle=is_train
        )

        loader = torch.utils.data.DataLoader(
            dataset=dset,
            batch_size=config.training_settings.batch_size,
            num_workers=0,
            collate_fn=collate_fn,
            pin_memory=pin_memory,
            drop_last=drop_last if is_train else False,
            sampler=sampler,
            shuffle=False
        )
    else:
        loader = torch.utils.data.DataLoader(
            dataset=dset,
            batch_size=config.training_settings.batch_size,
            # num_workers=config.training_settings.num_workers,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=pin_memory,
            drop_last=drop_last,
            shuffle=is_train,
        )

    return loader


def get_dataset(config: DictConfig, phase: str):
    """Returns a torch.utils.data.Dataset instance.
    Cleans Namespace inside config by converting them to DictConfig (preserving attribute access).
    """

    def to_dictconfig(obj):
        if OmegaConf is None:
            return obj
        if isinstance(obj, argparse.Namespace) or isinstance(obj, SimpleNamespace):
            obj = vars(obj)
            obj = {k: to_dictconfig(v) for k, v in obj.items()}
            return OmegaConf.create(obj)
        elif isinstance(obj, dict) and not isinstance(obj, DictConfig):
            obj = {k: to_dictconfig(v) for k, v in obj.items()}
            return OmegaConf.create(obj)
        elif isinstance(obj, DictConfig):
            for k in list(obj.keys()):
                obj[k] = to_dictconfig(obj[k])
            return obj
        else:
            return obj

    def without_keys(d: Union[DictConfig, dict, argparse.Namespace, SimpleNamespace], ignore_keys: List[str]):
        """
        Returns a copy of the configuration object `d` without the keys listed in `ignore_keys`.
        Preserves DictConfig so attribute access still works.
        """
        if OmegaConf is None:
            if isinstance(d, (argparse.Namespace, SimpleNamespace)):
                d = vars(d)
            return {k: v for k, v in d.items() if k not in ignore_keys}

        cleaned = to_dictconfig(d)
        d_trim = {k: cleaned[k] for k in cleaned.keys() if k not in ignore_keys}
        return OmegaConf.create(d_trim)

    assert phase in ['train', 'val', 'train+val', 'test'], \
        f"Invalid phase: {phase}"

    if config.data.dataset not in DATASETS:
        raise NotImplementedError(f'Unknown dataset: {config.data.dataset}\n')

    Dataset = DATASETS[config.data.dataset]

    augment = phase == 'train'

    if hasattr(config.data, 'hdf5_file') and isinstance(config.data.hdf5_file, DictConfig):
        dset = Dataset(
            hdf5_file=config.data.hdf5_file[phase],
            **without_keys(config.data, ['dataset', 'hdf5_file']),
            mask_kwargs=config.mask,
            augment=augment
        )
    else:
        if config.data.dataset == 'pastis':
            dset = Dataset(**without_keys(config.data, ['dataset', 'preprocessed', 'render_occluded_above_p', 'return_cloud_mask']),
                           mask_kwargs=config.mask, augment=augment)
        else:
            dset = Dataset(**without_keys(config.data,
                                          ['dataset', 'preprocessed', 'render_occluded_above_p',
                                           'return_cloud_mask', 'filter_settings', 'crop_settings',
                                           'pe_strategy', 'max_seq_length', 'split', 'channels', 'ifCTHW']))

    return dset
