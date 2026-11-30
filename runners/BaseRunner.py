import argparse
import datetime
import time
import math
import yaml
import os
import traceback

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from abc import ABC, abstractmethod
from tqdm.autonotebook import tqdm

from runners.base.EMA import EMA
from runners.utils import make_save_dirs, get_dataset, get_dataloader, remove_file
from runners.metrics import EvalMetrics, InitializeStats
from torchvision import transforms
from contextlib import nullcontext


trans_scale = transforms.Normalize([0.5], [0.5])


class BaseRunner(ABC):
    def __init__(self, config):
        self.net = None  # Neural Network
        self.optimizer = None  # optimizer
        self.scheduler = None  # scheduler
        self.config = config  # config from configuration file
        self.is_main_process = True if (not self.config.training.use_DDP) or self.config.training.local_rank == 0 else False
        # set training params
        self.global_epoch = 0  # global epoch
        if config.args.sample_at_start:
            self.global_step = -1  # global step
        else:
            self.global_step = 0

        self.topk_checkpoints = {}  # Top K checkpoints

        # initialize model
        self.net, self.optimizer, self.scheduler = self.initialize_model_optimizer_scheduler(self.config)

        self.print_model_summary(self.net)

        # initialize EMA
        self.use_ema = False if not self.config.model.__contains__('EMA') else self.config.model.EMA.use_ema
        if self.use_ema:
            self.ema = EMA(self.config.model.EMA.ema_decay)
            self.start_ema_step = self.config.model.EMA.start_ema_step
            self.ema.register(self.net)

        # load model from checkpoint
        self.load_model_from_checkpoint()

        # initialize DDP
        if self.config.training.use_DDP:
            self.net = DDP(self.net, device_ids=[self.config.training.local_rank],
                           output_device=self.config.training.local_rank,
                           find_unused_parameters=True)
        else:
            self.net = self.net.to(self.config.training.device[0])
        # self.ema.reset_device(self.net)

    # print msg
    def logger(self, msg, **kwargs):
        if self.is_main_process:
            print(msg, **kwargs)

    # save configuration file
    def save_config(self):
        if self.is_main_process:
            from utils import namespace2dict

            save_path = os.path.join(self.config.result.result_path, 'config.yaml')
            save_config = namespace2dict(self.config)
            save_config['training']['device'] = [str(device) for device in self.config.training.device]
            try:
                with open(save_path, 'w', encoding='utf-8') as f:
                    yaml.safe_dump(save_config, f, allow_unicode=True, sort_keys=False)
            except PermissionError as exc:
                self.logger(f"Warning: cannot overwrite config file {save_path}: {exc}")

    def initialize_model_optimizer_scheduler(self, config, is_test=False):
        """
        get model, optimizer, scheduler
        :param args: args
        :param config: config
        :param is_test: is_test
        :return: net: Neural Network, nn.Module;
                 optimizer: a list of optimizers;
                 scheduler: a list of schedulers or None;
        """
        net = self.initialize_model(config)
        optimizer, scheduler = None, None
        if not is_test:
            optimizer, scheduler = self.initialize_optimizer_scheduler(net, config)
        return net, optimizer, scheduler

    # load model, EMA, optimizer, scheduler from checkpoint
    def load_model_from_checkpoint(self):
        model_states = None
        if self.config.model.__contains__('model_load_path') and self.config.model.model_load_path is not None:
            self.logger(f"load model {self.config.model.model_name} from {self.config.model.model_load_path}")
            model_states = torch.load(self.config.model.model_load_path, map_location='cpu')

            self.global_epoch = model_states['epoch']
            self.global_step = model_states['step']
            self.topk_checkpoints = model_states.get('top_train_checkpoints', {})

            # load model
            self.net.load_state_dict(model_states['model'])

            # load ema
            if self.use_ema:
                self.ema.shadow = model_states['ema']
                self.ema.reset_device(self.net)

            # load optimizer and scheduler
            if self.config.args.train:
                if self.config.model.__contains__('optim_sche_load_path') and self.config.model.optim_sche_load_path is not None:
                    optimizer_scheduler_states = torch.load(self.config.model.optim_sche_load_path, map_location='cpu')
                    for i in range(len(self.optimizer)):
                        self.optimizer[i].load_state_dict(optimizer_scheduler_states['optimizer'][i])

                    if self.scheduler is not None:
                        for i in range(len(self.optimizer)):
                            self.scheduler[i].load_state_dict(optimizer_scheduler_states['scheduler'][i])

            print("load model epoch:", self.global_epoch)
        return model_states

    def get_checkpoint_states(self, stage='epoch_end'):
        optimizer_state = []
        for i in range(len(self.optimizer)):
            optimizer_state.append(self.optimizer[i].state_dict())

        scheduler_state = []
        for i in range(len(self.scheduler)):
            scheduler_state.append(self.scheduler[i].state_dict())

        optimizer_scheduler_states = {
            'optimizer': optimizer_state,
            'scheduler': scheduler_state
        }

        model_states = {
            'step': self.global_step,
            'top_train_checkpoints': self.topk_checkpoints,
        }

        if self.config.training.use_DDP:
            model_states['model'] = self.net.module.state_dict()
        else:
            model_states['model'] = self.net.state_dict()

        if stage == 'exception':
            model_states['epoch'] = self.global_epoch
        else:
            model_states['epoch'] = self.global_epoch + 1

        if self.use_ema:
            model_states['ema'] = self.ema.shadow
        return model_states, optimizer_scheduler_states

    # EMA part
    def step_ema(self):
        with_decay = False if self.global_step < self.start_ema_step else True
        if self.config.training.use_DDP:
            self.ema.update(self.net.module, with_decay=with_decay)
        else:
            self.ema.update(self.net, with_decay=with_decay)

    def apply_ema(self):
        if self.use_ema:
            if self.config.training.use_DDP:
                self.ema.apply_shadow(self.net.module)
            else:
                self.ema.apply_shadow(self.net)

    # abstract methods
    @abstractmethod
    def print_model_summary(self, net):
        pass

    @abstractmethod
    def initialize_model(self, config):
        """
        initialize model
        :param config: config
        :return: nn.Module
        """
        pass

    @abstractmethod
    def initialize_optimizer_scheduler(self, net, config):
        """
        initialize optimizer and scheduler
        :param net: nn.Module
        :param config: config
        :return: a list of optimizers; a list of schedulers
        """
        pass

    @abstractmethod
    def loss_fn(self, net, batch, epoch, step, opt_idx=0, stage='train'):
        """
        loss function
        :param net: nn.Module
        :param batch: batch
        :param epoch: global epoch
        :param step: global step
        :param opt_idx: optimizer index, default is 0; set it to 1 for GAN discriminator
        :param stage: train, val, test
        :return: a scalar of loss
        """
        pass

    @abstractmethod
    def sample(self, net, batch):
        """
        sample a single batch
        :param net: nn.Module
        :param batch: batch
        :return:
        """
        pass

    def train(self):
        self.logger(self.__class__.__name__)

        # set log and save destination
        if self.is_main_process:
            result_path, ckpt_path = make_save_dirs(self.config.args, self.config.data.dataset)
            self.config.result = argparse.Namespace(result_path=result_path, ckpt_path=ckpt_path)
            self.logger("save training results to " + result_path)
            self.save_config()  # save configuration file

        use_ddp = self.config.training.use_DDP
        train_loader = get_dataloader(
            self.config, phase='train', pin_memory=True, drop_last=True, use_ddp=use_ddp)

        start_epoch = self.global_epoch
        iters_per_epoch = len(train_loader)

        self.logger(f"Start training {self.config.model.model_name} on {self.config.data.dataset}, "
                    f"{iters_per_epoch} iters per epoch.")

        accumulate_grad_batches = self.config.training.accumulate_grad_batches

        try:
            scaler = torch.amp.GradScaler('cuda')

            for epoch in range(start_epoch, self.config.training.n_epochs):
                if self.global_step >= self.config.training.n_steps:
                    self.logger(f"Reached max steps {self.config.training.n_steps}. Stopping training.")
                    break

                self.global_epoch = epoch
                if use_ddp and hasattr(train_loader.sampler, 'set_epoch'):
                    train_loader.sampler.set_epoch(epoch)

                pbar = tqdm(train_loader, total=iters_per_epoch, smoothing=0.01, disable=not self.is_main_process)
                start_time = time.time()
                train_loss_stats = torch.zeros(2, device=self.config.training.device[0])

                for batch_idx, train_batch in enumerate(pbar):
                    self.net.train()

                    is_update_step = ((batch_idx + 1) % accumulate_grad_batches == 0) or (
                                (batch_idx + 1) == iters_per_epoch)

                    sync_context = self.net.no_sync if (use_ddp and not is_update_step) else nullcontext

                    with sync_context():
                        batch_losses = []

                        for i in range(len(self.optimizer)):
                            with torch.amp.autocast(device_type='cuda'):
                                loss = self.loss_fn(
                                    net=self.net,
                                    batch=train_batch,
                                    epoch=epoch,
                                    step=self.global_step,
                                    opt_idx=i,
                                    stage='train'
                                )

                            batch_losses.append(loss.detach())

                            scaled_loss = loss / accumulate_grad_batches

                            # scaled_loss.backward()
                            scaler.scale(scaled_loss).backward()

                    train_loss_stats[0].add_(batch_losses[0])
                    train_loss_stats[1].add_(1)

                    if is_update_step:
                        for opt in self.optimizer:
                            scaler.unscale_(opt)

                            if self.config.training.gradient_clip_norm:
                                torch.nn.utils.clip_grad_norm_(self.net.parameters(),
                                                               self.config.training.gradient_clip_max_norm)

                            scaler.step(opt)

                            opt.zero_grad(set_to_none=True)

                        scaler.update()

                        for sch in self.scheduler:
                            sch.step()

                        if self.use_ema:
                            self.step_ema()

                        self.global_step += 1

                    if self.is_main_process:
                        current_lr = self.optimizer[0].param_groups[0]['lr']

                        log_str = f'Ep:[{epoch + 1}/{self.config.training.n_epochs}] Step:{self.global_step} LR:{current_lr:.2e}'
                        for i, l in enumerate(batch_losses):
                            log_str += f' Loss-{i + 1}: {l.item():.4f}'

                        pbar.set_description(log_str)

                    if self.global_step >= self.config.training.n_steps:
                        break

                end_time = time.time()
                elapsed_rounded = int(round((end_time - start_time)))
                if use_ddp:
                    dist.all_reduce(train_loss_stats, op=dist.ReduceOp.SUM)

                if self.is_main_process:
                    self.logger(f"Epoch {epoch + 1} training time: {datetime.timedelta(seconds=elapsed_rounded)}")
                    loss_sum, batch_count = train_loss_stats.tolist()
                    average_train_loss = loss_sum / batch_count if batch_count else None
                    if average_train_loss is not None:
                        self.logger(f"Epoch {epoch + 1} average training loss: {average_train_loss:.6f}")

                    should_save = (
                        (epoch + 1) % self.config.training.save_interval == 0
                        or (epoch + 1) == self.config.training.n_epochs
                        or self.global_step >= self.config.training.n_steps
                    )
                    self.save_checkpoint(epoch, average_train_loss, save_latest=should_save)

                if use_ddp:
                    dist.barrier()

        except BaseException as e:
            if self.is_main_process:
                print("exception save model start....")
                print(self.__class__.__name__)
                try:
                    model_states, optimizer_scheduler_states = self.get_checkpoint_states(stage='exception')
                    torch.save(model_states,
                               os.path.join(self.config.result.ckpt_path, f'last_model_exception.pth'))
                    torch.save(optimizer_scheduler_states,
                               os.path.join(self.config.result.ckpt_path, f'last_optim_sche_exception.pth'))
                    print("exception save model success!")
                except Exception as save_e:
                    print(f"Failed to save exception checkpoint: {save_e}")

            print('str(Exception):\t', str(type(e)))
            print('str(e):\t\t', str(e))
            print('traceback.print_exc():')
            traceback.print_exc()
            print('traceback.format_exc():\n%s' % traceback.format_exc())

    def save_checkpoint(self, epoch, average_train_loss=None, final_save_name_base="last", *, save_latest=True):
        top_key = 'top'
        previous_top = self.topk_checkpoints.get(top_key, {})
        should_save_top = (
            average_train_loss is not None
            and self.config.args.save_top
            and average_train_loss < previous_top.get('loss', float('inf'))
        )
        if not (save_latest or should_save_top):
            return

        self.logger("Saving checkpoint...")
        ckpt_path = self.config.result.ckpt_path
        saved_epoch = epoch + 1
        model_states, optimizer_scheduler_states = self.get_checkpoint_states(stage='epoch_end')

        if should_save_top:
            model_states['top_train_checkpoints'] = {
                top_key: {'loss': average_train_loss, 'epoch': saved_epoch}
            }
            torch.save(optimizer_scheduler_states,
                       os.path.join(ckpt_path, f'top_optim_sche_epoch_{saved_epoch}.pth'))
            torch.save(model_states, os.path.join(ckpt_path, f'top_model_epoch_{saved_epoch}.pth'))
            self.topk_checkpoints = model_states['top_train_checkpoints']
            self.logger(
                f"New best training loss: {average_train_loss:.4f}. Saved top checkpoint for epoch {saved_epoch}.")

            previous_epoch = previous_top.get('epoch')
            if previous_epoch is not None and previous_epoch != saved_epoch:
                remove_file(os.path.join(ckpt_path, f'top_model_epoch_{previous_epoch}.pth'))
                remove_file(os.path.join(ckpt_path, f'top_optim_sche_epoch_{previous_epoch}.pth'))

        if save_latest:
            torch.save(model_states, os.path.join(ckpt_path, f'{final_save_name_base}_model.pth'))
            torch.save(optimizer_scheduler_states,
                       os.path.join(ckpt_path, f'{final_save_name_base}_optim_sche.pth'))

            torch.save(model_states, os.path.join(ckpt_path, f'latest_model_{saved_epoch}.pth'))
            torch.save(optimizer_scheduler_states,
                       os.path.join(ckpt_path, f'latest_optim_sche_{saved_epoch}.pth'))

        self.logger("Checkpoint saving complete.")

    @torch.no_grad()
    def test(self):
        if self.use_ema:
            self.apply_ema()

        args_metrics = {
            'masked_metrics': True,  # True： use real cloud mask to maskout the cloud pixels in targets
            'sam_units': 'deg',
            'eval_occluded_observed': True,
            'mae': True, 'rmse': True, 'mse': False, 'ssim': True, 'psnr': True, 'sam': True
        }

        # Get the data loader
        self.config.data.max_seq_length = None
        dset = get_dataset(self.config, phase='test')
        test_loader = torch.utils.data.DataLoader(
            dataset=dset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
            drop_last=False
        )

        compute_metrics = EvalMetrics(args_metrics)
        stats = InitializeStats(args_metrics)
        self.net.eval()
        for test_batch in tqdm(test_loader, leave=False):
            if torch.any(test_batch['masks']):
                test_batch['x'] = trans_scale(test_batch['x'])

                pred_batch = self.sample(self.net, test_batch)

                metrics = compute_metrics(test_batch, pred_batch)

                for key, value in metrics.items():
                    if isinstance(value, (int, float)) and not math.isnan(value):
                        stats[key].update(value)

        # Average metrics over all samples
        for metric in stats.keys():
            stats[metric] = stats[metric].avg

        print('Statistics:\n===========')
        print_stats(stats, compute_metrics)

        return


def print_stats(stats, compute_metrics, print_only_masked=False):
    prefix = compute_metrics.prefix

    if print_only_masked is False:
        print('Metrics computed over all pixels:')
        for k, v in stats.items():
            if 'occluded_input_pixels' in k or 'observed_input_pixels' in k:
                pass
            else:
                metric = k.replace(prefix, '')
                print(f'{metric.upper()}: {v}')

    if compute_metrics.eval_occluded_observed:
        print('\nMetrics computed over all masked input pixels:')
        for k, v in stats.items():
            if 'occluded_input_pixels' in k:
                metric = k.replace(prefix, '').replace('_occluded_input_pixels', '').replace('_images', '')
                print(f'{metric.upper()}: {v}')

        if print_only_masked is False:
            print('\nMetrics computed over all observed input pixels:')
            for k, v in stats.items():
                if 'observed_input_pixels' in k:
                    metric = k.replace(prefix, '').replace('_observed_input_pixels', '').replace('_images', '')
                    print(f'{metric.upper()}: {v}')
