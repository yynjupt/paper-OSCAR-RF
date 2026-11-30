import math

import torch
from torch import Tensor

from Register import Registers
from model.RectifiedFlowModel import RectifiedFlowModel
from runners.BaseRunner import BaseRunner
from runners.utils import weights_init, get_optimizer, get_scheduler, to_device
from typing import Any, Dict, Tuple, Union


@Registers.runners.register_with_name('RFRunner')
class RFRunner(BaseRunner):
    def __init__(self, config):
        super().__init__(config)

    def initialize_model(self, config):
        if config.model.model_type in ["rectified_flow", "RectifiedFlow", "RectifiedFlowModel"]:
            net = RectifiedFlowModel(config.model).to(config.training.device[0])
        else:
            raise ValueError(f"Unsupported model type after cleanup: {config.model.model_type}")
        net.apply(weights_init)
        return net

    def print_model_summary(self, net):
        def get_parameter_number(model):
            total_num = sum(p.numel() for p in model.parameters())
            trainable_num = sum(p.numel() for p in model.parameters() if p.requires_grad)
            return total_num, trainable_num

        total_num, trainable_num = get_parameter_number(net)
        self.logger("Total Number of parameter: %.2fM" % (total_num / 1e6))
        self.logger("Trainable Number of parameter: %.2fM" % (trainable_num / 1e6))

    def initialize_optimizer_scheduler(self, net, config):
        optimizer = get_optimizer(config.model.optimizer, net.get_parameters())
        scheduler = get_scheduler(config.model.lr_scheduler, optimizer)
        return [optimizer], [scheduler]

    def loss_fn(self, net, batch, epoch, step, opt_idx=0, stage='train'):
        x0 = batch['y']
        date = batch['position_days']
        mask = batch['masks']
        cond = batch['cond']

        x0 = x0.to(self.config.training.device[0])
        cond = cond.to(self.config.training.device[0])
        date = date.to(self.config.training.device[0])
        mask = mask.to(self.config.training.device[0])

        return net(x0, date, mask, cond)

    @torch.no_grad()
    def sample(self, net, batch):

        batch = to_device(batch, self.config.training.device[0])
        y_pred = self.impute_subsequence(net, batch)

        return y_pred.cpu()

    @torch.no_grad()
    def impute_subsequence(self, net, batch: Dict[str, Any], temporal_window=15) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        """
        Sliding-window imputation of satellite image time series using Rectified Flow.

        Assumption: `batch` consists of a single sample.
        """
        x = batch['x']
        cond = batch['cond']
        date = batch['position_days']
        mask = batch['masks']
        device = self.config.training.device[0]

        B, seq_length, C, H, W = x.shape
        y_pred: Tensor

        # Pad the sequence with zeros
        if seq_length < temporal_window:
            pad = torch.zeros(
                (B, temporal_window - seq_length, C, H, W), device=device)
            x_pad = torch.cat([x, pad], dim=1)  # x1 and mask need to do the padding
            mask_pad = torch.cat([mask, pad[:, :, :1, :, :]], dim=1)
            pad = torch.zeros((B, temporal_window - seq_length), device=device)
            date_pad = torch.cat([date, pad], dim=1)
            pad = torch.zeros(
                (B, temporal_window - seq_length, cond.shape[2], H, W), device=device
            )
            cond_pad = torch.cat([cond, pad], dim=1)
            y_pred = net.sample(x_pad, date_pad, mask_pad, context=cond_pad)
            y_pred = y_pred[:, :seq_length]

        elif seq_length == temporal_window:
            # Process the entire sequence in one go
            y_pred = net.sample(x, date, mask, context=cond)

        else:
            t_start = 0
            t_end = temporal_window
            t_max = x.shape[1]
            cloud_coverage = torch.mean(batch['masks'], dim=(0, 2, 3, 4))
            reached_end = False

            while not reached_end:
                y_pred_chunk = net.sample(x[:, t_start:t_end], date[:, t_start:t_end],
                                          mask[:, t_start:t_end], context=cond[:, t_start:t_end])

                if t_start == 0:
                    # Initialize the full-length output sequence
                    B, T, _, H, W = x.shape
                    C = y_pred_chunk.shape[2]
                    y_pred = torch.zeros((B, T, C, H, W), device=device)
                    y_pred[:, t_start:t_end] = y_pred_chunk

                    # Move the temporal window
                    t_start_old = t_start
                    t_end_old = t_end
                    t_start, t_end = move_temporal_window_next(t_start, t_max, temporal_window, cloud_coverage)
                else:
                    # Find the indices of those frames that have been processed by both the previous and the current
                    # temporal window
                    t_candidates = torch.Tensor(
                        list(set(torch.arange(t_start_old, t_end_old).tolist()) & set(
                            torch.arange(t_start, t_end).tolist()))
                    ).long().to(device)

                    # Find the frame for which the difference between the previous and the current prediction is
                    # the lowest:
                    # use this frame to switch from the previous imputation results to the current imputation results
                    error = torch.mean(
                        torch.abs(y_pred[:, t_candidates] - y_pred_chunk[:, t_candidates - t_start]),
                        dim=(0, 2, 3, 4)
                    )
                    t_switch = error.argmin().item() + t_start
                    y_pred[:, t_switch:t_end] = y_pred_chunk[:, (t_switch - t_start)::]

                    if t_end == t_max:
                        reached_end = True
                    else:
                        # Move the temporal window
                        t_start_old = t_start
                        t_end_old = t_end
                        t_start, t_end = move_temporal_window_next(
                            t_start_old, t_max, temporal_window, cloud_coverage
                        )

        # print("x shape = {0}, mask shape = {1}, y_pred shape = {2}".format(x.shape, mask.shape, y_pred.shape))
        y_pred = (1. - mask) * x + mask * y_pred
        y_pred = (y_pred / 2 + 0.5).clamp(0, 1)

        return y_pred

def move_temporal_window_end(t_max: int, temporal_window: int) -> Tuple[int, int]:
    """
    Moves the temporal window for evaluation such that the last frame of the temporal window coincides with the
    last frame of the image sequence.

    Args:
        t_max:              int, sequence length of the image sequence
        temporal_window:    int, length of the subsequence passed to U-TILISE for processing

    Returns:
        t_start:            int, frame index, start of the subsequence
        t_end:              int, frame index, end of the subsequence
    """

    t_start = t_max - temporal_window
    t_end = t_max

    return t_start, t_end


def move_temporal_window_next(
        t_start: int, t_max: int, temporal_window: int, cloud_coverage: Tensor
) -> Tuple[int, int]:
    """
    Moves the temporal window for evaluation by half of the temporal window size (= stride).
    If the first frame within the new temporal window is cloudy (cloud coverage above 10%), the temporal window is
    shifted by at most half the stride (backward or forward) such that the first frame is as least cloudy as
    possible.

    Args:
        t_start:            int, frame index, start of the subsequence for processing
        t_max:              int, frame index, t_max - 1 is the last frame of the subsequence for processing
        temporal_window:    int, length of the subsequence passed to U-TILISE for processing
        cloud_coverage:     torch.Tensor, (T,), cloud coverage [-] per frame

    Returns:
        t_start:            int, frame index, start of the subsequence
        t_end:              int, frame index, end of the subsequence
    """

    stride = temporal_window // 2
    t_start += stride

    if t_start + temporal_window > t_max:
        # Reduce the stride such that the end of the temporal window coincides with the end of the entire sequence
        t_start, t_end = move_temporal_window_end(t_max, temporal_window)
    else:
        # Check if the start of the next temporal window is mostly cloud-free
        if cloud_coverage[t_start] <= 0.1:
            # Keep the default stride and ensure that the temporal window does not exceed the sequence length
            t_end = t_start + temporal_window
            if t_end > t_max:
                t_start, t_end = move_temporal_window_end(t_max, temporal_window)
        else:
            # Find the least cloudy frame within [t_start + stride - dt, t_start + stride + dt]
            dt = math.ceil(stride / 2)
            left = max(0, t_start - dt)
            right = min(t_start + dt + 1, t_max)

            # Frame(s) with the lowest cloud coverage within [t_start + stride - dt, t_start + stride + dt]
            t_candidates = (cloud_coverage[left:right] == cloud_coverage[left:right].min()).nonzero(as_tuple=True)[
                               0] + left

            # Take the frame closest to the standard stride
            t_start = t_candidates[torch.abs(t_candidates - t_start).argmin()].item()

            # Ensure that the temporal window does not exceed the sequence length
            t_end = t_start + temporal_window
            if t_end > t_max:
                t_start, t_end = move_temporal_window_end(t_max, temporal_window)

    return t_start, t_end
