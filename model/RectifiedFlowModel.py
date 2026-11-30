import torch
import torch.nn as nn
import torch.nn.functional as F
from model.base.models import MMDiT


class RectifiedFlowModel(nn.Module):
    def __init__(self, model_config):
        super().__init__()
        self.model_config = model_config

        # --- Model Hyperparameters ---
        model_params = model_config.params

        self.t_dist = model_params.t_dist
        if self.t_dist == "lognorm":
            self.t_sample_loc = getattr(self.model_config.params, 't_sample_loc', 0.0)
            self.t_sample_scale = getattr(self.model_config.params, 't_sample_scale', 1.0)

        # --- Loss and Objective ---
        self.loss_type = model_params.loss_type

        # --- Network (Velocity Function) ---
        self.velocity_fn = MMDiT(**vars(model_params.MMDiTParams))

    def apply(self, weight_init):
        self.velocity_fn.apply(weight_init)
        return self

    def get_parameters(self):
        return self.velocity_fn.parameters()

    def forward(self, x0, date, mask, context=None, eps=1e-6):
        """
        Calculates the training loss for Rectified Flow.
        x0: The ground truth image (target, t=0).
        """
        context = (1. - mask) * x0 if context is None else context

        b, *_, device = *x0.shape, x0.device

        x1 = torch.randn(x0.shape, device=device)

        # Sample t uniformly from [eps, 1.0] for stability near t=0
        if self.t_dist == 'uniform':
            t = torch.rand(b, device=device)
        else:   # 'lognorm' by default
            t = torch.randn(b, device=device) * self.t_sample_scale + self.t_sample_loc
            t = torch.sigmoid(t)

        t = t * (1.0 - eps) + eps

        return self.p_losses(x0, x1, date, mask, context, t)

    def p_losses(self, x0, x1, date, mask, context, t):
        """
        Calculates the loss based on the Rectified Flow framework.
        """
        # create x_t and velocity given t sampled from [0, 1]
        x_t, velocity = self.q_sample(x0=x0, x1=x1, t=t)

        x_in = x_t * mask + (1. - mask) * x0

        # The network predicts x0
        prediction = self.velocity_fn(x_in, t=t, date=date, cond=context)
        target = x0     # or target = velocity

        prediction = prediction.float()
        target = target.float()
        if mask is not None:
            mask = mask.float()

        if self.loss_type == 'l1':
            loss = (target - prediction).abs().mean()

        elif self.loss_type == 'mask_l1':
            loss = torch.sum(mask * (target - prediction).abs()) / (torch.sum(mask) + 1e-8)

        elif self.loss_type == 'l2':
            loss = F.mse_loss(target, prediction)

        elif self.loss_type == 'mask_l2':
            pixel_loss = F.mse_loss(target, prediction, reduction='none')
            loss = torch.sum(mask * pixel_loss) / (torch.sum(mask) + 1e-8)

        return loss

    def q_sample(self, x0, x1, t):
        """
        Generate a sample x_t on the straight path between x1 (t=1) and x0 (t=0).
        This is the deterministic forward process.
        """
        with torch.amp.autocast(device_type='cuda', enabled=False):
            x0_f = x0.float()
            x1_f = x1.float()
            t_f = t.float()

            t_reshaped = t_f.view(-1, *([1] * (x0_f.dim() - 1)))

            xt = t_reshaped * x1_f + (1. - t_reshaped) * x0_f

            # The target for the network is the constant velocity vector
            velocity = x1_f - x0_f

            return xt, velocity

    @torch.no_grad()
    def sample(self, x_obs, date, mask, context=None):
        x1 = torch.randn(x_obs.shape, device=x_obs.device)

        b, *_, device = *x_obs.shape, x_obs.device
        t = torch.ones((b,), device=device, dtype=torch.float32)
        x_in = x1 * mask + (1. - mask) * x_obs

        # 2. Predict x0
        predicted_x0 = self.velocity_fn(x_in, t=t, cond=context, date=date)

        return predicted_x0.clamp(-1., 1.)
