import torch
import torch.nn as nn
import numpy as np
import math
from einops import rearrange


# def modulate(x, shift, scale, T):   # x [B*L, N, D], shift/scale [B, D], L=15
#     N, M = x.shape[-2], x.shape[-1]
#     B = scale.shape[0]
#     x = rearrange(x, '(b t) n m-> b (t n) m', b=B, t=T, n=N, m=M)   # [B, L*N, D]
#     x = x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
#     x = rearrange(x, 'b (t n) m-> (b t) n m', b=B, t=T, n=N, m=M)
#     return x


def modulate(x, shift, scale, T):  # x [B*L, N, D], shift/scale [B, D], L=15
    N, M = x.shape[-2], x.shape[-1]
    B = scale.shape[0]

    original_dtype = x.dtype

    x = x.to(torch.float32)
    shift = shift.to(torch.float32)
    scale = scale.to(torch.float32)

    x = rearrange(x, '(b t) n m -> b (t n) m', b=B, t=T, n=N, m=M)  # [B, L*N, D]

    x = x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    x = rearrange(x, 'b (t n) m -> (b t) n m', b=B, t=T, n=N, m=M)
    x = x.to(original_dtype)

    return x


#################################################################################
#                   Embedding Layers for Timesteps and Timestamps               #
#################################################################################
class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    Optimized for continuous timesteps t in [0, 1].
    """

    def __init__(self, hidden_size, frequency_embedding_size=256, scaling_factor=1000):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size
        self.scaling_factor = scaling_factor

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        """
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_scaled = t * self.scaling_factor

        t_freq = self.timestep_embedding(t_scaled, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class DateEmbedder(nn.Module):
    """
    Modified from https://github.com/VSainteuf/utae-paps/blob/main/src/backbones/positional_encoding.py
    """
    def __init__(self, d: int, T: int = 10000, repeat: int | None = None, offset: int = 0):
        super().__init__()
        self.d = d
        self.T = T
        self.repeat = repeat
        self.denom = torch.pow(
            T, 2 * torch.div(torch.arange(offset, offset + d).float(), 2, rounding_mode='floor') / d
        )

    def forward(self, dates):

        self.denom = self.denom.to(dates.device)

        # B x T x C, where B is equal to batch_size * H * W
        sinusoid_table = (
            dates[:, :, None] / self.denom[None, None, :]
        )
        sinusoid_table[:, :, 0::2] = torch.sin(sinusoid_table[:, :, 0::2])  # dim 2i
        sinusoid_table[:, :, 1::2] = torch.cos(sinusoid_table[:, :, 1::2])  # dim 2i+1

        if self.repeat is not None:
            sinusoid_table = torch.cat(
                [sinusoid_table for _ in range(self.repeat)], dim=-1
            )

        return sinusoid_table


#################################################################################
#                   Sine/Cosine Positional Embedding Functions                  #
#################################################################################
# https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py

def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1)  # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000 ** omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out)  # (M, D/2)
    emb_cos = np.cos(out)  # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb


#################################################################################
#                 FinalLayer to project patch embeddings into images            #
#################################################################################
class FinalLayer(nn.Module):
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, t_emb, num_frames):
        shift, scale = self.adaLN_modulation(t_emb).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale, num_frames)
        x = self.linear(x)
        return x


#################################################################################
#              A light-weight CNN Decoder to alleviate patching shallows        #
#################################################################################
class CNNDecoder(nn.Module):
    def __init__(self, in_channels, out_channels, hidden_dim=64, time_emb_dim=None):
        super().__init__()

        if time_emb_dim is not None:
            self.time_mlp = nn.Sequential(
                nn.SiLU(),
                nn.Linear(time_emb_dim, hidden_dim * 2)
            )
        else:
            self.time_mlp = None

        self.block1_pad = nn.ReflectionPad2d(1)
        self.block1_conv = nn.Conv2d(in_channels, hidden_dim, kernel_size=3)
        self.block1_gn = nn.GroupNorm(8, hidden_dim)

        self.block2_pad = nn.ReflectionPad2d(1)
        self.block2_conv = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3)
        self.block2_gn = nn.GroupNorm(8, hidden_dim)

        self.out_pad = nn.ReflectionPad2d(1)
        self.out_conv = nn.Conv2d(hidden_dim, out_channels, kernel_size=3)

        self.act = nn.SiLU()

    def forward(self, x, t_emb=None):
        # --- Block 1 (Feature Extraction) ---
        h = self.block1_pad(x)
        h = self.block1_conv(h)
        h = self.block1_gn(h)

        # --- Time Injection (AdaGN Style) ---
        if self.time_mlp is not None and t_emb is not None:
            T = x.shape[0] // t_emb.shape[0]
            # repeat_interleave: [B, time_emb_dim] => [B*T, time_emb_dim]
            t_emb_expanded = t_emb.repeat_interleave(T, dim=0)  # (B*T, M)

            # Project time: (N, M) -> (N, C_hidden * 2)
            time_scale_shift = self.time_mlp(t_emb_expanded)
            # Unsqueeze for broadcasting: (N, C*2, 1, 1)
            time_scale_shift = time_scale_shift.unsqueeze(-1).unsqueeze(-1)
            # Split into scale (gamma) and shift (beta)
            scale, shift = time_scale_shift.chunk(2, dim=1)

            # Modulate features: h = h * (1 + scale) + shift
            h = h * (1 + scale) + shift

        h = self.act(h)

        # --- Block 2 (Refinement) ---
        h = self.block2_pad(h)
        h = self.block2_conv(h)
        h = self.block2_gn(h)
        h = self.act(h)

        # --- Output ---
        return self.out_conv(self.out_pad(h)).float()
