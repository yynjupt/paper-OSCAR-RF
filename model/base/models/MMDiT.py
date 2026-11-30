import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from timm.models.vision_transformer import PatchEmbed, Mlp
from einops import rearrange, reduce, repeat

from model.base.models.modules import (
    TimestepEmbedder,
    DateEmbedder,
    FinalLayer,
    CNNDecoder,
    modulate,
    get_2d_sincos_pos_embed,
    get_1d_sincos_pos_embed_from_grid
)


class JointAttention(nn.Module):

    def __init__(self, hidden_size, num_heads, qk_norm=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim ** -0.5
        self.use_qk_norm = qk_norm

        # Attention dropout
        self.attn_drop = attn_drop

        # QKV Projections
        self.qkv_x = nn.Linear(hidden_size, hidden_size * 3, bias=True)
        self.proj_x = nn.Linear(hidden_size, hidden_size)

        self.qkv_c = nn.Linear(hidden_size, hidden_size * 3, bias=True)
        self.proj_c = nn.Linear(hidden_size, hidden_size)

        self.proj_drop = nn.Dropout(proj_drop)

        # if self.use_qk_norm:
        #     self.q_norm_x = nn.RMSNorm(hidden_size, elementwise_affine=False)
        #     self.k_norm_x = nn.RMSNorm(hidden_size, elementwise_affine=False)
        #     self.q_norm_c = nn.RMSNorm(hidden_size, elementwise_affine=False)
        #     self.k_norm_c = nn.RMSNorm(hidden_size, elementwise_affine=False)
        if self.use_qk_norm:
            self.norm_q_x = nn.LayerNorm(self.head_dim, elementwise_affine=True)
            self.norm_k_x = nn.LayerNorm(self.head_dim, elementwise_affine=True)
            self.norm_q_c = nn.LayerNorm(self.head_dim, elementwise_affine=True)
            self.norm_k_c = nn.LayerNorm(self.head_dim, elementwise_affine=True)

    def forward(self, x, c):
        # Input: [Batch_Axis, Context_Length, Dim]
        B_axis, L_x, D = x.shape
        _, L_c, _ = c.shape

        # 1. QKV Project
        qkv_x = self.qkv_x(x)
        qkv_c = self.qkv_c(c)

        # 2. Split Heads: [B, L, 3*H*D] -> 3 * [B, H, L, D_head]
        q_x, k_x, v_x = rearrange(qkv_x, 'b l (t h d) -> t b h l d', t=3, h=self.num_heads)
        q_c, k_c, v_c = rearrange(qkv_c, 'b l (t h d) -> t b h l d', t=3, h=self.num_heads)

        # 2. Apply QK-Norm (RMSNorm)
        if self.use_qk_norm:
            q_x = self.norm_q_x(q_x)
            k_x = self.norm_k_x(k_x)
            q_c = self.norm_q_c(q_c)
            k_c = self.norm_k_c(k_c)

        # 2. Concatenate (Joint Attention)
        q = torch.cat([q_x, q_c], dim=2)
        k = torch.cat([k_x, k_c], dim=2)
        v = torch.cat([v_x, v_c], dim=2)

        x_c_attn = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.attn_drop if self.training else 0.0
        )

        # 4. Split & Project
        x_attn = x_c_attn[:, :, :L_x, :]
        c_attn = x_c_attn[:, :, L_x:, :]

        # Reshape back and project
        x_out = self.proj_drop(self.proj_x(rearrange(x_attn, 'b h l d -> b l (h d)')))
        c_out = self.proj_drop(self.proj_c(rearrange(c_attn, 'b h l d -> b l (h d)')))

        return x_out, c_out


class TemporalMMDiTBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 3 * hidden_size))
        self.adaLN_modulation_context = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 3 * hidden_size))

        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.norm_context = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

        self.attn = JointAttention(hidden_size, num_heads, qk_norm=True, attn_drop=attn_drop, proj_drop=proj_drop)

    def forward(self, x, c, t_emb):
        """
        x, c: [Batch*Seq, N_img, Dim] -> [K, N, D]
        """
        K, N, D = x.shape
        B = t_emb.shape[0]
        T = K // B

        shift_x, scale_x, gate_x = self.adaLN_modulation(t_emb).chunk(3, dim=1)
        shift_c, scale_c, gate_c = self.adaLN_modulation_context(t_emb).chunk(3, dim=1)

        x_skip = x
        c_skip = c

        # 2. Norm & Modulate
        x_norm = modulate(self.norm(x), shift_x, scale_x, T)
        c_norm = modulate(self.norm_context(c), shift_c, scale_c, T)

        # 3. Reshape for Temporal Interaction [B*N, T, D]
        x_norm = rearrange(x_norm, '(b t) n d -> (b n) t d', b=B, t=T)
        c_norm = rearrange(c_norm, '(b t) n d -> (b n) t d', b=B, t=T)

        # 4. Joint Attention
        x_res, c_res = self.attn(x_norm, c_norm)

        # 5. Gate & Residual
        gate_x = repeat(gate_x, 'b d -> (b n) 1 d', n=N)
        gate_c = repeat(gate_c, 'b d -> (b n) 1 d', n=N)

        x_res = rearrange(x_res * gate_x, '(b n) t d -> (b t) n d', b=B)
        c_res = rearrange(c_res * gate_c, '(b n) t d -> (b t) n d', b=B)

        x = x_skip + x_res
        c = c_skip + c_res

        return x, c


class SpatialMMDiTBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 3 * hidden_size))
        self.adaLN_modulation_context = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 3 * hidden_size))

        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.norm_context = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

        self.attn = JointAttention(hidden_size, num_heads, qk_norm=True, attn_drop=attn_drop, proj_drop=proj_drop)

    def forward(self, x, c, t_emb):
        K, N, D = x.shape
        B = t_emb.shape[0]
        T = K // B

        shift_x, scale_x, gate_x = self.adaLN_modulation(t_emb).chunk(3, dim=1)
        shift_c, scale_c, gate_c = self.adaLN_modulation_context(t_emb).chunk(3, dim=1)

        x_skip = x
        c_skip = c

        x_norm = modulate(self.norm(x), shift_x, scale_x, T)
        c_norm = modulate(self.norm_context(c), shift_c, scale_c, T)

        x_res, c_res = self.attn(x_norm, c_norm)

        # Gate & Residual
        gate_x = repeat(gate_x, 'b d -> (b t) 1 d', t=T)
        gate_c = repeat(gate_c, 'b d -> (b t) 1 d', t=T)

        x = x_skip + x_res * gate_x
        c = c_skip + c_res * gate_c

        return x, c


class DualAttention(nn.Module):
    """
    A DualAttention block made up of:
    1. A Temporal MM-DiT block
    2. A Spatial MM-DiT block
    3. A Feed Forward Network (MLP)
    """
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, dropout=0.1, attn_drop=0., proj_drop=0.1):
        super().__init__()
        self.TemporalBlock = TemporalMMDiTBlock(hidden_size, num_heads, attn_drop, proj_drop)
        self.SpatialBlock = SpatialMMDiTBlock(hidden_size, num_heads, attn_drop, proj_drop)
        self.mlp_ratio = mlp_ratio

        # --- 1. Modulation (AdaLN) ---
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 3 * hidden_size, bias=True)
        )

        self.adaLN_modulation_context = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 3 * hidden_size, bias=True)
        )

        # --- 2. Norms (Separate) ---
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")

        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim,
                       act_layer=approx_gelu, drop=dropout)

        self.norm_context = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.mlp_context = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim,
                               act_layer=approx_gelu, drop=dropout)

    def forward(self, x, cond, t_emb, num_frames):
        '''
        x: [B*L, N, M]
        cond: [B*L, N, M]
        '''
        K, N, D = x.shape
        T = num_frames
        B = K // T

        shift_mlp_x, scale_mlp_x, gate_mlp_x = self.adaLN_modulation(t_emb).chunk(3, dim=1)

        shift_mlp_c, scale_mlp_c, gate_mlp_c = self.adaLN_modulation_context(t_emb).chunk(3, dim=1)

        # Dual-Dimension Attention
        x, cond = self.TemporalBlock(x, cond, t_emb)
        x, cond = self.SpatialBlock(x, cond, t_emb)

        x_norm = modulate(self.norm(x), shift_mlp_x, scale_mlp_x, T)
        c_norm = modulate(self.norm_context(cond), shift_mlp_c, scale_mlp_c, T)

        x_mlp = self.mlp(x_norm)
        x_mlp = rearrange(x_mlp, '(b t) n d-> b (t n) d', b=B, t=T, n=N, d=D)
        x_mlp = gate_mlp_x.unsqueeze(1) * x_mlp
        x_mlp = rearrange(x_mlp, 'b (t n) d-> (b t) n d', b=B, t=T, n=N, d=D)
        x = x + x_mlp

        c_mlp = self.mlp(c_norm)
        c_mlp = rearrange(c_mlp, '(b t) n d-> b (t n) d', b=B, t=T, n=N, d=D)
        c_mlp = gate_mlp_c.unsqueeze(1) * c_mlp
        c_mlp = rearrange(c_mlp, 'b (t n) d-> (b t) n d', b=B, t=T, n=N, d=D)
        cond = cond + c_mlp

        return x, cond


class MMDiT(nn.Module):
    def __init__(self,
                 input_size=32,       # Input size (e.g. 32x32)
                 patch_size=2,
                 num_frames=15,       # Number of sequence length
                 in_channels=10,      # Channels of optical images
                 cond_in_channels=3,  # Channels of SAR images
                 hidden_size=1152,    # Dimension of the model
                 depth=4,             # Number of blocks
                 num_heads=16,
                 mlp_ratio=4.0,
                 input_mask=False,
                 decoder_dim=64,
                 dropout=0.1,
                 attn_drop=0.,
                 proj_drop=0.1):
        super().__init__()

        self.in_channels = in_channels+1 if input_mask else in_channels
        self.out_channels = in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.cond_in_channels = cond_in_channels
        self.decoder_dim = decoder_dim

        # 1. Image Patch Embedding
        self.x_embedder = PatchEmbed(input_size, patch_size, self.in_channels, hidden_size, bias=True)
        self.cond_embedder = PatchEmbed(input_size, patch_size, cond_in_channels, hidden_size, bias=True)
        num_patches = self.x_embedder.num_patches

        # 2. Positional Embedding (Learnable)
        num_patches = (input_size // patch_size) ** 2
        # self.pos_embed = nn.Parameter(torch.randn(1, num_patches, hidden_size) * 0.02)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)

        # 3. 3. Date Embedding
        self.date_embedder = DateEmbedder(hidden_size, T=10000)
        self.num_frames = num_frames
        self.time_embed = nn.Parameter(torch.zeros(1, num_frames, hidden_size), requires_grad=False)
        self.time_drop = nn.Dropout(p=0)

        # 4. Timestep Embedder
        self.t_embedder = TimestepEmbedder(hidden_size)

        # 4. MM-DiT Blocks
        self.blocks = nn.ModuleList([
            DualAttention(hidden_size,
                          num_heads,
                          mlp_ratio=mlp_ratio,
                          dropout=dropout,
                          attn_drop=attn_drop,
                          proj_drop=proj_drop)
            for _ in range(depth)
        ])

        # 5. Final Layer (Scale/Shift + Linear)
        self.final_layer = FinalLayer(hidden_size, patch_size, out_channels=decoder_dim)

        self.cnn_decoder = CNNDecoder(
            in_channels=decoder_dim,
            out_channels=self.out_channels,
            hidden_dim=decoder_dim,
            time_emb_dim=hidden_size
        )

        self.initialize_weights()

    def initialize_weights(self):
        # 1. General Initialization (Xavier Uniform for Linear, Constant for Bias)
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, (nn.LayerNorm, nn.GroupNorm)):
                if module.weight is not None:
                    nn.init.constant_(module.weight, 1.0)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        # 2. Position Embeddings (Fixed Sin-Cos, Frozen)
        # Initialize (and freeze) pos_embed by sin-cos embedding:
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # Initialize Time/Frame Embeddings
        grid_num_frames = np.arange(self.num_frames, dtype=np.float32)
        time_embed = get_1d_sincos_pos_embed_from_grid(self.pos_embed.shape[-1], grid_num_frames)
        if hasattr(self, 'time_pos_embed'):
            self.time_pos_embed.data.copy_(torch.from_numpy(time_embed).float().unsqueeze(0))

        # 3. Input Embeddings (Optical & SAR)
        # Initialize x_embedder (Optical) like nn.Linear
        w_x = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w_x.view([w_x.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)

        # Initialize cond_embedder (SAR Context) like nn.Linear
        if hasattr(self, 'cond_embedder'):
            w_c = self.cond_embedder.proj.weight.data
            nn.init.xavier_uniform_(w_c.view([w_c.shape[0], -1]))
            nn.init.constant_(self.cond_embedder.proj.bias, 0)

        # 4. Condition Embeddings (Timestep & Date)
        for layer in self.t_embedder.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=0.02)
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0)

        # Initialize Date Embedder MLP
        if hasattr(self, 'date_embedder') and hasattr(self.date_embedder, 'mlp'):
            for layer in self.date_embedder.mlp:
                if isinstance(layer, nn.Linear):
                    nn.init.normal_(layer.weight, std=0.02)

        # 5. MM-DiT Zero-Init Strategy (Crucial for convergence)
        for block in self.blocks:
            targets_to_init = [block]

            if hasattr(block, 'TemporalBlock'): targets_to_init.append(block.TemporalBlock)
            if hasattr(block, 'SpatialBlock'): targets_to_init.append(block.SpatialBlock)

            for target in targets_to_init:
                # Zero-out AdaLN for Optical Image (x)
                if hasattr(target, 'adaLN_modulation'):
                    if isinstance(target.adaLN_modulation, nn.Sequential):
                        nn.init.constant_(target.adaLN_modulation[-1].weight, 0)
                        nn.init.constant_(target.adaLN_modulation[-1].bias, 0)

                # Zero-out AdaLN for SAR Context (c)
                if hasattr(target, 'adaLN_modulation_context'):
                    if isinstance(target.adaLN_modulation_context, nn.Sequential):
                        nn.init.constant_(target.adaLN_modulation_context[-1].weight, 0)
                        nn.init.constant_(target.adaLN_modulation_context[-1].bias, 0)

        # 6. Final Output Layers
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

        # 7. CNN Decoder Initialization
        for name, module in self.cnn_decoder.named_modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.GroupNorm):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

        # CNN Decoder Time MLP
        if hasattr(self.cnn_decoder, 'time_mlp') and self.cnn_decoder.time_mlp is not None:
            if len(self.cnn_decoder.time_mlp) >= 2:
                last_linear = self.cnn_decoder.time_mlp[-1]
                if isinstance(last_linear, nn.Linear):
                    nn.init.constant_(last_linear.weight, 0)  # Zero-init often helps conditioning
                    nn.init.constant_(last_linear.bias, 0)

        if hasattr(self.cnn_decoder, 'out_conv'):
            nn.init.normal_(self.cnn_decoder.out_conv.weight, std=1e-4)
            nn.init.constant_(self.cnn_decoder.out_conv.bias, 0)

    def unpatchify(self, x):
        c = self.decoder_dim
        p = self.x_embedder.patch_size[0]
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
        return imgs

    def forward(self, x, t, cond=None, date=None, mask=None):
        """
        x: (B, T, C, H, W) tensor of optical image time series inputs
        t: (B,) tensor of diffusion timesteps
        date: (B, T) tensor of dates
        cond: (B, T, F, H, W) tensor of SAR image time series inputs
        """

        if mask is not None:
            x = torch.cat((x, mask), dim=2)
        assert x.shape[2] == self.in_channels

        # 1. Patchify Image
        B, T, C, H, W = x.shape
        x = x.contiguous().view(-1, C, H, W)
        x = self.x_embedder(x) + self.pos_embed  # ((B T), N, M), where N = H * W / patch_size ** 2

        # 2. Timestep Embedding
        t_emb = self.t_embedder(t)

        # 3. Date Embedding
        if date is not None:
            date = self.date_embedder(date)
            date = rearrange(date, 'b t m -> (b t) 1 m', b=B, t=T)
            x = x + date
        else:
            x = rearrange(x, '(b t) n m -> (b n) t m', b=B, t=T)
            x = x + self.time_embed
            x = self.time_drop(x)
            x = rearrange(x, '(b n) t m -> (b t) n m', b=B, t=T)

        # 4. Context Embedding
        if cond is not None:
            cond = cond.contiguous().view(-1, self.cond_in_channels, H, W)
            cond = self.cond_embedder(cond) + self.pos_embed  # ((B T), N, M), where N = H * W / patch_size ** 2
            if date is not None:
                cond = cond + date
            else:
                cond = rearrange(cond, '(b t) n m -> (b n) t m', b=B, t=T)
                cond = cond + self.time_embed
                cond = self.time_drop(cond)
                cond = rearrange(cond, '(b n) t m -> (b t) n m', b=B, t=T)

        # 3. Pass through MM-DiT Blocks
        for block in self.blocks:
            x, cond = block(x, cond, t_emb, T)

        x = self.final_layer(x, t_emb, T)      # (N, T, patch_size ** 2 * out_channels)
        x = self.unpatchify(x)          # (N, decoder_dim, H, W)

        x = self.cnn_decoder(x, t_emb)      # (N, out_channels, H, W)

        x = x.view(B, T, x.shape[-3], x.shape[-2], x.shape[-1])

        return x
