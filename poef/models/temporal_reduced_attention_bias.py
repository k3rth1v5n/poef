import torch
import torch.nn as nn
import einops
from einops.layers.torch import Rearrange
import pdb
import pointnet
from .helpers import (
    SinusoidalPosEmb,
    Downsample1d,
    Upsample1d,
    Conv1dBlock,
)
import egnn


class ResidualTemporalBlock(nn.Module):

    def __init__(self, inp_channels, out_channels, embed_dim, horizon, kernel_size=5, use_attn=True):
        super().__init__()

        self.use_attn = use_attn

        self.blocks = nn.ModuleList([
            Conv1dBlock(inp_channels, out_channels, kernel_size),
            Conv1dBlock(out_channels, out_channels, kernel_size),
        ])

        self.time_mlp = nn.Sequential(
            nn.Mish(),
            nn.Linear(embed_dim, out_channels * 2),
            Rearrange('b c -> b c 1'),
        )

        if use_attn:
            self.attn = nn.MultiheadAttention(
                embed_dim=out_channels,
                num_heads=max(1, out_channels // 32),
                batch_first=True,
            )
            self.norm_cross = nn.LayerNorm(out_channels)
            self.to_k = nn.Linear(embed_dim, out_channels)
            self.to_v = nn.Linear(embed_dim, out_channels)

        self.residual_conv = (
            nn.Conv1d(inp_channels, out_channels, 1)
            if inp_channels != out_channels else nn.Identity()
        )

    def forward(self, x, t, globc, attn_bias=None):
        '''
        x         : [B, inp_channels, H]
        t         : [B, embed_dim]
        globc     : [B, N+2, embed_dim]
        attn_bias : [B, N+2] relevance scores — added to attn logits
                    so cross-attention immediately focuses on salient tokens
                    without needing to learn it from scratch
        '''
        out = self.blocks[0](x)

        # time conditioning
        scale, shift = self.time_mlp(t).chunk(2, dim=1)
        out = out * (1 + scale) + shift

        # cross attention to surface tokens (deep levels only)
        if self.use_attn:
            q = self.norm_cross(out.permute(0, 2, 1))   # [B, H, C]
            k = self.to_k(globc)                         # [B, N+2, C]
            v = self.to_v(globc)                         # [B, N+2, C]

            # attn_bias: [B, N+2] relevance scores in logit space
            # high relevance points get higher attention weight from step 1
            # no parameters needed — pure inductive bias from the conditioning module
            if attn_bias is not None:
                num_heads = max(1, out.shape[1] // 32)
                H_seq = out.shape[2]
                # log puts relevance in logit space, clamp avoids -inf
                bias = torch.log(attn_bias.clamp(min=1e-6))       # [B, N+2]
                bias = bias.unsqueeze(1).unsqueeze(1)              # [B, 1, 1, N+2]
                bias = bias.expand(-1, num_heads, H_seq, -1)       # [B, heads, H, N+2]
                bias = bias.reshape(-1, H_seq, bias.shape[-1])     # [B*heads, H, N+2]
            else:
                bias = None

            attn_out, _ = self.attn(q, k, v, attn_mask=bias)
            out = out + attn_out.permute(0, 2, 1)

        out = self.blocks[1](out)
        return out + self.residual_conv(x)


class TemporalUnet(nn.Module):

    def __init__(
        self,
        horizon,
        transition_dim,
        cond_dim,
        dim=64,
        dim_mults=(1, 2, 4),
    ):
        super().__init__()

        self.rot_dim = 6
        self.trans_dim = 3
        assert transition_dim == self.rot_dim + self.trans_dim, \
            f"transition_dim must be {self.rot_dim + self.trans_dim}, got {transition_dim}"

        dims = [transition_dim, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))
        time_dim = dim

        # ---- time embedding ----
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(dim),
            nn.Linear(dim, dim * 2),
            nn.Mish(),
            nn.Linear(dim * 2, dim),
        )

        # ---- object conditioning ----
        self.obj_cond = egnn.ObjectConditioningModule()

        # ---- latent (optional) ----
        self.latent_dim = 8
        self.latent_proj = nn.Sequential(
            nn.Linear(self.latent_dim, dim),
            nn.Mish(),
            nn.Linear(dim, dim),
        )

        # ---- positional embedding for trajectory ----
        self.horizon_embed = nn.Embedding(horizon, transition_dim)

        # ---- trajectory input projections ----
        self.rot_input_proj = nn.Conv1d(self.rot_dim, self.rot_dim, 1)

        self.trans_input_proj = nn.Sequential(
            nn.Conv1d(self.trans_dim, dim // 2, kernel_size=3, padding=1),
            nn.Mish(),
            nn.Conv1d(dim // 2, self.trans_dim, kernel_size=3, padding=1),
        )

        # ---- output heads ----
        self.rot_head = nn.Sequential(
            Conv1dBlock(dim, dim, kernel_size=5),
            nn.Conv1d(dim, self.rot_dim, 1),
        )

        self.trans_head = nn.Sequential(
            Conv1dBlock(dim, dim, kernel_size=5),
            nn.Conv1d(dim, self.trans_dim, 1),
        )

        # ---- UNet blocks ----
        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        num_resolutions = len(in_out)
        _horizon = horizon

        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (num_resolutions - 1)
            use_attn = ind >= (num_resolutions - 2)
            self.downs.append(nn.ModuleList([
                ResidualTemporalBlock(
                    dim_in, dim_out,
                    embed_dim=time_dim, horizon=_horizon, use_attn=use_attn
                ),
                ResidualTemporalBlock(
                    dim_out, dim_out,
                    embed_dim=time_dim, horizon=_horizon, use_attn=use_attn
                ),
                Downsample1d(dim_out) if not is_last else nn.Identity()
            ]))
            if not is_last:
                _horizon = _horizon // 2

        mid_dim = dims[-1]
        self.mid_block1 = ResidualTemporalBlock(
            mid_dim, mid_dim, embed_dim=time_dim, horizon=_horizon, use_attn=True
        )
        self.mid_block2 = ResidualTemporalBlock(
            mid_dim, mid_dim, embed_dim=time_dim, horizon=_horizon, use_attn=True
        )

        for ind, (dim_in, dim_out) in enumerate(reversed(in_out[1:])):
            is_last = ind >= (num_resolutions - 1)
            use_attn = ind < 2
            self.ups.append(nn.ModuleList([
                ResidualTemporalBlock(
                    dim_out * 2, dim_in,
                    embed_dim=time_dim, horizon=_horizon, use_attn=use_attn
                ),
                ResidualTemporalBlock(
                    dim_in, dim_in,
                    embed_dim=time_dim, horizon=_horizon, use_attn=use_attn
                ),
                Upsample1d(dim_in) if not is_last else nn.Identity()
            ]))
            if not is_last:
                _horizon = _horizon * 2

        self.final_shared = Conv1dBlock(dim, dim, kernel_size=5)

    def forward(self, x, obj_points, time, latent=None):
        '''
        x          : [B, H, 9]
        obj_points : [B, N, 3]
        time       : [B]
        latent     : [B, latent_dim] or None

        returns:
            x_out       : [B, H, 9]
            rel_weights : [B, N]
        '''
        B, H, _ = x.shape

        # ---- positional embedding ----
        pos_idx = torch.arange(H, device=x.device)
        x = x + self.horizon_embed(pos_idx).unsqueeze(0)

        # ---- split rot and trans ----
        rot_in   = x[..., :self.rot_dim].permute(0, 2, 1)
        trans_in = x[..., self.rot_dim:].permute(0, 2, 1)

        # ---- input projections ----
        x_proc = torch.cat([
            self.rot_input_proj(rot_in),
            self.trans_input_proj(trans_in)
        ], dim=1)                                            # [B, 9, H]

        # ---- time embedding ----
        t = self.time_mlp(time)                              # [B, dim]

        # ---- object conditioning ----
        # rel_weights: [B, N] sigmoid scores — which surface points matter
        surface_tokens, rel_weights = self.obj_cond(
            obj_points.permute(0, 2, 1))

        # ---- attention bias ----
        # prepend 1.0 for the 2 global tokens so they are always
        # fully attended to, then use per-point relevance for surface tokens
        # this directly seeds cross-attention with grasp relevance
        # from step 1 — no warmup needed
        global_ones = torch.ones(B, 2, device=x.device)
        attn_bias = torch.cat([global_ones, rel_weights], dim=1)  # [B, N+2]

        # ---- latent injection ----
        if latent is not None:
            surface_tokens = surface_tokens + self.latent_proj(latent).unsqueeze(1)

        # ---- UNet encoder ----
        h_skips = []
        for resnet, resnet2, downsample in self.downs:
            x_proc = resnet(x_proc, t, surface_tokens, attn_bias)
            x_proc = resnet2(x_proc, t, surface_tokens, attn_bias)
            h_skips.append(x_proc)
            x_proc = downsample(x_proc)

        # ---- bottleneck ----
        x_proc = self.mid_block1(x_proc, t, surface_tokens, attn_bias)
        x_proc = self.mid_block2(x_proc, t, surface_tokens, attn_bias)

        # ---- UNet decoder ----
        for resnet, resnet2, upsample in self.ups:
            x_proc = torch.cat((x_proc, h_skips.pop()), dim=1)
            x_proc = resnet(x_proc, t, surface_tokens, attn_bias)
            x_proc = resnet2(x_proc, t, surface_tokens, attn_bias)
            x_proc = upsample(x_proc)

        x_shared = self.final_shared(x_proc)                 # [B, dim, H]

        rot_out   = self.rot_head(x_shared)                  # [B, 6, H]
        trans_out = self.trans_head(x_shared)                # [B, 3, H]

        x_out = torch.cat([rot_out, trans_out], dim=1)
        x_out = einops.rearrange(x_out, 'b t h -> b h t')   # [B, H, 9]

        return x_out, rel_weights