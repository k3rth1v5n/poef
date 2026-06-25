"""
temporal_unet_idp3.py
Fully self-contained TemporalUnet conditioned on a point cloud via
iDP3Encoder (MultiStagePointNetEncoder backbone, no agent_pos branch).

All helpers — point-process utils, MultiStagePointNetEncoder,
ResidualTemporalBlock, UNet building blocks — are inlined here so
there are zero diffusion_policy_3d imports.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import einops
from einops.layers.torch import Rearrange
from termcolor import cprint
from typing import Dict, List, Type
import math


# ═════════════════════════════════════════════════════════════════════════════
# 1.  Point-process utilities  (from point_process.py)
# ═════════════════════════════════════════════════════════════════════════════

def shuffle_point_torch(point_cloud: torch.Tensor) -> torch.Tensor:
    B, N, C = point_cloud.shape
    indices = torch.randperm(N)
    return point_cloud[:, indices]


def pad_point_torch(point_cloud: torch.Tensor, num_points: int) -> torch.Tensor:
    B, N, C = point_cloud.shape
    device = point_cloud.device
    if num_points > N:
        num_pad = num_points - N
        pad_points = torch.zeros(B, num_pad, C, device=device)
        point_cloud = torch.cat([point_cloud, pad_points], dim=1)
        point_cloud = shuffle_point_torch(point_cloud)
    return point_cloud


def uniform_sampling_torch(point_cloud: torch.Tensor, num_points: int) -> torch.Tensor:
    B, N, C = point_cloud.shape
    if num_points == N:
        return point_cloud
    if num_points > N:
        return pad_point_torch(point_cloud, num_points)
    indices = torch.randperm(N)[:num_points]
    return point_cloud[:, indices]


# ═════════════════════════════════════════════════════════════════════════════
# 2.  MultiStagePointNetEncoder  (from multi_stage_pointnet.py)
# ═════════════════════════════════════════════════════════════════════════════

class MultiStagePointNetEncoder(nn.Module):
    """
    Multi-stage PointNet encoder used inside iDP3.
    Input:  [B, N, 3]
    Output: [B, out_channels]
    """

    def __init__(self, h_dim: int = 128, out_channels: int = 128,
                 num_layers: int = 4, **kwargs):
        super().__init__()
        self.h_dim        = h_dim
        self.out_channels = out_channels
        self.num_layers   = num_layers

        self.act     = nn.LeakyReLU(negative_slope=0.0, inplace=False)
        self.conv_in = nn.Conv1d(3, h_dim, kernel_size=1)

        self.layers        = nn.ModuleList()
        self.global_layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(nn.Conv1d(h_dim,     h_dim, kernel_size=1))
            self.global_layers.append(nn.Conv1d(h_dim * 2, h_dim, kernel_size=1))

        self.conv_out = nn.Conv1d(h_dim * num_layers, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, 3]
        x = x.transpose(1, 2)                            # [B, 3, N]
        y = self.act(self.conv_in(x))

        feat_list = []
        for i in range(self.num_layers):
            y          = self.act(self.layers[i](y))
            y_global   = y.max(-1, keepdim=True).values   # [B, h_dim, 1]
            y          = torch.cat([y, y_global.expand_as(y)], dim=1)
            y          = self.act(self.global_layers[i](y))
            feat_list.append(y)

        x        = torch.cat(feat_list, dim=1)            # [B, h_dim*num_layers, N]
        x        = self.conv_out(x)                       # [B, out_channels, N]
        x_global = x.max(-1).values                       # [B, out_channels]
        return x_global


# ═════════════════════════════════════════════════════════════════════════════
# 3.  iDP3Encoder — point cloud only, no agent_pos
# ═════════════════════════════════════════════════════════════════════════════

class iDP3EncoderPointOnly(nn.Module):
    """
    iDP3Encoder with the agent_pos / state_mlp branch removed.
    The home position is constant, so the state carries no information.

    Args:
        out_channels     : feature dimension (set equal to UNet `dim` so the
                           token plugs directly into cross-attention)
        num_points       : kept for interface compatibility; unused when
                           point_downsample=False
        point_downsample : set False for a fixed-size cloud (300 pts)
    """

    def __init__(
        self,
        out_channels:     int  = 64,
        num_points:       int  = 300,   # fixed cloud size
        point_downsample: bool = False, # cloud already at correct size -> skip
    ):
        super().__init__()

        self.num_points        = num_points
        self.downsample        = point_downsample
        self.n_output_channels = out_channels

        self.extractor = MultiStagePointNetEncoder(out_channels=out_channels)

        cprint(f"[iDP3EncoderPointOnly] out_channels    : {out_channels}",     "red")
        cprint(f"[iDP3EncoderPointOnly] num_points      : {num_points}",       "yellow")
        cprint(f"[iDP3EncoderPointOnly] point_downsample: {point_downsample}", "yellow")

    def forward(self, observations: Dict) -> torch.Tensor:
        """
        Args:
            observations: dict with key 'point_cloud' -> [B, N, 3]
        Returns:
            [B, out_channels]
        """
        points = observations['point_cloud']               # [B, N, 3]
        assert len(points.shape) == 3, (
            f"point_cloud must be [B, N, 3], got {points.shape}"
        )

        if self.downsample:
            points = uniform_sampling_torch(points, self.num_points)

        return self.extractor(points)                      # [B, out_channels]

    def output_shape(self) -> int:
        return self.n_output_channels


# ═════════════════════════════════════════════════════════════════════════════
# 4.  UNet building blocks
# ═════════════════════════════════════════════════════════════════════════════

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device   = x.device
        half_dim = self.dim // 2
        emb      = math.log(10000) / (half_dim - 1)
        emb      = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb      = x[:, None] * emb[None, :]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class Downsample1d(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample1d(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv = nn.ConvTranspose1d(dim, dim, kernel_size=4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Conv1dBlock(nn.Module):
    """Conv1d -> GroupNorm -> Mish"""

    def __init__(self, inp_channels: int, out_channels: int,
                 kernel_size: int, n_groups: int = 8):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(inp_channels, out_channels, kernel_size,
                      padding=kernel_size // 2),
            nn.GroupNorm(n_groups, out_channels),
            nn.Mish(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# ═════════════════════════════════════════════════════════════════════════════
# 5.  ResidualTemporalBlock  — unchanged
# ═════════════════════════════════════════════════════════════════════════════

class ResidualTemporalBlock(nn.Module):

    def __init__(self, inp_channels: int, out_channels: int,
                 embed_dim: int, horizon: int, kernel_size: int = 5):
        super().__init__()

        self.blocks = nn.ModuleList([
            Conv1dBlock(inp_channels, out_channels, kernel_size),
            Conv1dBlock(out_channels, out_channels, kernel_size),
        ])

        self.time_mlp = nn.Sequential(
            nn.Mish(),
            nn.Linear(embed_dim, out_channels * 2),
            Rearrange('b c -> b c 1'),
        )

        self.temporal_self_attn = nn.MultiheadAttention(
            embed_dim=out_channels,
            num_heads=max(1, out_channels // 32),
            batch_first=True,
        )
        self.norm_self  = nn.LayerNorm(out_channels)

        self.attn = nn.MultiheadAttention(
            embed_dim=out_channels,
            num_heads=max(1, out_channels // 32),
            batch_first=True,
        )
        self.norm_cross = nn.LayerNorm(out_channels)

        self.to_k = nn.Linear(embed_dim, out_channels)
        self.to_v = nn.Linear(embed_dim, out_channels)

        self.ffn = nn.Sequential(
            nn.Linear(out_channels, out_channels * 2),
            nn.Mish(),
            nn.Linear(out_channels * 2, out_channels),
        )
        self.norm_ffn = nn.LayerNorm(out_channels)

        self.residual_conv = (
            nn.Conv1d(inp_channels, out_channels, 1)
            if inp_channels != out_channels else nn.Identity()
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor,
                globc: torch.Tensor) -> torch.Tensor:
        out = self.blocks[0](x)

        # time conditioning
        time_out     = self.time_mlp(t)
        scale, shift = time_out.chunk(2, dim=1)
        out          = out * (1 + scale) + shift

        # temporal self-attention
        q_self           = self.norm_self(out.permute(0, 2, 1))
        self_attn_out, _ = self.temporal_self_attn(q_self, q_self, q_self)
        out              = out + self_attn_out.permute(0, 2, 1)

        # cross-attention to point-cloud token
        q                 = self.norm_cross(out.permute(0, 2, 1))
        k                 = self.to_k(globc)
        v                 = self.to_v(globc)
        cross_attn_out, _ = self.attn(q, k, v)
        out               = out + cross_attn_out.permute(0, 2, 1)

        # FFN
        ffn_in  = self.norm_ffn(out.permute(0, 2, 1))
        ffn_out = self.ffn(ffn_in).permute(0, 2, 1)
        out     = out + ffn_out

        out = self.blocks[1](out)
        return out + self.residual_conv(x)


# ═════════════════════════════════════════════════════════════════════════════
# 6.  TemporalUnet
# ═════════════════════════════════════════════════════════════════════════════

class TemporalUnet(nn.Module):
    """
    Diffusion UNet conditioned on a point cloud via iDP3EncoderPointOnly
    (MultiStagePointNetEncoder backbone, no agent_pos branch).

    The encoder produces a single global token [B, 1, dim] fed as
    keys/values into every ResidualTemporalBlock's cross-attention.

    Args:
        horizon         : trajectory length H
        transition_dim  : must equal rot_dim(6) + trans_dim(3) = 9
        cond_dim        : unused, kept for API compatibility
        dim             : base UNet channel width
        dim_mults       : channel multipliers per UNet level
        num_points      : point cloud size (300 for fixed clouds)
        point_downsample: False when cloud is already the right size
        latent_dim      : optional latent conditioning dimension
    """

    def __init__(
        self,
        horizon,
        transition_dim,
        cond_dim,
        dim              = 64,
        dim_mults        = (1, 2, 4),
        num_points       = 300,    # fixed cloud — no sampling needed
        point_downsample = False,
        latent_dim       = 8,
    ):
        super().__init__()

        self.rot_dim   = 6
        self.trans_dim = 3
        assert transition_dim == self.rot_dim + self.trans_dim, (
            f"transition_dim must be {self.rot_dim + self.trans_dim}, got {transition_dim}"
        )

        # ── input stem ───────────────────────────────────────────────────────
        self.input_stem = nn.Sequential(
            nn.Conv1d(transition_dim, dim, kernel_size=5, padding=2),
            nn.Mish(),
        )

        dims     = [dim, *map(lambda m: dim * m, dim_mults)]
        in_out   = list(zip(dims[:-1], dims[1:]))
        time_dim = dim

        # ── time embedding ────────────────────────────────────────────────────
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(dim),
            nn.Linear(dim, dim * 4),
            nn.Mish(),
            nn.Linear(dim * 4, dim),
        )

        # ── iDP3 point-cloud encoder (no agent_pos) ──────────────────────────
        #   out_channels == dim so the global token slots into cross-attn directly
        self.extractor = iDP3EncoderPointOnly(
            out_channels     = dim,
            num_points       = num_points,
            point_downsample = point_downsample,
        )

        # ── optional latent conditioning ──────────────────────────────────────
        self.latent_dim  = latent_dim
        self.latent_proj = nn.Sequential(
            nn.Linear(latent_dim, dim),
            nn.Mish(),
            nn.Linear(dim, dim),
        )

        # ── UNet encoder ──────────────────────────────────────────────────────
        self.downs = nn.ModuleList([])
        self.ups   = nn.ModuleList([])
        num_resolutions = len(in_out)
        _horizon = horizon

        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (num_resolutions - 1)
            self.downs.append(nn.ModuleList([
                ResidualTemporalBlock(dim_in,  dim_out, embed_dim=time_dim, horizon=_horizon),
                ResidualTemporalBlock(dim_out, dim_out, embed_dim=time_dim, horizon=_horizon),
                Downsample1d(dim_out) if not is_last else nn.Identity(),
            ]))
            if not is_last:
                _horizon = _horizon // 2

        # ── bottleneck ────────────────────────────────────────────────────────
        mid_dim = dims[-1]
        self.mid_block1 = ResidualTemporalBlock(mid_dim, mid_dim, embed_dim=time_dim, horizon=_horizon)
        self.mid_block2 = ResidualTemporalBlock(mid_dim, mid_dim, embed_dim=time_dim, horizon=_horizon)

        # ── UNet decoder ──────────────────────────────────────────────────────
        for ind, (dim_in, dim_out) in enumerate(reversed(in_out[1:])):
            is_last = ind >= (num_resolutions - 1)
            self.ups.append(nn.ModuleList([
                ResidualTemporalBlock(dim_out * 2, dim_in, embed_dim=time_dim, horizon=_horizon),
                ResidualTemporalBlock(dim_in,      dim_in, embed_dim=time_dim, horizon=_horizon),
                Upsample1d(dim_in) if not is_last else nn.Identity(),
            ]))
            if not is_last:
                _horizon = _horizon * 2

        # ── output heads ──────────────────────────────────────────────────────
        self.final_shared = Conv1dBlock(dim, dim, kernel_size=5)
        self.rot_head     = nn.Conv1d(dim, self.rot_dim,   1)
        self.trans_head   = nn.Conv1d(dim, self.trans_dim, 1)

    # ------------------------------------------------------------------
    def forward(
        self,
        x:          torch.Tensor,          # [B, H, 9]
        obj_points: torch.Tensor,          # [B, 3, N]  channel-first from caller
        time:       torch.Tensor,          # [B]
        latent:     torch.Tensor = None,   # [B, latent_dim]  optional
    ) -> torch.Tensor:

        B, H, _ = x.shape

        # ── stem + time ──────────────────────────────────────────────────────
        x_proc = self.input_stem(x.permute(0, 2, 1))   # [B, dim, H]
        t      = self.time_mlp(time)                    # [B, dim]

        # ── iDP3 conditioning token ───────────────────────────────────────────
        # caller passes [B, 3, N]; encoder expects {'point_cloud': [B, N, 3]}
        obs            = {'point_cloud': obj_points.permute(0, 2, 1)}  # [B, N, 3]
        pn_feat        = self.extractor(obs)                            # [B, dim]
        surface_tokens = pn_feat.unsqueeze(1)                           # [B, 1, dim]

        if latent is not None:
            surface_tokens = surface_tokens + \
                self.latent_proj(latent).unsqueeze(1)                   # [B, 1, dim]

        # ── UNet forward ──────────────────────────────────────────────────────
        h_skips = []
        for resnet, resnet2, downsample in self.downs:
            x_proc = resnet(x_proc, t, surface_tokens)
            x_proc = resnet2(x_proc, t, surface_tokens)
            h_skips.append(x_proc)
            x_proc = downsample(x_proc)

        x_proc = self.mid_block1(x_proc, t, surface_tokens)
        x_proc = self.mid_block2(x_proc, t, surface_tokens)

        for resnet, resnet2, upsample in self.ups:
            x_proc = torch.cat((x_proc, h_skips.pop()), dim=1)
            x_proc = resnet(x_proc, t, surface_tokens)
            x_proc = resnet2(x_proc, t, surface_tokens)
            x_proc = upsample(x_proc)

        # ── output ────────────────────────────────────────────────────────────
        x_shared  = self.final_shared(x_proc)
        rot_out   = self.rot_head(x_shared)              # [B, 6, H]
        trans_out = self.trans_head(x_shared)            # [B, 3, H]

        return torch.cat([rot_out, trans_out], dim=1).permute(0, 2, 1)  # [B, H, 9]