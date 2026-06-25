import torch
import torch.nn as nn
import einops
from einops.layers.torch import Rearrange

from .helpers import (
    SinusoidalPosEmb,
    Downsample1d,
    Upsample1d,
    Conv1dBlock,
)


class TNet(nn.Module):
    def __init__(self, in_features, t_size):
        super().__init__()
        self.t_size = t_size

        self.point_mlp = nn.Sequential(
            nn.Conv1d(in_features, 64,   1), nn.BatchNorm1d(64),   nn.ReLU(),
            nn.Conv1d(64,          128,  1), nn.BatchNorm1d(128),  nn.ReLU(),
            nn.Conv1d(128,         1024, 1), nn.BatchNorm1d(1024), nn.ReLU(),
        )
        self.mlp = nn.Sequential(
            nn.Linear(1024, 512), nn.BatchNorm1d(512), nn.ReLU(),
            nn.Linear(512,  256), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Linear(256,  t_size * t_size),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.eye_(self.mlp[-1].bias.view(t_size, t_size))

    def forward(self, x):
        feat = self.point_mlp(x).max(dim=-1).values
        t    = self.mlp(feat).view(-1, self.t_size, self.t_size)
        if x.shape[1] == self.t_size:
            x_t = torch.bmm(t, x)
        else:
            x_t = torch.cat([torch.bmm(t, x[:, :self.t_size]), x[:, self.t_size:]], dim=1)
        return t, x_t


class PointNetEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.tnet0 = TNet(in_features=3, t_size=3)
        self.pmlp0 = nn.Sequential(
            nn.Conv1d(3,  64, 1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 64, 1), nn.BatchNorm1d(64), nn.ReLU(),
        )
        self.tnet1 = TNet(in_features=64, t_size=64)
        self.pmlp1 = nn.Sequential(
            nn.Conv1d(64,  128,  1), nn.BatchNorm1d(128),  nn.ReLU(),
            nn.Conv1d(128, 1024, 1), nn.BatchNorm1d(1024), nn.ReLU(),
        )
        self.agg = nn.AdaptiveMaxPool1d(output_size=1)

    def forward(self, xyz):
        # xyz: [B, 3, N]
        t0, x = self.tnet0(xyz)
        x     = self.pmlp0(x)
        t1, x = self.tnet1(x)
        x     = self.pmlp1(x)
        global_feat = self.agg(x).squeeze(-1)   # [B, 1024]
        tokens      = global_feat.unsqueeze(1)  # [B, 1, 1024]
        return tokens, t0, t1


class ResidualTemporalBlock(nn.Module):

    def __init__(self, inp_channels, out_channels, embed_dim, horizon, kernel_size=5):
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

    def forward(self, x, t, globc):
        out = self.blocks[0](x)

        time_out = self.time_mlp(t)
        scale, shift = time_out.chunk(2, dim=1)
        out = out * (1 + scale) + shift

        q_self = self.norm_self(out.permute(0, 2, 1))
        self_attn_out, _ = self.temporal_self_attn(q_self, q_self, q_self)
        out = out + self_attn_out.permute(0, 2, 1)

        q = self.norm_cross(out.permute(0, 2, 1))
        k = self.to_k(globc)
        v = self.to_v(globc)
        cross_attn_out, _ = self.attn(q, k, v)
        out = out + cross_attn_out.permute(0, 2, 1)

        ffn_in  = self.norm_ffn(out.permute(0, 2, 1))
        ffn_out = self.ffn(ffn_in).permute(0, 2, 1)
        out = out + ffn_out

        out = self.blocks[1](out)
        return out + self.residual_conv(x)


class TemporalUnet(nn.Module):

    def __init__(self, horizon, transition_dim, cond_dim, dim=64, dim_mults=(1, 2, 4)):
        super().__init__()

        self.rot_dim   = 6
        self.trans_dim = 3
        assert transition_dim == self.rot_dim + self.trans_dim

        self.input_stem = nn.Sequential(
            nn.Conv1d(transition_dim, dim, kernel_size=5, padding=2),
            nn.Mish(),
        )

        dims     = [dim, *map(lambda m: dim * m, dim_mults)]
        in_out   = list(zip(dims[:-1], dims[1:]))
        time_dim = dim

        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(dim),
            nn.Linear(dim, dim * 4),
            nn.Mish(),
            nn.Linear(dim * 4, dim),
        )

        self.pointnet       = PointNetEncoder()
        self.token_dim_proj = nn.Linear(1024, time_dim)

        self.latent_dim  = 8
        self.latent_proj = nn.Sequential(
            nn.Linear(self.latent_dim, dim),
            nn.Mish(),
            nn.Linear(dim, dim),
        )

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

        mid_dim = dims[-1]
        self.mid_block1 = ResidualTemporalBlock(mid_dim, mid_dim, embed_dim=time_dim, horizon=_horizon)
        self.mid_block2 = ResidualTemporalBlock(mid_dim, mid_dim, embed_dim=time_dim, horizon=_horizon)

        for ind, (dim_in, dim_out) in enumerate(reversed(in_out[1:])):
            is_last = ind >= (num_resolutions - 1)
            self.ups.append(nn.ModuleList([
                ResidualTemporalBlock(dim_out * 2, dim_in, embed_dim=time_dim, horizon=_horizon),
                ResidualTemporalBlock(dim_in,      dim_in, embed_dim=time_dim, horizon=_horizon),
                Upsample1d(dim_in) if not is_last else nn.Identity(),
            ]))
            if not is_last:
                _horizon = _horizon * 2

        self.final_shared = Conv1dBlock(dim, dim, kernel_size=5)
        self.rot_head     = nn.Conv1d(dim, self.rot_dim,   1)
        self.trans_head   = nn.Conv1d(dim, self.trans_dim, 1)

    def forward(self, x, obj_points, time, latent=None):
        B, H, _ = x.shape

        x_proc = self.input_stem(x.permute(0, 2, 1))
        t      = self.time_mlp(time)

        # obj_points: [B, N, 3] → permute to [B, 3, N] for PointNet
        tokens, t0, t1 = self.pointnet(obj_points)
        surface_tokens = self.token_dim_proj(tokens)   # [B, 1, time_dim]

        if latent is not None:
            surface_tokens = surface_tokens + self.latent_proj(latent).unsqueeze(1)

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

        x_shared  = self.final_shared(x_proc)
        rot_out   = self.rot_head(x_shared)
        trans_out = self.trans_head(x_shared)
        x_out     = torch.cat([rot_out, trans_out], dim=1).permute(0, 2, 1)  # [B, H, 9]

        return x_out