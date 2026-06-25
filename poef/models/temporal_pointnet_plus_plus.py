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


# ─────────────────────────────────────────────
#  PointNet++ primitives (self-contained)
# ─────────────────────────────────────────────

def furthest_point_sample(xyz, npoint):
    """
    xyz: [B, N, 3]
    returns idx: [B, npoint]
    """
    B, N, _ = xyz.shape
    device   = xyz.device
    idx      = torch.zeros(B, npoint, dtype=torch.long, device=device)
    dist     = torch.ones(B, N, device=device) * 1e10
    farthest = torch.randint(0, N, (B,), device=device)

    for i in range(npoint):
        idx[:, i]   = farthest
        centroid    = xyz[torch.arange(B), farthest].unsqueeze(1)  # [B,1,3]
        d           = torch.sum((xyz - centroid) ** 2, dim=-1)      # [B,N]
        dist        = torch.min(dist, d)
        farthest    = torch.argmax(dist, dim=-1)

    return idx


def index_points(xyz, idx):
    """
    xyz: [B, N, C]
    idx: [B, S] or [B, S, K]
    returns: [B, S, C] or [B, S, K, C]
    """
    B = xyz.shape[0]
    device = xyz.device
    if idx.dim() == 2:
        S = idx.shape[1]
        out = xyz[torch.arange(B, device=device).unsqueeze(1).expand(B, S), idx]
    else:
        S, K = idx.shape[1], idx.shape[2]
        out = xyz[
            torch.arange(B, device=device).unsqueeze(1).unsqueeze(2).expand(B, S, K),
            idx
        ]
    return out


def ball_query(radius, nsample, xyz, new_xyz):
    """
    xyz:     [B, N, 3]
    new_xyz: [B, S, 3]
    returns: [B, S, nsample]
    """
    B, N, _ = xyz.shape
    S        = new_xyz.shape[1]
    device   = xyz.device

    idx      = torch.zeros(B, S, nsample, dtype=torch.long, device=device)
    dist     = torch.cdist(new_xyz, xyz)   # [B, S, N]

    for i in range(B):
        for j in range(S):
            d   = dist[i, j]               # [N]
            mask = d <= radius
            pts  = torch.where(mask)[0]
            if pts.numel() == 0:
                # fallback: nearest point repeated
                pts = torch.argmin(d).unsqueeze(0)
            if pts.numel() >= nsample:
                chosen = pts[torch.randperm(pts.numel(), device=device)[:nsample]]
            else:
                # repeat to fill
                rep    = nsample // pts.numel() + 1
                chosen = pts.repeat(rep)[:nsample]
            idx[i, j] = chosen

    return idx


class PointnetSAModule(nn.Module):
    """
    PointNet++ Set Abstraction (SSG).
    npoint=None → global pooling layer (no FPS, no ball query).
    """

    def __init__(self, mlp, npoint=None, radius=None, nsample=None, use_xyz=True):
        super().__init__()
        self.npoint  = npoint
        self.radius  = radius
        self.nsample = nsample
        self.use_xyz = use_xyz

        in_ch = mlp[0] + (3 if use_xyz else 0)
        layers = []
        for out_ch in mlp[1:]:
            layers += [
                nn.Conv2d(in_ch, out_ch, 1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(True),
            ]
            in_ch = out_ch
        self.mlp = nn.Sequential(*layers)

    def forward(self, xyz, features):
        """
        xyz:      [B, N, 3]
        features: [B, C, N] or None
        returns:
            new_xyz:      [B, npoint, 3]  (or [B, 1, 3] for global)
            new_features: [B, C_out, npoint]
        """
        B, N, _ = xyz.shape

        if self.npoint is None:
            # global layer — group all points
            new_xyz = xyz.mean(dim=1, keepdim=True)          # [B, 1, 3]
            grouped_xyz = xyz.unsqueeze(1)                    # [B, 1, N, 3]
            grouped_xyz = grouped_xyz - new_xyz.unsqueeze(2)  # relative coords

            if features is not None:
                grouped_feat = features.permute(0, 2, 1).unsqueeze(1)  # [B,1,N,C]
                if self.use_xyz:
                    grouped = torch.cat([grouped_xyz, grouped_feat], dim=-1)
                else:
                    grouped = grouped_feat
            else:
                grouped = grouped_xyz

            # [B, 1, N, C] → [B, C, 1, N]
            grouped = grouped.permute(0, 3, 1, 2)
            new_features = self.mlp(grouped)                  # [B, C_out, 1, N]
            new_features = new_features.max(dim=-1).values    # [B, C_out, 1]

        else:
            # FPS → ball query → group → MLP → max pool
            fps_idx  = furthest_point_sample(xyz, self.npoint)   # [B, S]
            new_xyz  = index_points(xyz, fps_idx)                 # [B, S, 3]

            ball_idx = ball_query(self.radius, self.nsample, xyz, new_xyz)  # [B,S,K]
            grouped_xyz  = index_points(xyz, ball_idx)            # [B, S, K, 3]
            grouped_xyz  = grouped_xyz - new_xyz.unsqueeze(2)     # relative

            if features is not None:
                feat_t = features.permute(0, 2, 1)               # [B, N, C]
                grouped_feat = index_points(feat_t, ball_idx)     # [B, S, K, C]
                if self.use_xyz:
                    grouped = torch.cat([grouped_xyz, grouped_feat], dim=-1)
                else:
                    grouped = grouped_feat
            else:
                grouped = grouped_xyz

            # [B, S, K, C] → [B, C, S, K]
            grouped      = grouped.permute(0, 3, 1, 2)
            new_features = self.mlp(grouped)                      # [B, C_out, S, K]
            new_features = new_features.max(dim=-1).values        # [B, C_out, S]

        return new_xyz, new_features


# ─────────────────────────────────────────────
#  PointNet++ Encoder
# ─────────────────────────────────────────────

class PointNetPPEncoder(nn.Module):
    """
    PointNet++ SSG encoder.
    Input:  [B, N, 3]
    Output: tokens [B, 1, 1024], global_feat [B, 1024]
    """

    def __init__(self):
        super().__init__()
        self.SA0 = PointnetSAModule(npoint=512, radius=0.2, nsample=64,
                                    mlp=[0, 64, 64, 128],  use_xyz=True)
        self.SA1 = PointnetSAModule(npoint=128, radius=0.4, nsample=64,
                                    mlp=[128, 128, 128, 256], use_xyz=True)
        self.SA2 = PointnetSAModule(mlp=[256, 256, 512, 1024], use_xyz=True)

    def forward(self, xyz):
        """xyz: [B, N, 3]"""
        xyz, feat = self.SA0(xyz, None)
        xyz, feat = self.SA1(xyz, feat)
        _,   feat = self.SA2(xyz, feat)

        global_feat = feat.squeeze(-1)        # [B, 1024]
        tokens      = global_feat.unsqueeze(1)  # [B, 1, 1024]
        return tokens, global_feat


# ─────────────────────────────────────────────
#  UNet blocks
# ─────────────────────────────────────────────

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


# ─────────────────────────────────────────────
#  TemporalUnet
# ─────────────────────────────────────────────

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

        self.pointnet       = PointNetPPEncoder()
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

        # obj_points: [B, N, 3] — PointNet++ expects this format directly
        tokens, _      = self.pointnet(obj_points)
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
        x_out     = torch.cat([rot_out, trans_out], dim=1).permute(0, 2, 1)

        return x_out, torch.zeros(B, obj_points.shape[1], device=x.device)
