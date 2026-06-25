import torch
import torch.nn as nn
import torch.nn.functional as F
import einops
from einops.layers.torch import Rearrange

from .helpers import (
    SinusoidalPosEmb,
    Downsample1d,
    Upsample1d,
    Conv1dBlock,
)


# ─────────────────────────────────────────────
#  DGCNN primitives (from model.py verbatim)
# ─────────────────────────────────────────────

def knn(x, k):
    """x: [B, C, N] → idx: [B, N, k]"""
    inner            = -2 * torch.matmul(x.transpose(2, 1), x)
    xx               = torch.sum(x ** 2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)
    idx              = pairwise_distance.topk(k=k, dim=-1)[1]
    return idx


def get_graph_feature(x, k=20, idx=None):
    """
    x:   [B, C, N]
    out: [B, 2C, N, k]
    """
    B, C, N = x.size()
    device  = x.device

    if idx is None:
        idx = knn(x, k=k)                          # [B, N, k]

    idx_base = torch.arange(0, B, device=device).view(-1, 1, 1) * N
    idx      = (idx + idx_base).view(-1)           # [B*N*k]

    x        = x.transpose(2, 1).contiguous()      # [B, N, C]
    feature  = x.view(B * N, -1)[idx, :]           # [B*N*k, C]
    feature  = feature.view(B, N, k, C)
    x        = x.view(B, N, 1, C).repeat(1, 1, k, 1)

    # edge feature: concat(neighbour - centre, centre)
    feature  = torch.cat((feature - x, x), dim=3)  # [B, N, k, 2C]
    feature  = feature.permute(0, 3, 1, 2).contiguous()  # [B, 2C, N, k]
    return feature


# ─────────────────────────────────────────────
#  DGCNN Encoder
# ─────────────────────────────────────────────

class DGCNNEncoder(nn.Module):
    """
    DGCNN classification backbone from model.py (DGCNN_cls),
    stripped of the classification head.

    Input:  [B, N, 3]   (obj_points convention in your pipeline)
    Output: tokens      [B, 1, 1024]
            global_feat [B, 1024]

    Architecture (exact match to DGCNN_cls in model.py):
      EdgeConv1: get_graph_feature → Conv2d(6→64)   → max over k → [B,64,N]
      EdgeConv2: get_graph_feature → Conv2d(128→64) → max over k → [B,64,N]
      EdgeConv3: get_graph_feature → Conv2d(128→128)→ max over k → [B,128,N]
      EdgeConv4: get_graph_feature → Conv2d(256→256)→ max over k → [B,256,N]
      cat(x1,x2,x3,x4) → Conv1d(512→emb_dims=1024)
      global max-pool + global avg-pool → cat → [B, 2048]
      Linear(2048→1024) to keep token dim at 1024
    """

    def __init__(self, k=20, emb_dims=1024):
        super().__init__()
        self.k = k

        self.conv1 = nn.Sequential(
            nn.Conv2d(6,     64,  kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(negative_slope=0.2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(64*2,  64,  kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(negative_slope=0.2),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64*2,  128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(negative_slope=0.2),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(128*2, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(negative_slope=0.2),
        )
        # aggregation conv: 64+64+128+256 = 512 → emb_dims
        self.conv5 = nn.Sequential(
            nn.Conv1d(512, emb_dims, kernel_size=1, bias=False),
            nn.BatchNorm1d(emb_dims),
            nn.LeakyReLU(negative_slope=0.2),
        )
        # max+avg pool gives emb_dims*2; project back to emb_dims
        self.pool_proj = nn.Linear(emb_dims * 2, emb_dims)

    def forward(self, xyz):
        """xyz: [B, N, 3]"""
        x = xyz.permute(0, 2, 1).contiguous()   # [B, 3, N]

        # EdgeConv 1
        x1 = get_graph_feature(x,  k=self.k)    # [B, 6,   N, k]
        x1 = self.conv1(x1)                      # [B, 64,  N, k]
        x1 = x1.max(dim=-1, keepdim=False)[0]   # [B, 64,  N]

        # EdgeConv 2
        x2 = get_graph_feature(x1, k=self.k)    # [B, 128, N, k]
        x2 = self.conv2(x2)                      # [B, 64,  N, k]
        x2 = x2.max(dim=-1, keepdim=False)[0]   # [B, 64,  N]

        # EdgeConv 3
        x3 = get_graph_feature(x2, k=self.k)    # [B, 128, N, k]
        x3 = self.conv3(x3)                      # [B, 128, N, k]
        x3 = x3.max(dim=-1, keepdim=False)[0]   # [B, 128, N]

        # EdgeConv 4
        x4 = get_graph_feature(x3, k=self.k)    # [B, 256, N, k]
        x4 = self.conv4(x4)                      # [B, 256, N, k]
        x4 = x4.max(dim=-1, keepdim=False)[0]   # [B, 256, N]

        # Aggregate all scales
        x_cat = torch.cat((x1, x2, x3, x4), dim=1)  # [B, 512, N]
        x_cat = self.conv5(x_cat)                     # [B, emb_dims, N]

        # Global descriptor: max + avg pooled, then project
        x_max = F.adaptive_max_pool1d(x_cat, 1).squeeze(-1)  # [B, emb_dims]
        x_avg = F.adaptive_avg_pool1d(x_cat, 1).squeeze(-1)  # [B, emb_dims]
        global_feat = self.pool_proj(
            torch.cat((x_max, x_avg), dim=1)
        )                                                      # [B, emb_dims]

        tokens = global_feat.unsqueeze(1)                      # [B, 1, emb_dims]
        return tokens, global_feat


# ─────────────────────────────────────────────
#  UNet blocks (unchanged)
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

    def __init__(self, horizon, transition_dim, cond_dim, dim=64, dim_mults=(1, 2, 4),
                 dgcnn_k=20, dgcnn_emb_dims=1024):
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

        # ── DGCNN encoder ──
        self.dgcnn          = DGCNNEncoder(k=dgcnn_k, emb_dims=dgcnn_emb_dims)
        self.token_dim_proj = nn.Linear(dgcnn_emb_dims, time_dim)
        # ───────────────────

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
        """
        x:          [B, H, 9]
        obj_points: [B, N, 3]
        time:       [B]
        """
        B, H, _ = x.shape

        x_proc = self.input_stem(x.permute(0, 2, 1))
        t      = self.time_mlp(time)

        # DGCNN encodes object point cloud
        tokens, _      = self.dgcnn(obj_points)          # [B, 1, emb_dims]
        surface_tokens = self.token_dim_proj(tokens)     # [B, 1, time_dim]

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
