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


# class ResidualTemporalBlock(nn.Module):

#     def __init__(self, inp_channels, out_channels, embed_dim, horizon, kernel_size=5):
#         super().__init__()

#         self.blocks = nn.ModuleList([
#             Conv1dBlock(inp_channels, out_channels, kernel_size),
#             Conv1dBlock(out_channels, out_channels, kernel_size),
#         ])

#         self.time_mlp = nn.Sequential(
#             nn.Mish(),
#             nn.Linear(embed_dim, out_channels * 2),
#             Rearrange('b c -> b c 1'),
#         )

#         self.temporal_self_attn = nn.MultiheadAttention(
#             embed_dim=out_channels,
#             num_heads=max(1, out_channels // 32),
#             batch_first=True,
#         )
#         self.norm_self = nn.GroupNorm(1, out_channels)

#         self.attn = nn.MultiheadAttention(
#             embed_dim=out_channels,
#             num_heads=max(1, out_channels // 32),
#             batch_first=True,
#         )
#         self.norm_cross = nn.GroupNorm(1, out_channels)

#         self.to_k = nn.Linear(embed_dim, out_channels)
#         self.to_v = nn.Linear(embed_dim, out_channels)

#         self.ffn = nn.Sequential(
#             nn.Linear(out_channels, out_channels * 2),
#             nn.Mish(),
#             nn.Linear(out_channels * 2, out_channels),
#         )
#         self.norm_ffn = nn.GroupNorm(1, out_channels)

#         self.self_attn_gate = nn.Parameter(torch.zeros(1))
#         self.cross_attn_gate = nn.Parameter(torch.zeros(1))

#         self.residual_conv = (
#             nn.Conv1d(inp_channels, out_channels, 1)
#             if inp_channels != out_channels else nn.Identity()
#         )

#     def forward(self, x, t, globc):
#         '''
#         x     : [B, inp_channels, H]
#         t     : [B, embed_dim]
#         globc : [B, N, embed_dim]
#         '''
#         out = self.blocks[0](x)

#         time_out = self.time_mlp(t)
#         scale, shift = time_out.chunk(2, dim=1)
#         out = out * (1 + scale) + shift

#         out_norm = self.norm_self(out)
#         q_self = out_norm.permute(0, 2, 1)
#         self_attn_out, _ = self.temporal_self_attn(q_self, q_self, q_self)
#         self_attn_out = self_attn_out.permute(0, 2, 1)
#         out = out + torch.sigmoid(self.self_attn_gate) * self_attn_out

#         out_norm = self.norm_cross(out)
#         q = out_norm.permute(0, 2, 1)
#         k = self.to_k(globc)
#         v = self.to_v(globc)
#         cross_attn_out, _ = self.attn(q, k, v)
#         cross_attn_out = cross_attn_out.permute(0, 2, 1)
#         out = out + torch.sigmoid(self.cross_attn_gate) * cross_attn_out

#         out_norm = self.norm_ffn(out)
#         ffn_in = out_norm.permute(0, 2, 1)
#         ffn_out = self.ffn(ffn_in).permute(0, 2, 1)
#         out = out + ffn_out

#         out = self.blocks[1](out)
#         return out + self.residual_conv(x)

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
        self.norm_self = nn.GroupNorm(1, out_channels)

        self.attn = nn.MultiheadAttention(
            embed_dim=out_channels,
            num_heads=max(1, out_channels // 32),
            batch_first=True,
        )
        self.norm_cross = nn.GroupNorm(1, out_channels)

        self.to_k = nn.Linear(embed_dim, out_channels)
        self.to_v = nn.Linear(embed_dim, out_channels)

        self.ffn = nn.Sequential(
            nn.Linear(out_channels, out_channels * 2),
            nn.Mish(),
            nn.Linear(out_channels * 2, out_channels),
        )
        self.norm_ffn = nn.GroupNorm(1, out_channels)

        self.self_attn_gate = nn.Parameter(torch.zeros(1))
        self.cross_attn_gate = nn.Parameter(torch.zeros(1))

        self.residual_conv = (
            nn.Conv1d(inp_channels, out_channels, 1)
            if inp_channels != out_channels else nn.Identity()
        )

    def forward(self, x, t, globc):
        '''
        x     : [B, inp_channels, H]
        t     : [B, embed_dim]
        globc : [B, N, embed_dim]
        '''
        out = self.blocks[0](x)

        # time conditioning
        time_out = self.time_mlp(t)
        scale, shift = time_out.chunk(2, dim=1)
        out = out * (1 + scale) + shift

        # temporal self attention
        out_norm = self.norm_self(out)
        q_self = out_norm.permute(0, 2, 1)
        self_attn_out, _ = self.temporal_self_attn(q_self, q_self, q_self)
        self_attn_out = self_attn_out.permute(0, 2, 1)
        out = out + torch.sigmoid(self.self_attn_gate) * self_attn_out

        # cross attention to surface tokens
        # globc contains:
        #   global summary token   (coarse object understanding)
        #   orient global token    (dominant gripper orientation)
        #   surface tokens         (per point: world xyz + normal + features)
        # trajectory attends to these at every UNet level
        out_norm = self.norm_cross(out)
        q = out_norm.permute(0, 2, 1)
        k = self.to_k(globc)
        v = self.to_v(globc)
        cross_attn_out, _ = self.attn(q, k, v)
        cross_attn_out = cross_attn_out.permute(0, 2, 1)
        out = out + torch.sigmoid(self.cross_attn_gate) * cross_attn_out

        # FFN
        out_norm = self.norm_ffn(out)
        ffn_in = out_norm.permute(0, 2, 1)
        ffn_out = self.ffn(ffn_in).permute(0, 2, 1)
        out = out + ffn_out

        out = self.blocks[1](out)
        return out + self.residual_conv(x)


class TemporalUnet(nn.Module):

    def __init__(
        self,
        horizon,
        transition_dim,
        cond_dim,
        dim=64,
        dim_mults=(1, 2, 4, 8),
    ):
        super().__init__()

        self.rot_dim = 6   # 6D rotation representation
        self.trans_dim = 3   # XYZ translation
        assert transition_dim == self.rot_dim + self.trans_dim, \
            f"transition_dim must be {self.rot_dim + self.trans_dim}, got {transition_dim}"

        dims = [transition_dim, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))
        time_dim = dim

        # ---- time embedding ----
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(dim),
            nn.Linear(dim, dim * 4),
            nn.Mish(),
            nn.Linear(dim * 4, dim),
        )

        # ---- object conditioning ----
        # replaces old egnn + obj_proj + pos_proj
        # fixes:
        #   old: obj_points.mean(dim=2) -> wrong dim, gives [B,N] not [B,3]
        #   old: permute(0,2,1) -> EGNN sees [B,3,N] instead of [B,N,3]
        #   old: no orientation info in tokens -> random rot6d output
        # new: rotation invariant PPF + curvature + normals
        #      multi scale graph conv
        #      orientation tokens for rot6d guidance
        #      surface world xyz for collision awareness
        # self.obj_cond = egnn.ObjectConditioningModule(
        #     dim=dim,
        #     ks=(6, 14, 28),        # fine / mid / coarse
        #     boundary_cap=3.0,
        #     orth_iters=1,
        # )
        # self.obj_cond = egnn.ObjectConditioningModule(
        #     dim=dim,
        #     k=16,
        #     boundary_cap=3.0,
        # )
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
        # rotation: kernel=1, no temporal mixing needed for 6D rot
        self.rot_input_proj = nn.Conv1d(self.rot_dim, self.rot_dim, 1)

        # translation: kernel=3 for local temporal context
        self.trans_input_proj = nn.Sequential(
            nn.Conv1d(self.trans_dim, dim // 2, kernel_size=3, padding=1),
            nn.Mish(),
            nn.Conv1d(dim // 2, self.trans_dim, kernel_size=3, padding=1),
        )

        # ---- output heads ----
        # rotation head: outputs 6D rotation
        self.rot_head = nn.Sequential(
            Conv1dBlock(dim, dim, kernel_size=5),
            nn.Conv1d(dim, self.rot_dim, 1),
        )

        # translation head: UNet pathway
        self.trans_head = nn.Sequential(
            Conv1dBlock(dim, dim, kernel_size=5),
            nn.Conv1d(dim, dim, 1),
        )
        self.trans_out_proj = nn.Conv1d(dim, self.trans_dim, 1)

        # translation direct decoder
        # clean gradient path: noised_xyz -> predicted_xyz
        # bypasses UNet entirely
        self.trans_decoder = nn.Sequential(
            nn.Conv1d(self.trans_dim, dim // 2, kernel_size=3, padding=1),
            nn.Mish(),
            nn.Conv1d(dim // 2, dim // 2, kernel_size=5, padding=2),
            nn.Mish(),
            nn.Conv1d(dim // 2, dim // 2, kernel_size=3, padding=1),
            nn.Mish(),
            nn.Conv1d(dim // 2, self.trans_dim, 1),
        )

        # learnable blend gate between UNet and direct decoder
        # sigmoid(0) = 0.5 at init, gradient decides blend
        self.trans_blend_gate = nn.Parameter(torch.zeros(1))

        # ---- UNet blocks ----
        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        num_resolutions = len(in_out)
        _horizon = horizon

        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (num_resolutions - 1)
            self.downs.append(nn.ModuleList([
                ResidualTemporalBlock(
                    dim_in,  dim_out,
                    embed_dim=time_dim, horizon=_horizon
                ),
                ResidualTemporalBlock(
                    dim_out, dim_out,
                    embed_dim=time_dim, horizon=_horizon
                ),
                Downsample1d(dim_out) if not is_last else nn.Identity()
            ]))
            if not is_last:
                _horizon = _horizon // 2

        mid_dim = dims[-1]
        self.mid_block1 = ResidualTemporalBlock(
            mid_dim, mid_dim, embed_dim=time_dim, horizon=_horizon
        )
        self.mid_block2 = ResidualTemporalBlock(
            mid_dim, mid_dim, embed_dim=time_dim, horizon=_horizon
        )

        for ind, (dim_in, dim_out) in enumerate(reversed(in_out[1:])):
            is_last = ind >= (num_resolutions - 1)
            self.ups.append(nn.ModuleList([
                ResidualTemporalBlock(
                    dim_out * 2, dim_in,
                    embed_dim=time_dim, horizon=_horizon
                ),
                ResidualTemporalBlock(
                    dim_in, dim_in,
                    embed_dim=time_dim, horizon=_horizon
                ),
                Upsample1d(dim_in) if not is_last else nn.Identity()
            ]))
            if not is_last:
                _horizon = _horizon * 2

        self.final_shared = Conv1dBlock(dim, dim, kernel_size=5)

    def forward(self, x, obj_points, time, latent=None):
        '''
        x          : [B, H, 9]   6D rot + 3D trans  (model boundary: 6D format)
        obj_points : [B, N, 3]   object point cloud in world frame
        time       : [B]         diffusion timestep
        latent     : [B, latent_dim] or None

        returns:
            x_out       : [B, H, 9]   predicted clean trajectory
            rel_weights : [B, N]      grasp relevance per point
                                      used in p_losses for supervision
        '''
        B, H, _ = x.shape

        # ---- positional embedding ----
        pos_idx = torch.arange(H, device=x.device)
        pos_emb = self.horizon_embed(pos_idx)              # [H, 9]
        x = x + pos_emb.unsqueeze(0)                 # [B, H, 9]

        # ---- split rot and trans ----
        rot_in = x[..., :self.rot_dim].permute(0, 2, 1)  # [B, 6, H]
        trans_in = x[..., self.rot_dim:].permute(0, 2, 1)  # [B, 3, H]

        # ---- input projections ----
        rot_in_proj = self.rot_input_proj(rot_in)         # [B, 6, H]
        trans_in_proj = self.trans_input_proj(trans_in)     # [B, 3, H]
        x_proc = torch.cat(
            [rot_in_proj, trans_in_proj], dim=1
        )                                                   # [B, 9, H]

        # ---- time embedding ----
        t = self.time_mlp(time)                             # [B, dim]

        # ---- object conditioning ----
        # obj_points: [B, N, 3]  passed directly, no permute needed
        # surface_tokens: [B, N+2, dim]
        #   token 0:   global summary (coarse object)
        #   token 1:   orient global  (dominant gripper orientation)
        #   token 2..: surface tokens (per point: world xyz + normal + feat)
        # rel_weights: [B, N]  returned for p_losses supervision
        # data comes in as [B, 3, N] — permute to [B, N, 3] for ObjectConditioningModule
        surface_tokens, rel_weights = self.obj_cond(
            obj_points.permute(0, 2, 1))

        # add latent to all tokens if provided
        if latent is not None:
            z_latent = self.latent_proj(latent)       # [B, dim]
            surface_tokens = surface_tokens + z_latent.unsqueeze(1)

        # ---- UNet encoder ----
        h_skips = []
        for resnet, resnet2, downsample in self.downs:
            x_proc = resnet(x_proc, t, surface_tokens)
            x_proc = resnet2(x_proc, t, surface_tokens)
            h_skips.append(x_proc)
            x_proc = downsample(x_proc)

        # ---- UNet bottleneck ----
        x_proc = self.mid_block1(x_proc, t, surface_tokens)
        x_proc = self.mid_block2(x_proc, t, surface_tokens)

        # ---- UNet decoder ----
        for resnet, resnet2, upsample in self.ups:
            x_proc = torch.cat((x_proc, h_skips.pop()), dim=1)
            x_proc = resnet(x_proc, t, surface_tokens)
            x_proc = resnet2(x_proc, t, surface_tokens)
            x_proc = upsample(x_proc)

        x_shared = self.final_shared(x_proc)                # [B, dim, H]

        # ---- rotation head ----
        rot_out = self.rot_head(x_shared)                   # [B, 6, H]

        # ---- translation: UNet pathway ----
        trans_unet = self.trans_head(x_shared)              # [B, dim, H]
        trans_unet = self.trans_out_proj(trans_unet)        # [B, 3, H]

        # ---- translation: direct decoder pathway ----
        # uses raw trans_in before UNet mixing with rotation
        # provides clean gradient path for translation
        trans_direct = self.trans_decoder(trans_in)         # [B, 3, H]

        # ---- blend both translation pathways ----
        gate = torch.sigmoid(self.trans_blend_gate)
        trans_out = gate * trans_unet + (1 - gate) * trans_direct  # [B, 3, H]

        # ---- combine and reshape ----
        x_out = torch.cat([rot_out, trans_out], dim=1)      # [B, 9, H]
        x_out = einops.rearrange(x_out, 'b t h -> b h t')   # [B, H, 9]

        return x_out, rel_weights
