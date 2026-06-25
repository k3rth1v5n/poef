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

    def forward(self, x, t, globc):
        '''
        x     : [B, inp_channels, H]
        t     : [B, embed_dim]
        globc : [B, N, embed_dim]
        '''
        out = self.blocks[0](x)

        # time conditioning
        scale, shift = self.time_mlp(t).chunk(2, dim=1)
        out = out * (1 + scale) + shift

        # cross attention to surface tokens (deep levels only)
        # globc contains:
        #   global summary token   (coarse object understanding)
        #   orient global token    (dominant gripper orientation)
        #   surface tokens         (per point: world xyz + normal + features)
        if self.use_attn:
            q = self.norm_cross(out.permute(0, 2, 1))   # [B, H, C]
            k = self.to_k(globc)                         # [B, N, C]
            v = self.to_v(globc)                         # [B, N, C]
            attn_out, _ = self.attn(q, k, v)
            out = out + attn_out.permute(0, 2, 1)        # [B, C, H]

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

        self.rot_dim = 6    # 6D rotation representation
        self.trans_dim = 3  # XYZ translation
        assert transition_dim == self.rot_dim + self.trans_dim, \
            f"transition_dim must be {self.rot_dim + self.trans_dim}, got {transition_dim}"

        dims = [transition_dim, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))
        time_dim = dim

        # ---- time embedding ----
        # reduced from 4x to 2x expansion — time signal doesn't need that capacity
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

        # translation head: single UNet pathway (dual pathway removed)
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
            # only attend to surface tokens at bottom 2 encoder levels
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
        # mid blocks always use attention — bottleneck is where object
        # conditioning matters most
        self.mid_block1 = ResidualTemporalBlock(
            mid_dim, mid_dim, embed_dim=time_dim, horizon=_horizon, use_attn=True
        )
        self.mid_block2 = ResidualTemporalBlock(
            mid_dim, mid_dim, embed_dim=time_dim, horizon=_horizon, use_attn=True
        )

        for ind, (dim_in, dim_out) in enumerate(reversed(in_out[1:])):
            is_last = ind >= (num_resolutions - 1)
            # mirror encoder: attend at bottom 2 decoder levels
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
        pos_emb = self.horizon_embed(pos_idx)       # [H, 9]
        x = x + pos_emb.unsqueeze(0)               # [B, H, 9]

        # ---- split rot and trans ----
        rot_in   = x[..., :self.rot_dim].permute(0, 2, 1)   # [B, 6, H]
        trans_in = x[..., self.rot_dim:].permute(0, 2, 1)   # [B, 3, H]

        # ---- input projections ----
        rot_in_proj   = self.rot_input_proj(rot_in)          # [B, 6, H]
        trans_in_proj = self.trans_input_proj(trans_in)      # [B, 3, H]
        x_proc = torch.cat([rot_in_proj, trans_in_proj], dim=1)  # [B, 9, H]

        # ---- time embedding ----
        t = self.time_mlp(time)                              # [B, dim]

        # ---- object conditioning ----
        # data comes in as [B, 3, N] — permute to [B, N, 3] for ObjectConditioningModule
        # surface_tokens: [B, N+2, dim]
        #   token 0:   global summary (coarse object)
        #   token 1:   orient global  (dominant gripper orientation)
        #   token 2..: surface tokens (per point: world xyz + normal + feat)
        # rel_weights: [B, N]  returned for p_losses supervision
        surface_tokens, rel_weights = self.obj_cond(
            obj_points.permute(0, 2, 1))

        # add latent to all tokens if provided
        if latent is not None:
            z_latent = self.latent_proj(latent)              # [B, dim]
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

        x_shared = self.final_shared(x_proc)                 # [B, dim, H]

        # ---- rotation head ----
        rot_out = self.rot_head(x_shared)                    # [B, 6, H]

        # ---- translation head (single pathway) ----
        trans_out = self.trans_head(x_shared)                # [B, 3, H]

        # ---- combine and reshape ----
        x_out = torch.cat([rot_out, trans_out], dim=1)       # [B, 9, H]
        x_out = einops.rearrange(x_out, 'b t h -> b h t')    # [B, H, 9]

        return x_out, rel_weights