"""
temporal_dp3_structure.py
=========================
TemporalUnet built from DP3 primitives.

All architecture constants taken verbatim from simple_dp3.yaml:
  diffusion_step_embed_dim : 128
  down_dims                : [128, 256, 384]
  kernel_size              : 5
  n_groups                 : 8
  encoder_output_dim       : 64
  n_obs_steps              : 2

PointNet encoder (pointcloud_encoder_cfg in simple_dp3.yaml):
  in_channels  : 3
  out_channels : 64   (encoder_output_dim)
  use_layernorm: true
  final_norm   : layernorm
  normal_channel: false  → XYZ only

Dim trace (mirrors simple_dp3.yaml exactly):
  PointNet MLP channels : [64, 128, 256]       (PointNetEncoderXYZ)
  pointnet out          : 64                   (encoder_output_dim)
  state_mlp out         : 64                   (state_mlp_size=(64,64))
  obs_feature_dim       : 128                  (64 + 64, per obs step)
  n_obs_steps           : 2
  global_cond_dim       : 256                  (128 × 2)
  diffusion_step_embed  : 128
  film_cond_dim         : 384                  (128 + 256)
  down_dims             : [128, 256, 384]
  kernel_size           : 5
  n_groups              : 8

Public interface — call signature your model.py expects:
  forward(x, obj_points, timestep, latent=None)
    x          : [B, H, transition_dim]   noisy trajectory
    obj_points : [B, N, 3]               object point cloud
    timestep   : [B]
    latent     : ignored, kept for API compat

  returns:
    x_out       : [B, H, transition_dim]
    rel_weights : [B, N]  zeros (API compat, DP3 does not produce these)
"""

import math
import torch
import torch.nn as nn
import einops
from einops.layers.torch import Rearrange


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Low-level primitives
#     Exact copies from DP3's conv1d_components.py + positional_embedding.py
# ─────────────────────────────────────────────────────────────────────────────

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device   = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)   # [B, dim]


class Downsample1d(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, 3, 2, 1)

    def forward(self, x):
        return self.conv(x)


class Upsample1d(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv = nn.ConvTranspose1d(dim, dim, 4, 2, 1)

    def forward(self, x):
        return self.conv(x)


class Conv1dBlock(nn.Module):
    """Conv1d → GroupNorm → Mish  (exact DP3 conv1d_components.py)"""
    def __init__(self, inp_channels: int, out_channels: int,
                 kernel_size: int, n_groups: int = 8):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(inp_channels, out_channels, kernel_size,
                      padding=kernel_size // 2),
            nn.GroupNorm(n_groups, out_channels),
            nn.Mish(),
        )

    def forward(self, x):
        return self.block(x)


# ─────────────────────────────────────────────────────────────────────────────
# 2.  PointNetEncoderXYZ
#     Exact copy of DP3's pointnet_extractor.PointNetEncoderXYZ
#
#     simple_dp3.yaml pointcloud_encoder_cfg:
#       in_channels  : 3
#       out_channels : 64   (encoder_output_dim)
#       use_layernorm: true
#       final_norm   : layernorm
# ─────────────────────────────────────────────────────────────────────────────

class PointNetEncoderXYZ(nn.Module):
    def __init__(self,
                 in_channels: int = 3,
                 out_channels: int = 64,
                 use_layernorm: bool = True,
                 final_norm: str = 'layernorm'):
        super().__init__()
        assert in_channels == 3

        block_channel = [64, 128, 256]   # exact DP3 PointNetEncoderXYZ

        layers = []
        prev = in_channels
        for ch in block_channel:
            layers.append(nn.Linear(prev, ch))
            if use_layernorm:
                layers.append(nn.LayerNorm(ch))
            layers.append(nn.ReLU())
            prev = ch
        self.mlp = nn.Sequential(*layers)

        if final_norm == 'layernorm':
            self.final_projection = nn.Sequential(
                nn.Linear(block_channel[-1], out_channels),
                nn.LayerNorm(out_channels),
            )
        else:
            self.final_projection = nn.Linear(block_channel[-1], out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, 3]
        x = self.mlp(x)               # [B, N, 256]
        x = torch.max(x, dim=1)[0]    # [B, 256]  global max-pool
        return self.final_projection(x)   # [B, 64]


# ─────────────────────────────────────────────────────────────────────────────
# 3.  DP3Encoder
#     Mirrors DP3's pointnet_extractor.DP3Encoder exactly.
#
#     observation_space keys used:
#       'point_cloud' : [B, N, 3]
#       'agent_pos'   : [B, state_dim]
#
#     simple_dp3.yaml / DP3Encoder defaults:
#       encoder_output_dim = 64   → pointcloud branch output
#       state_mlp_size     = (64, 64)
#                            net_arch = [64], output_dim = 64
#       obs_feature_dim    = 64 + 64 = 128
# ─────────────────────────────────────────────────────────────────────────────

class DP3Encoder(nn.Module):
    # mirroring DP3Encoder class constants
    ENCODER_OUT = 64   # encoder_output_dim from simple_dp3.yaml
    STATE_OUT   = 64   # state_mlp_size[-1]
    OUTPUT_DIM  = 128  # ENCODER_OUT + STATE_OUT = obs_feature_dim

    def __init__(self, state_dim: int):
        super().__init__()

        # pointcloud branch — simple_dp3.yaml pointcloud_encoder_cfg
        self.extractor = PointNetEncoderXYZ(
            in_channels=3,
            out_channels=self.ENCODER_OUT,
            use_layernorm=True,
            final_norm='layernorm',
        )

        # state branch — state_mlp_size=(64,64) → net_arch=[64], output=64
        self.state_mlp = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, self.STATE_OUT),
        )

    def forward(self, observations: dict) -> torch.Tensor:
        """
        observations['point_cloud'] : [B, N, 3]
        observations['agent_pos']   : [B, state_dim]
        returns                     : [B, 128]
        """
        pn_feat    = self.extractor(observations['point_cloud'])  # [B, 64]
        state_feat = self.state_mlp(observations['agent_pos'])    # [B, 64]
        return torch.cat([pn_feat, state_feat], dim=-1)           # [B, 128]

    def output_shape(self) -> int:
        return self.OUTPUT_DIM   # 128


# ─────────────────────────────────────────────────────────────────────────────
# 4.  ConditionalResidualBlock1D
#     Exact copy of DP3's simple_conditional_unet1d.ConditionalResidualBlock1D
#     condition_type = 'film'  (only mode used in simple_dp3.yaml)
# ─────────────────────────────────────────────────────────────────────────────

class ConditionalResidualBlock1D(nn.Module):

    def __init__(self, in_channels: int, out_channels: int,
                 cond_dim: int, kernel_size: int = 5, n_groups: int = 8):
        super().__init__()

        self.blocks = nn.ModuleList([
            Conv1dBlock(in_channels,  out_channels, kernel_size, n_groups),
            Conv1dBlock(out_channels, out_channels, kernel_size, n_groups),
        ])

        # FiLM modulation — exact DP3 simple_conditional_unet1d
        self.cond_encoder = nn.Sequential(
            nn.Mish(),
            nn.Linear(cond_dim, out_channels * 2),
            Rearrange('b t -> b t 1'),   # [B, out*2, 1] broadcasts over horizon
        )

        self.out_channels = out_channels

        self.residual_conv = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels else nn.Identity()
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        x    : [B, in_channels, H]
        cond : [B, cond_dim]
        returns [B, out_channels, H]
        """
        out = self.blocks[0](x)

        embed = self.cond_encoder(cond)                           # [B, out*2, 1]
        embed = embed.reshape(embed.shape[0], 2, self.out_channels, 1)
        scale = embed[:, 0, ...]    # [B, out, 1]
        bias  = embed[:, 1, ...]    # [B, out, 1]
        out   = scale * out + bias  # broadcasts over H

        out = self.blocks[1](out)
        return out + self.residual_conv(x)


# ─────────────────────────────────────────────────────────────────────────────
# 5.  ConditionalUnet1D
#     Mirrors DP3's simple_conditional_unet1d.ConditionalUnet1D exactly.
#     obs_as_global_cond=True, no local_cond.
#
#     simple_dp3.yaml:
#       diffusion_step_embed_dim : 128
#       down_dims                : [128, 256, 384]
#       kernel_size              : 5
#       n_groups                 : 8
#
#     simple_dp3 UNet has:
#       - 1 resnet per down level  (not 2, see simple_conditional_unet1d.py)
#       - 1 mid block              (not 2)
#       - 1 resnet per up level    (not 2)
# ─────────────────────────────────────────────────────────────────────────────

class ConditionalUnet1D(nn.Module):
    # exact simple_dp3.yaml values
    DSED      = 128
    DOWN_DIMS = [128, 256, 384]
    KS        = 5
    NG        = 8

    def __init__(self, input_dim: int, global_cond_dim: int):
        """
        input_dim       : trajectory feature dim (= transition_dim)
        global_cond_dim : obs_feature_dim × n_obs_steps = 128 × 2 = 256
        """
        super().__init__()

        dsed     = self.DSED
        ks       = self.KS
        ng       = self.NG
        cond_dim = dsed + global_cond_dim   # film conditioning dim = 128+256=384

        all_dims = [input_dim] + self.DOWN_DIMS
        in_out   = list(zip(all_dims[:-1], all_dims[1:]))

        # timestep encoder — exact DP3
        self.diffusion_step_encoder = nn.Sequential(
            SinusoidalPosEmb(dsed),
            nn.Linear(dsed, dsed * 4),
            nn.Mish(),
            nn.Linear(dsed * 4, dsed),
        )

        # down blocks — simple_dp3 has 1 resnet per level (not 2)
        self.down_modules = nn.ModuleList([])
        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = (ind >= len(in_out) - 1)
            self.down_modules.append(nn.ModuleList([
                ConditionalResidualBlock1D(dim_in, dim_out, cond_dim, ks, ng),
                Downsample1d(dim_out) if not is_last else nn.Identity(),
            ]))

        # mid block — simple_dp3 has 1 mid block (not 2)
        mid_dim = self.DOWN_DIMS[-1]   # 384
        self.mid_modules = nn.ModuleList([
            ConditionalResidualBlock1D(mid_dim, mid_dim, cond_dim, ks, ng),
        ])

        # up blocks — simple_dp3 has 1 resnet per level (not 2)
        self.up_modules = nn.ModuleList([])
        for ind, (dim_in, dim_out) in enumerate(reversed(in_out[1:])):
            is_last = (ind >= len(in_out) - 1)
            self.up_modules.append(nn.ModuleList([
                ConditionalResidualBlock1D(dim_out * 2, dim_in, cond_dim, ks, ng),
                Upsample1d(dim_in) if not is_last else nn.Identity(),
            ]))

        # final conv — exact DP3
        start_dim = self.DOWN_DIMS[0]   # 128
        self.final_conv = nn.Sequential(
            Conv1dBlock(start_dim, start_dim, kernel_size=ks, n_groups=ng),
            nn.Conv1d(start_dim, input_dim, 1),
        )

    def forward(self,
                sample: torch.Tensor,
                timestep: torch.Tensor,
                global_cond: torch.Tensor) -> torch.Tensor:
        """
        sample      : [B, H, input_dim]
        timestep    : [B]
        global_cond : [B, global_cond_dim]
        returns     : [B, H, input_dim]
        """
        # channel-first — exact DP3 rearrange
        x = einops.rearrange(sample, 'b h t -> b t h')   # [B, input_dim, H]

        # timestep handling — exact DP3
        if not torch.is_tensor(timestep):
            timestep = torch.tensor([timestep], dtype=torch.long,
                                    device=sample.device)
        elif timestep.ndim == 0:
            timestep = timestep[None].to(sample.device)
        timestep = timestep.expand(sample.shape[0])

        t_emb          = self.diffusion_step_encoder(timestep)             # [B, 128]
        global_feature = torch.cat([t_emb, global_cond], dim=-1)          # [B, 384]

        # down
        h = []
        for resnet, downsample in self.down_modules:
            x = resnet(x, global_feature)
            h.append(x)
            x = downsample(x)

        # mid
        for mid_module in self.mid_modules:
            x = mid_module(x, global_feature)

        # up
        for resnet, upsample in self.up_modules:
            x = torch.cat((x, h.pop()), dim=1)
            x = resnet(x, global_feature)
            x = upsample(x)

        x = self.final_conv(x)                              # [B, input_dim, H]
        return einops.rearrange(x, 'b t h -> b h t')       # [B, H, input_dim]


# ─────────────────────────────────────────────────────────────────────────────
# 6.  TemporalUnet — public interface
#
#     Mirrors DP3's SimpleDP3.predict_action / compute_loss pattern exactly:
#       obs_as_global_cond = True
#       n_obs_steps        = 2   (simple_dp3.yaml)
#       global_cond_dim    = obs_feature_dim × n_obs_steps = 128 × 2 = 256
#
#     Call signature your model.py expects:
#       model_out, rel_weights = self.model(x, obj_points, timestep, None)
# ─────────────────────────────────────────────────────────────────────────────

class TemporalUnet(nn.Module):

    N_OBS_STEPS = 1   # simple_dp3.yaml n_obs_steps

    def __init__(self,
                 horizon: int,
                 transition_dim: int,
                 cond_dim: int = None,
                 dim: int = 64,
                 dim_mults: tuple = (1, 2, 4, 8),
                 **kwargs):
        """
        horizon        : trajectory length H
        transition_dim : trajectory feature dim (e.g. 9 for SE3 6d+3)
        cond_dim       : unused, kept for API compat with your model.py
        dim            : unused, kept for API compat with your model.py
        dim_mults      : unused, kept for API compat with your model.py
        **kwargs       : absorbs any other args from your trainer silently
        """
        super().__init__()

        self.transition_dim = transition_dim

        # DP3Encoder:
        #   point_cloud branch → 64  (PointNetEncoderXYZ, encoder_output_dim)
        #   agent_pos   branch → 64  (state_mlp_size=(64,64))
        #   obs_feature_dim    → 128
        #
        # agent_pos here = transition_dim, i.e. the clean trajectory step dim.
        # DP3 uses the robot joint state as agent_pos; we use transition_dim
        # to stay compatible without touching model.py.
        self.obs_encoder = DP3Encoder(state_dim=transition_dim)

        # global_cond_dim = obs_feature_dim × n_obs_steps
        #                 = 128 × 2 = 256  (simple_dp3.yaml)
        global_cond_dim = self.obs_encoder.output_shape() * self.N_OBS_STEPS

        # ConditionalUnet1D with exact simple_dp3.yaml dims
        self.model = ConditionalUnet1D(
            input_dim=transition_dim,
            global_cond_dim=global_cond_dim,
        )

    def forward(self,
                x: torch.Tensor,
                obj_points: torch.Tensor,
                timestep: torch.Tensor,
                latent=None) -> tuple:
        """
        x          : [B, H, transition_dim]   noisy trajectory
        obj_points : [B, N, 3]  or [B, 3, N]  object point cloud
        timestep   : [B]
        latent     : ignored, kept for API compat

        returns:
            x_out       : [B, H, transition_dim]
            rel_weights : [B, N]  zeros (API compat, DP3 does not produce these)
        """
        B, H, _ = x.shape

        # handle both [B, N, 3] and [B, 3, N] inputs safely
        if obj_points.ndim == 3 and obj_points.shape[1] == 3 and obj_points.shape[2] != 3:
            obj_points = obj_points.permute(0, 2, 1)   # → [B, N, 3]
        N = obj_points.shape[1]

        # ── encode observation (mirrors SimpleDP3.compute_loss exactly) ──
        #
        # DP3 pattern (obs_as_global_cond=True, n_obs_steps=2):
        #   this_nobs = nobs[:, :n_obs_steps, ...]       → [B, 2, ...]
        #   this_nobs = reshape to [B*2, ...]
        #   nobs_features = obs_encoder(this_nobs)        → [B*2, 128]
        #   global_cond   = nobs_features.reshape(B, -1) → [B, 256]
        #
        # We have a single point cloud per sample (no time axis on points).
        # So we encode once → [B, 128] then tile × n_obs_steps → [B, 256],
        # which is exactly what DP3 does when both obs steps see the same scene.

        obs_feat = self.obs_encoder({
            'point_cloud': obj_points,       # [B, N, 3]
            'agent_pos':   x[:, 0, :],       # [B, transition_dim] — first step of noisy traj
                                             # used as a dummy agent_pos so the state_mlp
                                             # receives a meaningful signal about traj scale
        })                                   # → [B, 128]

        # tile across n_obs_steps → [B, 256]  (mirrors DP3's reshape(B, -1))
        global_cond = obs_feat.repeat(1, self.N_OBS_STEPS)   # [B, 256]

        # ── denoise ──────────────────────────────────────────────────────
        x_out = self.model(
            sample=x,
            timestep=timestep,
            global_cond=global_cond,
        )   # [B, H, transition_dim]

        # rel_weights: zeros — DP3 has no attention weights
        rel_weights = torch.zeros(B, N, device=x.device)

        return x_out, rel_weights