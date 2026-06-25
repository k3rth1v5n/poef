# import torch
# import torch.nn as nn
# import einops
# from einops.layers.torch import Rearrange
# import pdb
# import pointnet
# from termcolor import cprint

# from .helpers import (
#     SinusoidalPosEmb,
#     Downsample1d,
#     Upsample1d,
#     Conv1dBlock,
# )

# import egnn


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
#         self.norm_self = nn.LayerNorm(out_channels)

#         self.attn = nn.MultiheadAttention(
#             embed_dim=out_channels,
#             num_heads=max(1, out_channels // 32),
#             batch_first=True,
#         )
#         self.norm_cross = nn.LayerNorm(out_channels)

#         self.to_k = nn.Linear(embed_dim, out_channels)
#         self.to_v = nn.Linear(embed_dim, out_channels)

#         self.ffn = nn.Sequential(
#             nn.Linear(out_channels, out_channels * 2),
#             nn.Mish(),
#             nn.Linear(out_channels * 2, out_channels),
#         )
#         self.norm_ffn = nn.LayerNorm(out_channels)

#         self.residual_conv = (
#             nn.Conv1d(inp_channels, out_channels, 1)
#             if inp_channels != out_channels else nn.Identity()
#         )

#     def forward(self, x, t, globc):
#         out = self.blocks[0](x)

#         # time conditioning — unchanged, this is correct
#         time_out = self.time_mlp(t)
#         scale, shift = time_out.chunk(2, dim=1)
#         out = out * (1 + scale) + shift

#         # self attention — LayerNorm before permute
#         q_self = self.norm_self(out.permute(0, 2, 1))    # [B, H, C]
#         self_attn_out, _ = self.temporal_self_attn(q_self, q_self, q_self)
#         out = out + self_attn_out.permute(0, 2, 1)       # plain residual

#         # cross attention to surface tokens
#         q = self.norm_cross(out.permute(0, 2, 1))        # [B, H, C]
#         k = self.to_k(globc)                              # [B, N, C]
#         v = self.to_v(globc)                              # [B, N, C]
#         cross_attn_out, _ = self.attn(q, k, v)
#         out = out + cross_attn_out.permute(0, 2, 1)      # plain residual

#         # FFN
#         ffn_in = self.norm_ffn(out.permute(0, 2, 1))   # [B, H, C]
#         ffn_out = self.ffn(ffn_in).permute(0, 2, 1)
#         out = out + ffn_out

#         out = self.blocks[1](out)
#         return out + self.residual_conv(x)


# class PointNetEncoderXYZRGB(nn.Module):
#     """Encoder for Pointcloud
#     """

#     def __init__(self,
#                  in_channels: int,
#                  out_channels: int = 1024,
#                  use_layernorm: bool = False,
#                  final_norm: str = 'none',
#                  use_projection: bool = True,
#                  **kwargs
#                  ):
#         """_summary_

#         Args:
#             in_channels (int): feature size of input (3 or 6)
#             input_transform (bool, optional): whether to use transformation for coordinates. Defaults to True.
#             feature_transform (bool, optional): whether to use transformation for features. Defaults to True.
#             is_seg (bool, optional): for segmentation or classification. Defaults to False.
#         """
#         super().__init__()
#         block_channel = [64, 128, 256, 512]
#         cprint("pointnet use_layernorm: {}".format(use_layernorm), 'cyan')
#         cprint("pointnet use_final_norm: {}".format(final_norm), 'cyan')

#         self.mlp = nn.Sequential(
#             nn.Linear(in_channels, block_channel[0]),
#             nn.LayerNorm(block_channel[0]) if use_layernorm else nn.Identity(),
#             nn.ReLU(),
#             nn.Linear(block_channel[0], block_channel[1]),
#             nn.LayerNorm(block_channel[1]) if use_layernorm else nn.Identity(),
#             nn.ReLU(),
#             nn.Linear(block_channel[1], block_channel[2]),
#             nn.LayerNorm(block_channel[2]) if use_layernorm else nn.Identity(),
#             nn.ReLU(),
#             nn.Linear(block_channel[2], block_channel[3]),
#         )

#         if final_norm == 'layernorm':
#             self.final_projection = nn.Sequential(
#                 nn.Linear(block_channel[-1], out_channels),
#                 nn.LayerNorm(out_channels)
#             )
#         elif final_norm == 'none':
#             self.final_projection = nn.Linear(block_channel[-1], out_channels)
#         else:
#             raise NotImplementedError(f"final_norm: {final_norm}")

#     def forward(self, x):
#         x = self.mlp(x)
#         x = torch.max(x, 1)[0]
#         x = self.final_projection(x)
#         return x


# class PointNetEncoderXYZ(nn.Module):
#     """Encoder for Pointcloud
#     """

#     def __init__(self,
#                  in_channels: int = 3,
#                  out_channels: int = 1024,
#                  use_layernorm: bool = False,
#                  final_norm: str = 'none',
#                  use_projection: bool = True,
#                  **kwargs
#                  ):
#         """_summary_

#         Args:
#             in_channels (int): feature size of input (3 or 6)
#             input_transform (bool, optional): whether to use transformation for coordinates. Defaults to True.
#             feature_transform (bool, optional): whether to use transformation for features. Defaults to True.
#             is_seg (bool, optional): for segmentation or classification. Defaults to False.
#         """
#         super().__init__()
#         block_channel = [64, 128, 256]
#         cprint("[PointNetEncoderXYZ] use_layernorm: {}".format(
#             use_layernorm), 'cyan')
#         cprint("[PointNetEncoderXYZ] use_final_norm: {}".format(
#             final_norm), 'cyan')

#         assert in_channels == 3, cprint(
#             f"PointNetEncoderXYZ only supports 3 channels, but got {in_channels}", "red")

#         self.mlp = nn.Sequential(
#             nn.Linear(in_channels, block_channel[0]),
#             nn.LayerNorm(block_channel[0]) if use_layernorm else nn.Identity(),
#             nn.ReLU(),
#             nn.Linear(block_channel[0], block_channel[1]),
#             nn.LayerNorm(block_channel[1]) if use_layernorm else nn.Identity(),
#             nn.ReLU(),
#             nn.Linear(block_channel[1], block_channel[2]),
#             nn.LayerNorm(block_channel[2]) if use_layernorm else nn.Identity(),
#             nn.ReLU(),
#         )

#         if final_norm == 'layernorm':
#             self.final_projection = nn.Sequential(
#                 nn.Linear(block_channel[-1], out_channels),
#                 nn.LayerNorm(out_channels)
#             )
#         elif final_norm == 'none':
#             self.final_projection = nn.Linear(block_channel[-1], out_channels)
#         else:
#             raise NotImplementedError(f"final_norm: {final_norm}")

#         self.use_projection = use_projection
#         if not use_projection:
#             self.final_projection = nn.Identity()
#             cprint("[PointNetEncoderXYZ] not use projection", "yellow")

#         VIS_WITH_GRAD_CAM = False
#         if VIS_WITH_GRAD_CAM:
#             self.gradient = None
#             self.feature = None
#             self.input_pointcloud = None
#             self.mlp[0].register_forward_hook(self.save_input)
#             self.mlp[6].register_forward_hook(self.save_feature)
#             self.mlp[6].register_backward_hook(self.save_gradient)

#     def forward(self, x):
#         x = self.mlp(x)
#         x = torch.max(x, 1)[0]
#         x = self.final_projection(x)
#         return x

#     def save_gradient(self, module, grad_input, grad_output):
#         """
#         for grad-cam
#         """
#         self.gradient = grad_output[0]

#     def save_feature(self, module, input, output):
#         """
#         for grad-cam
#         """
#         if isinstance(output, tuple):
#             self.feature = output[0].detach()
#         else:
#             self.feature = output.detach()

#     def save_input(self, module, input, output):
#         """
#         for grad-cam
#         """
#         self.input_pointcloud = input[0].detach()


# class TemporalUnet(nn.Module):

#     def __init__(self, horizon, transition_dim, cond_dim, dim=64, dim_mults=(1, 2, 4)):
#         super().__init__()

#         self.rot_dim = 6
#         self.trans_dim = 3
#         assert transition_dim == self.rot_dim + self.trans_dim

#         self.input_stem = nn.Sequential(
#             nn.Conv1d(transition_dim, dim, kernel_size=5, padding=2),
#             nn.Mish(),
#         )

#         dims = [dim, *map(lambda m: dim * m, dim_mults)]
#         in_out = list(zip(dims[:-1], dims[1:]))
#         time_dim = dim

#         self.time_mlp = nn.Sequential(
#             SinusoidalPosEmb(dim),
#             nn.Linear(dim, dim * 4),
#             nn.Mish(),
#             nn.Linear(dim * 4, dim),
#         )

#         # ── DP3 ablation: replace ObjectConditioningModule with PointNetEncoderXYZ ──
#         # PointNetEncoderXYZ outputs [B, out_channels]; we project to dim so
#         # cross-attention in ResidualTemporalBlock (embed_dim=time_dim=dim) still works.
#         self.extractor = PointNetEncoderXYZ(
#             in_channels=3,
#             out_channels=dim,       # project directly to dim=64
#             use_layernorm=False,
#             final_norm='none',
#         )
#         # No separate latent_proj or obj_cond needed for this ablation

#         self.latent_dim = 8
#         self.latent_proj = nn.Sequential(
#             nn.Linear(self.latent_dim, dim),
#             nn.Mish(),
#             nn.Linear(dim, dim),
#         )

#         # UNet — unchanged
#         self.downs = nn.ModuleList([])
#         self.ups = nn.ModuleList([])
#         num_resolutions = len(in_out)
#         _horizon = horizon

#         for ind, (dim_in, dim_out) in enumerate(in_out):
#             is_last = ind >= (num_resolutions - 1)
#             self.downs.append(nn.ModuleList([
#                 ResidualTemporalBlock(
#                     dim_in,  dim_out, embed_dim=time_dim, horizon=_horizon),
#                 ResidualTemporalBlock(
#                     dim_out, dim_out, embed_dim=time_dim, horizon=_horizon),
#                 Downsample1d(dim_out) if not is_last else nn.Identity(),
#             ]))
#             if not is_last:
#                 _horizon = _horizon // 2

#         mid_dim = dims[-1]
#         self.mid_block1 = ResidualTemporalBlock(
#             mid_dim, mid_dim, embed_dim=time_dim, horizon=_horizon)
#         self.mid_block2 = ResidualTemporalBlock(
#             mid_dim, mid_dim, embed_dim=time_dim, horizon=_horizon)

#         for ind, (dim_in, dim_out) in enumerate(reversed(in_out[1:])):
#             is_last = ind >= (num_resolutions - 1)
#             self.ups.append(nn.ModuleList([
#                 ResidualTemporalBlock(
#                     dim_out * 2, dim_in, embed_dim=time_dim, horizon=_horizon),
#                 ResidualTemporalBlock(
#                     dim_in,      dim_in, embed_dim=time_dim, horizon=_horizon),
#                 Upsample1d(dim_in) if not is_last else nn.Identity(),
#             ]))
#             if not is_last:
#                 _horizon = _horizon * 2

#         self.final_shared = Conv1dBlock(dim, dim, kernel_size=5)
#         self.rot_head = nn.Conv1d(dim, self.rot_dim,   1)
#         self.trans_head = nn.Conv1d(dim, self.trans_dim, 1)

#     def forward(self, x, obj_points, time, latent=None):
#         B, H, _ = x.shape

#         x_proc = self.input_stem(x.permute(0, 2, 1))   # [B, dim, H]

#         t = self.time_mlp(time)                          # [B, dim]

#         # ── DP3 ablation: single global token from PointNet ──────────────────
#         # obj_points: [B, 3, N]  (caller passes points in this layout)
#         points = obj_points.permute(0, 2, 1)             # [B, N, 3]
#         # [B, dim]  (max-pooled)
#         pn_feat = self.extractor(points)
#         # Expand to a sequence of length 1 so cross-attention in
#         # ResidualTemporalBlock receives [B, 1, dim] keys/values — same
#         # interface as the N+2 tokens from ObjectConditioningModule.
#         surface_tokens = pn_feat.unsqueeze(1)            # [B, 1, dim]

#         if latent is not None:
#             surface_tokens = surface_tokens + \
#                 self.latent_proj(latent).unsqueeze(1)    # [B, 1, dim]

#         # UNet — forward pass completely unchanged from here ──────────────────
#         h_skips = []
#         for resnet, resnet2, downsample in self.downs:
#             x_proc = resnet(x_proc, t, surface_tokens)
#             x_proc = resnet2(x_proc, t, surface_tokens)
#             h_skips.append(x_proc)
#             x_proc = downsample(x_proc)

#         x_proc = self.mid_block1(x_proc, t, surface_tokens)
#         x_proc = self.mid_block2(x_proc, t, surface_tokens)

#         for resnet, resnet2, upsample in self.ups:
#             x_proc = torch.cat((x_proc, h_skips.pop()), dim=1)
#             x_proc = resnet(x_proc, t, surface_tokens)
#             x_proc = resnet2(x_proc, t, surface_tokens)
#             x_proc = upsample(x_proc)

#         x_shared = self.final_shared(x_proc)
#         rot_out = self.rot_head(x_shared)              # [B, 6, H]
#         trans_out = self.trans_head(x_shared)            # [B, 3, H]

#         x_out = torch.cat([rot_out, trans_out], dim=1).permute(
#             0, 2, 1)  # [B, H, 9]
#         return x_out
import torch
import torch.nn as nn
import einops
from einops.layers.torch import Rearrange
import pdb
import pointnet
from termcolor import cprint
from typing import Dict

from .helpers import (
    SinusoidalPosEmb,
    Downsample1d,
    Upsample1d,
    Conv1dBlock,
)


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
        self.norm_self = nn.LayerNorm(out_channels)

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

        # time conditioning
        time_out = self.time_mlp(t)
        scale, shift = time_out.chunk(2, dim=1)
        out = out * (1 + scale) + shift

        # self attention
        q_self = self.norm_self(out.permute(0, 2, 1))    # [B, H, C]
        self_attn_out, _ = self.temporal_self_attn(q_self, q_self, q_self)
        out = out + self_attn_out.permute(0, 2, 1)

        # cross attention to surface tokens
        q = self.norm_cross(out.permute(0, 2, 1))        # [B, H, C]
        k = self.to_k(globc)                              # [B, N, C]
        v = self.to_v(globc)                              # [B, N, C]
        cross_attn_out, _ = self.attn(q, k, v)
        out = out + cross_attn_out.permute(0, 2, 1)

        # FFN
        ffn_in = self.norm_ffn(out.permute(0, 2, 1))     # [B, H, C]
        ffn_out = self.ffn(ffn_in).permute(0, 2, 1)
        out = out + ffn_out

        out = self.blocks[1](out)
        return out + self.residual_conv(x)


class PointNetEncoderXYZRGB(nn.Module):
    """Encoder for Pointcloud (XYZ + RGB)"""

    def __init__(self,
                 in_channels: int,
                 out_channels: int = 1024,
                 use_layernorm: bool = False,
                 final_norm: str = 'none',
                 use_projection: bool = True,
                 **kwargs
                 ):
        super().__init__()
        block_channel = [64, 128, 256, 512]
        cprint("pointnet use_layernorm: {}".format(use_layernorm), 'cyan')
        cprint("pointnet use_final_norm: {}".format(final_norm), 'cyan')

        self.mlp = nn.Sequential(
            nn.Linear(in_channels, block_channel[0]),
            nn.LayerNorm(block_channel[0]) if use_layernorm else nn.Identity(),
            nn.ReLU(),
            nn.Linear(block_channel[0], block_channel[1]),
            nn.LayerNorm(block_channel[1]) if use_layernorm else nn.Identity(),
            nn.ReLU(),
            nn.Linear(block_channel[1], block_channel[2]),
            nn.LayerNorm(block_channel[2]) if use_layernorm else nn.Identity(),
            nn.ReLU(),
            nn.Linear(block_channel[2], block_channel[3]),
        )

        if final_norm == 'layernorm':
            self.final_projection = nn.Sequential(
                nn.Linear(block_channel[-1], out_channels),
                nn.LayerNorm(out_channels)
            )
        elif final_norm == 'none':
            self.final_projection = nn.Linear(block_channel[-1], out_channels)
        else:
            raise NotImplementedError(f"final_norm: {final_norm}")

    def forward(self, x):
        x = self.mlp(x)
        x = torch.max(x, 1)[0]
        x = self.final_projection(x)
        return x


class PointNetEncoderXYZ(nn.Module):
    """Encoder for Pointcloud (XYZ only)"""

    def __init__(self,
                 in_channels: int = 3,
                 out_channels: int = 1024,
                 use_layernorm: bool = False,
                 final_norm: str = 'none',
                 use_projection: bool = True,
                 **kwargs
                 ):
        super().__init__()
        block_channel = [64, 128, 256]
        cprint("[PointNetEncoderXYZ] use_layernorm: {}".format(
            use_layernorm), 'cyan')
        cprint("[PointNetEncoderXYZ] use_final_norm: {}".format(
            final_norm), 'cyan')

        assert in_channels == 3, cprint(
            f"PointNetEncoderXYZ only supports 3 channels, but got {in_channels}", "red")

        self.mlp = nn.Sequential(
            nn.Linear(in_channels, block_channel[0]),
            nn.LayerNorm(block_channel[0]) if use_layernorm else nn.Identity(),
            nn.ReLU(),
            nn.Linear(block_channel[0], block_channel[1]),
            nn.LayerNorm(block_channel[1]) if use_layernorm else nn.Identity(),
            nn.ReLU(),
            nn.Linear(block_channel[1], block_channel[2]),
            nn.LayerNorm(block_channel[2]) if use_layernorm else nn.Identity(),
            nn.ReLU(),
        )

        if final_norm == 'layernorm':
            self.final_projection = nn.Sequential(
                nn.Linear(block_channel[-1], out_channels),
                nn.LayerNorm(out_channels)
            )
        elif final_norm == 'none':
            self.final_projection = nn.Linear(block_channel[-1], out_channels)
        else:
            raise NotImplementedError(f"final_norm: {final_norm}")

        self.use_projection = use_projection
        if not use_projection:
            self.final_projection = nn.Identity()
            cprint("[PointNetEncoderXYZ] not use projection", "yellow")

        VIS_WITH_GRAD_CAM = False
        if VIS_WITH_GRAD_CAM:
            self.gradient = None
            self.feature = None
            self.input_pointcloud = None
            self.mlp[0].register_forward_hook(self.save_input)
            self.mlp[6].register_forward_hook(self.save_feature)
            self.mlp[6].register_backward_hook(self.save_gradient)

    def forward(self, x):
        x = self.mlp(x)
        x = torch.max(x, 1)[0]
        x = self.final_projection(x)
        return x

    def save_gradient(self, module, grad_input, grad_output):
        self.gradient = grad_output[0]

    def save_feature(self, module, input, output):
        if isinstance(output, tuple):
            self.feature = output[0].detach()
        else:
            self.feature = output.detach()

    def save_input(self, module, input, output):
        self.input_pointcloud = input[0].detach()


# ── DP3Encoder without agent_pos — point cloud only ──────────────────────────

class DP3Encoder(nn.Module):
    """
    DP3Encoder with the agent_pos / state_mlp path removed.
    For one-shot grasping from a fixed home position where
    agent_pos is constant and adds no information.
    """

    def __init__(self,
                 observation_space: Dict,
                 out_channel: int = 256,
                 pointcloud_encoder_cfg=None,
                 use_pc_color: bool = False,
                 pointnet_type: str = 'pointnet',
                 **kwargs,
                 ):
        super().__init__()

        self.point_cloud_key = 'point_cloud'
        self.n_output_channels = out_channel

        self.point_cloud_shape = observation_space[self.point_cloud_key]

        cprint(
            f"[DP3Encoder] point cloud shape: {self.point_cloud_shape}", "yellow")
        cprint(f"[DP3Encoder] out_channels: {self.n_output_channels}", "red")

        self.use_pc_color = use_pc_color
        self.pointnet_type = pointnet_type

        # if pointnet_type == "pointnet":
        #     if use_pc_color:
        #         pointcloud_encoder_cfg.in_channels = 6
        #         self.extractor = PointNetEncoderXYZRGB(
        #             **pointcloud_encoder_cfg)
        #     else:
        #         pointcloud_encoder_cfg.in_channels = 3
        #         self.extractor = PointNetEncoderXYZ(**pointcloud_encoder_cfg)
        # else:
        #     raise NotImplementedError(f"pointnet_type: {pointnet_type}")
        if use_pc_color:
            pointcloud_encoder_cfg["in_channels"] = 6
            self.extractor = PointNetEncoderXYZRGB(**pointcloud_encoder_cfg)
        else:
            pointcloud_encoder_cfg["in_channels"] = 3
            self.extractor = PointNetEncoderXYZ(**pointcloud_encoder_cfg)

    def forward(self, observations: Dict) -> torch.Tensor:
        points = observations[self.point_cloud_key]
        assert len(points.shape) == 3, \
            cprint(
                f"point cloud shape: {points.shape}, length should be 3", "red")

        pn_feat = self.extractor(points)    # [B, out_channel]
        return pn_feat

    def output_shape(self):
        return self.n_output_channels


# ── TemporalUnet ──────────────────────────────────────────────────────────────

class TemporalUnet(nn.Module):

    def __init__(self, horizon, transition_dim, cond_dim, dim=64, dim_mults=(1, 2, 4),
                 pointcloud_encoder_cfg=None, use_pc_color=False, pointnet_type='pointnet'):
        super().__init__()

        self.rot_dim = 6
        self.trans_dim = 3
        assert transition_dim == self.rot_dim + self.trans_dim

        self.input_stem = nn.Sequential(
            nn.Conv1d(transition_dim, dim, kernel_size=5, padding=2),
            nn.Mish(),
        )

        dims = [dim, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))
        time_dim = dim

        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(dim),
            nn.Linear(dim, dim * 4),
            nn.Mish(),
            nn.Linear(dim * 4, dim),
        )

        # ── DP3 point-cloud-only encoder (mirrors DP3Encoder, no agent_pos) ──
        # observation_space just needs point_cloud shape for the encoder init
        _obs_space = {'point_cloud': (300, 3)}   # (N, 3) — match your dataset

        # Build a simple cfg object if none passed — matches DP3Encoder style
        from types import SimpleNamespace
        if pointcloud_encoder_cfg is None:
            pointcloud_encoder_cfg = {
                "out_channels": dim,
                "use_layernorm": False,
                "final_norm": "none",
            }
        else:
            # override out_channels so features map directly to dim for cross-attn
            pointcloud_encoder_cfg.out_channels = dim

        self.extractor = DP3Encoder(
            observation_space=_obs_space,
            # [B, dim] — feeds cross-attn directly
            out_channel=dim,
            pointcloud_encoder_cfg=pointcloud_encoder_cfg,
            use_pc_color=use_pc_color,
            pointnet_type=pointnet_type,
        )

        self.latent_dim = 8
        self.latent_proj = nn.Sequential(
            nn.Linear(self.latent_dim, dim),
            nn.Mish(),
            nn.Linear(dim, dim),
        )

        # UNet
        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        num_resolutions = len(in_out)
        _horizon = horizon

        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (num_resolutions - 1)
            self.downs.append(nn.ModuleList([
                ResidualTemporalBlock(
                    dim_in,  dim_out, embed_dim=time_dim, horizon=_horizon),
                ResidualTemporalBlock(
                    dim_out, dim_out, embed_dim=time_dim, horizon=_horizon),
                Downsample1d(dim_out) if not is_last else nn.Identity(),
            ]))
            if not is_last:
                _horizon = _horizon // 2

        mid_dim = dims[-1]
        self.mid_block1 = ResidualTemporalBlock(
            mid_dim, mid_dim, embed_dim=time_dim, horizon=_horizon)
        self.mid_block2 = ResidualTemporalBlock(
            mid_dim, mid_dim, embed_dim=time_dim, horizon=_horizon)

        for ind, (dim_in, dim_out) in enumerate(reversed(in_out[1:])):
            is_last = ind >= (num_resolutions - 1)
            self.ups.append(nn.ModuleList([
                ResidualTemporalBlock(
                    dim_out * 2, dim_in, embed_dim=time_dim, horizon=_horizon),
                ResidualTemporalBlock(
                    dim_in,      dim_in, embed_dim=time_dim, horizon=_horizon),
                Upsample1d(dim_in) if not is_last else nn.Identity(),
            ]))
            if not is_last:
                _horizon = _horizon * 2

        self.final_shared = Conv1dBlock(dim, dim, kernel_size=5)
        self.rot_head = nn.Conv1d(dim, self.rot_dim,   1)
        self.trans_head = nn.Conv1d(dim, self.trans_dim, 1)

    def forward(self, x, obj_points, time, latent=None):
        B, H, _ = x.shape

        x_proc = self.input_stem(x.permute(0, 2, 1))   # [B, dim, H]
        t = self.time_mlp(time)                          # [B, dim]

        # ── DP3Encoder forward — pass observations dict, same as DP3Encoder ──
        # obj_points arrives as [B, 3, N] from the diffusion policy caller
        obs = {'point_cloud': obj_points.permute(0, 2, 1)}  # [B, N, 3]
        pn_feat = self.extractor(obs)                        # [B, dim]
        surface_tokens = pn_feat.unsqueeze(1)                # [B, 1, dim]

        if latent is not None:
            surface_tokens = surface_tokens + \
                self.latent_proj(latent).unsqueeze(1)        # [B, 1, dim]

        # UNet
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

        x_shared = self.final_shared(x_proc)
        rot_out = self.rot_head(x_shared)              # [B, 6, H]
        trans_out = self.trans_head(x_shared)            # [B, 3, H]

        x_out = torch.cat([rot_out, trans_out], dim=1).permute(
            0, 2, 1)  # [B, H, 9]
        return x_out
