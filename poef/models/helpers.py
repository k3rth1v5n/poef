import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import einops
from einops.layers.torch import Rearrange
import pdb

import diffuser.utils as utils

# -----------------------------------------------------------------------------#
# ---------------------------------- modules ----------------------------------#
# -----------------------------------------------------------------------------#


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


# class Downsample1d(nn.Module):
#     def __init__(self, dim):
#         super().__init__()
#         self.conv = nn.Conv1d(dim, dim, 3, 2, 1)

#     def forward(self, x):
#         return self.conv(x)
class Downsample1d(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)

# class Upsample1d(nn.Module):
#     def __init__(self, dim):
#         super().__init__()
#         self.conv = nn.ConvTranspose1d(dim, dim, 4, 2, 1)

#     def forward(self, x):
#         return self.conv(x)


class Upsample1d(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.ConvTranspose1d(
            dim, dim,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1
        )

    def forward(self, x):
        return self.conv(x)


class Conv1dBlock(nn.Module):
    '''
        Conv1d --> GroupNorm --> Mish
    '''

    def __init__(self, inp_channels, out_channels, kernel_size, n_groups=8):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv1d(inp_channels, out_channels,
                      kernel_size, padding=kernel_size // 2),
            Rearrange('batch channels horizon -> batch channels 1 horizon'),
            nn.GroupNorm(n_groups, out_channels),
            Rearrange('batch channels 1 horizon -> batch channels horizon'),
            nn.Mish(),
        )

    def forward(self, x):
        return self.block(x)


# -----------------------------------------------------------------------------#
# ---------------------------------- sampling ---------------------------------#
# -----------------------------------------------------------------------------#

def extract(a, t, x_shape):
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))


def cosine_beta_schedule(timesteps, s=0.008, dtype=torch.float32):
    """
    cosine schedule
    as proposed in https://openreview.net/forum?id=-NEXDKk8gZ
    """
    steps = timesteps + 1
    x = np.linspace(0, steps, steps)
    alphas_cumprod = np.cos(((x / steps) + s) / (1 + s) * np.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    betas_clipped = np.clip(betas, a_min=0, a_max=0.999)
    return torch.tensor(betas_clipped, dtype=dtype)


# def apply_conditioning(x, conditions, action_dim):

#     for t, val in conditions.items():
#         # if t == 0:
#         #     x[:, t, :] = val.clone()
#         # else:
#         temp = val.clone()[:, 10:]
#         x[:, t, 7:] = temp
#     return x
# def apply_conditioning(x, conditions, action_dim):
#     """
#     x: (B, H, 9)  -> [r6(6) | zxy(3)]
#     conditions: dict with keys {0, H-1}
#         val: (B,12) -> [R(9) | zxy(3)]
#     """

#     B, H, _ = x.shape

#     for t, val in conditions.items():

#         val = val.to(x.device)
#         if val.ndim == 1:
#             val = val.unsqueeze(0)

#         # -------------------------
#         # Convert R(9) -> r6(6)
#         # -------------------------
#         R = val[:, :9]
#         # r6 = torch.cat([R[:, :, 0], R[:, :, 1]], dim=-1)

#         zxy = val[:, 9:]  # (B,3)  [z, x, y]

#         if t == 0:
#             # Full pose conditioning
#             x[:, 0, :] = torch.cat([R, zxy], dim=-1)

#         elif t == H - 1:
#             # Only condition x,y (keep z + rotation free)

#             # zxy order = [z, x, y]
#             x[:, H - 1, 10] = zxy[:, 1]  # x
#             x[:, H - 1, 11] = zxy[:, 2]  # y

#         # nothing else touched

#     return x

# def apply_conditioning(x, conditions, action_dim):
#     """
#     x: (B, H, 9)  -> [r6(6) | zxy(3)]
#     conditions: dict with keys {0, H-1}
#         val: (B,12) -> [R(9) | zxy(3)]
#     """

#     B, H, _ = x.shape

#     for t, val in conditions.items():

#         val = val.to(x.device)
#         if val.ndim == 1:
#             val = val.unsqueeze(0)

#         # -------------------------
#         # Convert R(9) -> r6(6)
#         # -------------------------
#         R = val[:, :9].reshape(-1, 3, 3)
#         r6 = torch.cat([R[:, :, 0], R[:, :, 1]], dim=-1)

#         zxy = val[:, 9:]  # (B,3)  [z, x, y]

#         if t == 0:
#             # Full pose conditioning
#             x[:, 0, :] = torch.cat([r6, zxy], dim=-1)

#         elif t == H - 1:
#             # Only condition x,y (keep z + rotation free)

#             # zxy order = [z, x, y]
#             x[:, H - 1, 7] = zxy[:, 1]  # x
#             x[:, H - 1, 8] = zxy[:, 2]  # y

#         # nothing else touched

#     return x
# def apply_conditioning(x, conditions, action_dim):
#     """
#     Apply conditioning to diffusion tensor `x` based on provided conditions.

#     - For timesteps `t=0` to `t=15`: condition on both joints + SDF (full vector).
#     - For timestep `t=16`: condition only on SDF part.

#     Parameters:
#     - x: Tensor of shape [batch_size, horizon, transition_dim].
#     - conditions: Dictionary {timestep: condition_tensor}.
#     - action_dim: Number of action dimensions (joint values).
#     """
#     for t, val in conditions.items():
#         # Ensure `val` has batch dimension and matches device
#         val = val.to(x.device)
#         if val.ndim == 1:
#             val = val.unsqueeze(0)
#         if val.shape[1] == 12:
#             action_dim += 3  # This makes it from zxy
#         # Condition on both joints + SDF for all timesteps except the last one
#         if t < x.shape[1] - 1:
#             x[:, t, :] = val
#         else:  # Condition only on SDF for the last timestep
#             sdf_part = val[:, action_dim:]  # Extract SDF part
#             x[:, t, action_dim:] = sdf_part
#     return x
def apply_conditioning(x, conditions, action_dim):
    """
    Apply conditioning to diffusion tensor x based on provided conditions.

    - At t=0: condition on both joints + SDF (full vector)
    - At other timesteps: condition only on SDF part
    """
    for t, val in conditions.items():
        # Ensure val has batch dimension
        if val.ndim == 1:
            val = val.unsqueeze(0).to(x.device)
        else:
            val = val.to(x.device)

        if t == 0:
            # Full conditioning (joints + sdf)
            x[:, t, :] = val
        # else:
        #     # Partial conditioning (only sdf)
        #     sdf_part = val[:, action_dim:]
        #     x[:, t, action_dim:] = sdf_part
    return x

# -----------------------------------------------------------------------------#
# ---------------------------------- losses -----------------------------------#
# -----------------------------------------------------------------------------#


class WeightedLoss(nn.Module):

    def __init__(self, weights, action_dim):
        super().__init__()
        self.register_buffer('weights', weights)
        self.action_dim = action_dim

    def forward(self, pred, targ):
        '''
            pred, targ : tensor
                [ batch_size x horizon x transition_dim ]
        '''
        loss = self._loss(pred, targ)
        # print(self.weights.shape)
        # print(pred.shape)
        # print(targ.shape)
        weighted_loss = (loss * self.weights).mean()
        a0_loss = (loss[:, 0, :self.action_dim] /
                   self.weights[0, :self.action_dim]).mean()
        return weighted_loss, {'a0_loss': a0_loss}

# class WeightedLoss(nn.Module):
#     def __init__(self, weights, action_dim):
#         super().__init__()
#         self.register_buffer('weights', weights)
#         self.action_dim = action_dim

#     def forward(self, pred, targ):
#         '''
#             pred, targ : tensor
#                 [ batch_size x horizon x transition_dim ]
#         '''
#         loss = self._loss(pred, targ)  # (B, H, 6)

#         rot_loss = loss[..., :3].mean()
#         xyz_loss = loss[..., 3:].mean()
#         print(f"rot: {rot_loss.item():.4f} | xyz: {xyz_loss.item():.4f} | ratio: {xyz_loss.item()/(rot_loss.item()+1e-8):.2f}x")

#         weighted_loss = (loss * self.weights).mean()
#         a0_loss = (loss[:, 0, :self.action_dim] /
#                    self.weights[0, :self.action_dim]).mean()
#         return weighted_loss, {'a0_loss': a0_loss, 'rot_loss': rot_loss.detach(), 'xyz_loss': xyz_loss.detach()}


class ValueLoss(nn.Module):
    def __init__(self, *args):
        super().__init__()
        pass

    def forward(self, pred, targ):
        loss = self._loss(pred, targ).mean()

        if len(pred) > 1:
            corr = np.corrcoef(
                utils.to_np(pred).squeeze(),
                utils.to_np(targ).squeeze()
            )[0, 1]
        else:
            corr = np.NaN

        info = {
            'mean_pred': pred.mean(), 'mean_targ': targ.mean(),
            'min_pred': pred.min(), 'min_targ': targ.min(),
            'max_pred': pred.max(), 'max_targ': targ.max(),
            'corr': corr,
        }

        return loss, info


class WeightedL1(WeightedLoss):

    def _loss(self, pred, targ):
        return torch.abs(pred - targ)


class WeightedL2(WeightedLoss):

    def _loss(self, pred, targ):
        return F.mse_loss(pred, targ, reduction='none')


class ValueL1(ValueLoss):

    def _loss(self, pred, targ):
        return torch.abs(pred - targ)


class ValueL2(ValueLoss):

    def _loss(self, pred, targ):
        return F.mse_loss(pred, targ, reduction='none')


Losses = {
    'l1': WeightedL1,
    'l2': WeightedL2,
    'value_l1': ValueL1,
    'value_l2': ValueL2,
}
