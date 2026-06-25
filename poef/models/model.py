import numpy as np
import torch
from torch import nn
import pdb
from scipy.spatial import cKDTree
import diffuser.utils as utils
from .helpers import (
    cosine_beta_schedule,
    extract,
    apply_conditioning,
    Losses,
)
import math
from tools import *
import torch.nn.functional as F

'''This model gives the least error so dont modify qsample and p_losses in this'''


def clamp_geodesic_step(R_from, R_to, max_angle_rad=0.35):
    """
    Limits geodesic rotation from R_from to R_to.
    max_angle_rad ~ 0.35 rad = 20 degrees
    """

    # Relative rotation
    R_rel = torch.matmul(R_from.transpose(-1, -2), R_to)

    # Log map
    log_R = log_SO3(R_rel)

    # Extract rotation angle
    angle = torch.linalg.norm(log_R, dim=(-2, -1), keepdim=True)

    # Clamp factor
    scale = torch.clamp(max_angle_rad / (angle + 1e-8), max=1.0)

    log_R_clamped = log_R * scale

    # Reconstruct
    R_clamped = torch.matmul(R_from, torch.matrix_exp(log_R_clamped))

    return R_clamped


def biased_wgrid(n_grid, power=3, device="cpu"):

    u = torch.linspace(0, 1, n_grid, device=device, dtype=torch.float64)

    # Bias toward zero
    wgrid = math.pi * (u ** power)

    # Avoid exact 0
    wgrid[0] = 1e-8

    return wgrid


def project_SO3(R):
    """
    Projects arbitrary 3x3 matrices onto SO(3)
    using SVD.

    Input:
        R : (N, 3, 3)

    Output:
        R_proj : (N, 3, 3) valid rotation matrices
    """

    U, S, Vt = torch.linalg.svd(R)

    R_proj = torch.matmul(U, Vt)

    # Fix reflection case (determinant = -1)
    det = torch.det(R_proj)

    # Create correction matrix
    correction = torch.eye(3, device=R.device).unsqueeze(
        0).repeat(R.shape[0], 1, 1)
    correction[:, 2, 2] = torch.where(det < 0, -1.0, 1.0)

    R_proj = torch.matmul(U, torch.matmul(correction, Vt))

    return R_proj


def rot6d_to_matrix(r6):
    """
    r6: (B, H, 6)
    returns: (B, H, 3, 3)
    """

    v1 = r6[:, :, :3]   # (B, H, 3)
    v2 = r6[:, :, 3:]   # (B, H, 3)

    # Step 1: normalize v1
    b1 = torch.nn.functional.normalize(v1, dim=-1)

    # Step 2: remove projection of v2 onto b1
    dot = (b1 * v2).sum(dim=-1, keepdim=True)   # (B, H, 1)
    v2_orth = v2 - dot * b1

    # Step 3: normalize
    b2 = torch.nn.functional.normalize(v2_orth, dim=-1)

    # Step 4: cross product
    b3 = torch.cross(b1, b2, dim=-1)

    # Stack as rotation matrix
    R = torch.stack((b1, b2, b3), dim=-1)   # (B, H, 3, 3)

    return R


def log_map_SO3(R):
    """
    R: (..., 3, 3)
    Returns:
        t: (..., 3)  # axis-angle vector
    """
    eps = 1e-7

    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos_theta = (trace - 1) / 2
    cos_theta = torch.clamp(cos_theta, -1 + eps, 1 - eps)

    theta = torch.acos(cos_theta)

    skew_part = torch.stack([
        R[..., 2, 1] - R[..., 1, 2],
        R[..., 0, 2] - R[..., 2, 0],
        R[..., 1, 0] - R[..., 0, 1]
    ], dim=-1)

    sin_theta = torch.sin(theta)

    factor = 1 / (2 * sin_theta + eps)
    w = factor.unsqueeze(-1) * skew_part

    t = theta.unsqueeze(-1) * w

    # small angle approximation
    small = theta < 1e-5
    if small.any():
        t[small] = 0.5 * skew_part[small]

    return t


def hat(omega):
    """
    omega: (..., 3)
    returns: (..., 3, 3)
    """
    wx = omega[..., 0]
    wy = omega[..., 1]
    wz = omega[..., 2]

    O = torch.zeros(*omega.shape[:-1], 3, 3, device=omega.device)

    O[..., 0, 1] = -wz
    O[..., 0, 2] = wy
    O[..., 1, 0] = wz
    O[..., 1, 2] = -wx
    O[..., 2, 0] = -wy
    O[..., 2, 1] = wx

    return O


def log_SO3(R, eps=1e-6):
    """
    Log map from SO(3) to so(3).

    Args:
        R: (..., 3, 3) rotation matrices
    Returns:
        (..., 3, 3) skew-symmetric matrices
    """

    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]

    cos_theta = (trace - 1.0) / 2.0
    cos_theta = torch.clamp(cos_theta, -1.0 + eps, 1.0 - eps)

    theta = torch.acos(cos_theta)

    skew = 0.5 * (R - R.transpose(-1, -2))

    sin_theta = torch.sin(theta)

    factor = theta / (sin_theta + eps)

    # Small-angle handling
    small = theta < 1e-5
    factor = torch.where(small, torch.ones_like(factor), factor)

    # 🔥 reshape for broadcasting
    factor = factor.unsqueeze(-1).unsqueeze(-1)

    logR = factor * skew

    return logR


class GaussianDiffusion(nn.Module):
    def __init__(
        self,
        model,
        horizon,
        observation_dim,
        action_dim,
        n_timesteps=1000,
        loss_type='l1',
        clip_denoised=False,
        predict_epsilon=True,
        action_weight=1.0,
        loss_discount=1.0,
        loss_weights=None,
    ):
        super().__init__()

        self.horizon = horizon
        self.observation_dim = 2
        self.action_dim = 7
        self.transition_dim = self.observation_dim + self.action_dim
        self.model = model

        betas = cosine_beta_schedule(n_timesteps)
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat(
            [torch.ones(1, device=betas.device), alphas_cumprod[:-1]]
        )

        self.n_timesteps = int(n_timesteps)
        self.clip_denoised = clip_denoised
        self.predict_epsilon = predict_epsilon

        # Register buffers
        self.register_buffer('betas', betas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)
        self.register_buffer('alphas', alphas)
        # q(x_t | x_0)

        self.register_buffer(
            'sqrt_alphas_cumprod',
            torch.sqrt(alphas_cumprod)
        )
        self.register_buffer(
            'sqrt_one_minus_alphas_cumprod',
            torch.sqrt(1. - alphas_cumprod)
        )
        self.register_buffer(
            'log_one_minus_alphas_cumprod',
            torch.log(1. - alphas_cumprod)
        )
        self.register_buffer(
            'sqrt_recip_alphas_cumprod',
            torch.sqrt(1. / alphas_cumprod)
        )
        self.register_buffer(
            'sqrt_recipm1_alphas_cumprod',
            torch.sqrt(1. / alphas_cumprod - 1)
        )

        # q(x_{t-1} | x_t, x_0)
        posterior_variance = (
            betas
            * (1. - alphas_cumprod_prev)
            / (1. - alphas_cumprod)
        )

        self.register_buffer('posterior_variance', posterior_variance)
        self.register_buffer(
            'posterior_log_variance_clipped',
            torch.log(torch.clamp(posterior_variance, min=1e-20))
        )
        self.register_buffer(
            'posterior_mean_coef1',
            betas * torch.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod)
        )
        self.register_buffer(
            'posterior_mean_coef2',
            (1. - alphas_cumprod_prev)
            * torch.sqrt(alphas)
            / (1. - alphas_cumprod)
        )

        # Loss
        loss_weights = self.get_loss_weights(
            action_weight,
            loss_discount,
            loss_weights
        )

        self.loss_fn = Losses[loss_type](loss_weights, self.action_dim)

    def get_loss_weights(self, action_weight, discount, weights_dict, rot_weight=2.0, xyz_weight=1.0):
        self.action_weight = action_weight
        dim_weights = torch.ones(self.transition_dim, dtype=torch.float32)

        # rot: dims 0:3, xyz: dims 3:6
        dim_weights[:3] *= rot_weight
        dim_weights[3:6] *= xyz_weight

        if weights_dict is None:
            weights_dict = {}
        for ind, w in weights_dict.items():
            dim_weights[self.action_dim + ind] *= w

        discounts = discount ** torch.arange(self.horizon, dtype=torch.float)
        discounts = discounts / discounts.mean()
        loss_weights = torch.einsum('h,t->ht', discounts, dim_weights)

        loss_weights[0, :self.action_dim] = action_weight

        return loss_weights
    # ------------------------------------------ sampling ------------------------------------------#

    def IGSO3sample(self, eps, H):

        eps = float(eps)
        device = self.betas.device

        # -------------------------
        # 1️⃣ Build ω grid (float64)
        # -------------------------
        wgrid = biased_wgrid(360, power=3.0, device=device).double()
        dtype = wgrid.dtype

        Haar = (1 - torch.cos(wgrid)) / math.pi

        # -------------------------
        # 2️⃣ Build PDF
        # -------------------------
        if eps >= 1:

            lmax = 5
            lvec = torch.arange(
                0, lmax,
                device=device,
                dtype=dtype
            )

            exp_term = torch.exp(-lvec*(lvec+1)*eps**2)

            sinterm = torch.sin((lvec+0.5)*wgrid.unsqueeze(-1)) / \
                torch.sin(wgrid.unsqueeze(-1)/2).clamp(min=1e-8)

            series = (2*lvec+1)*exp_term*sinterm
            series = series.sum(dim=-1)

            pdf = Haar * series

        else:

            middleterm = (
                math.sqrt(math.pi)
                * eps**(-1.5)
                * torch.exp(torch.tensor(eps/4.0, device=device, dtype=dtype))
                * torch.exp(-((wgrid/2)**2)/eps)
            )

            bracketterm = (
                wgrid
                - torch.exp(torch.tensor(-(math.pi)**2/eps,
                                         device=device, dtype=dtype))
                * (
                    (wgrid-2*math.pi)*torch.exp(math.pi*wgrid/eps)
                    + (wgrid+2*math.pi)*torch.exp(-math.pi*wgrid/eps)
                )
            )

            den = 2*torch.sin(wgrid/2).clamp(min=1e-8)

            pdf = Haar * middleterm * bracketterm / den

        pdf = pdf.clamp(min=0)

        # -------------------------
        # 3️⃣ Normalize (trapezoidal)
        # -------------------------
        dw = wgrid[1:] - wgrid[:-1]
        area = torch.sum(0.5 * (pdf[1:] + pdf[:-1]) * dw)
        pdf = pdf / (area + 1e-12)

        cdf = torch.zeros_like(pdf)
        cdf[1:] = torch.cumsum(0.5 * (pdf[1:] + pdf[:-1]) * dw, dim=0)
        cdf = cdf / cdf[-1]

        # -------------------------
        # 4️⃣ Sample ω
        # -------------------------
        u = torch.rand(H, device=device)
        idx = torch.searchsorted(cdf, u)
        idx = torch.clamp(idx, max=wgrid.shape[0]-1)

        omega = wgrid[idx].float()   # back to float32

        # -------------------------
        # 5️⃣ Sample axis
        # -------------------------
        axis = torch.randn(H, 3, device=device)
        axis = axis / axis.norm(dim=-1, keepdim=True).clamp(min=1e-8)

        v = axis * omega.unsqueeze(-1)
        Z = torch.matrix_exp(hat(v))

        return Z

    def sample_uniform_SO3(self, B, H):

        device = self.betas.device

        # ----------------------
        # 1️⃣ Sample axis
        # ----------------------
        axis = torch.randn(B, H, 3, device=device)
        axis = axis / axis.norm(dim=-1, keepdim=True)

        # ----------------------
        # 2️⃣ Sample ω using inverse CDF
        # ----------------------
        u = torch.rand(B, H, device=device)

        # Initial guess
        omega = math.pi * u

        # Newton iterations
        for _ in range(5):
            f = (omega - torch.sin(omega)) / math.pi - u
            df = (1 - torch.cos(omega)) / math.pi
            omega = omega - f / (df + 1e-8)

        # ----------------------
        # 3️⃣ Build rotation
        # ----------------------
        v = axis * omega.unsqueeze(-1)
        R = torch.matrix_exp(hat(v))

        return R

    def predict_start_from_noise(self, x_t, t, noise):
        '''
            if self.predict_epsilon, model output is (scaled) noise;
            otherwise, model predicts x0 directly
        '''
        if self.predict_epsilon:
            return (
                extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t -
                extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
            )
        else:
            return noise

    @torch.no_grad()
    def p_sample(self, x_t, global_cond, t):
        """
        x_t : (B, H, 12) -- internal state [R_t_flat(9) | xyz_t(3)]
              Stored as 9D matrix internally, just like q_sample output.
              6D conversion happens only at model input boundary.
        """
        B, H, D = x_t.shape
        device = x_t.device

        # --------------------------------------------------
        # 1. Extract rotation matrix and translation from 12D state
        # --------------------------------------------------
        R_t = x_t[..., :9].reshape(B, H, 3, 3)   # (B, H, 3, 3)
        xyz_t = x_t[..., 9:]                         # (B, H, 3)

        # --------------------------------------------------
        # 2. Convert R_t -> 6D for model input  (consistent with p_losses)
        #    Take first two columns of R_t, stack as [col0 | col1]
        # --------------------------------------------------
        col0 = R_t[..., 0]                        # (B, H, 3)
        col1 = R_t[..., 1]                        # (B, H, 3)
        rot6d_t = torch.cat([col0, col1], dim=-1)    # (B, H, 6)

        x_t_6d = torch.cat([rot6d_t, xyz_t], dim=-1)  # (B, H, 9)

        # --------------------------------------------------
        # 3. Model predicts clean x0 in 6D space
        # --------------------------------------------------
        obj_points, latent = global_cond
        model_out = self.model(x_t_6d, obj_points, t, latent)  # (B, H, 9)

        rot6d_pred = model_out[..., :6]   # (B, H, 6)
        xyz0 = model_out[..., 6:]   # (B, H, 3)

        # --------------------------------------------------
        # 4. Convert predicted 6D -> SO(3) matrix
        #    Gram-Schmidt handles unnormalized model output safely
        # --------------------------------------------------
        R0_pred = compute_rotation_matrix_from_ortho6d(
            rot6d_pred.reshape(B * H, 6)
        ).reshape(B, H, 3, 3)                        # (B, H, 3, 3)

        # --------------------------------------------------
        # 5. Diffusion scalars  (unchanged)
        # --------------------------------------------------
        alpha_t = self.alphas[t].reshape(B, 1, 1, 1)
        beta_t = self.betas[t].reshape(B, 1, 1, 1)
        alpha_bar_t = self.alphas_cumprod[t].reshape(B, 1, 1, 1)

        alpha_bar_tm1 = torch.where(
            t == 0,
            torch.ones_like(self.alphas_cumprod[t]),
            self.alphas_cumprod[t - 1]
        ).reshape(B, 1, 1, 1)

        # --------------------------------------------------
        # 6. SO3 posterior mean  (unchanged equations)
        #    Now uses R0_pred (proper SO3) instead of raw R0_raw
        # --------------------------------------------------
        c1 = (torch.sqrt(alpha_bar_tm1) * beta_t) / (1 - alpha_bar_t)
        c2 = (torch.sqrt(alpha_t) * (1 - alpha_bar_tm1)) / (1 - alpha_bar_t)

        term1 = self.lambdaSO3(c1, R0_pred)
        term2 = self.lambdaSO3(c2, R_t)
        mu_rot = torch.matmul(term1, term2)

        # --------------------------------------------------
        # 7. SO3 posterior variance + sample  (unchanged)
        # --------------------------------------------------
        beta_tilde = ((1 - alpha_bar_tm1) / (1 - alpha_bar_t)) * beta_t
        beta_tilde_scalar = beta_tilde.reshape(B)

        Z_list = []
        for b in range(B):
            if t[b].item() == 0 or beta_tilde_scalar[b].item() < 1e-8:
                Zb = torch.eye(3, device=device).unsqueeze(0).repeat(H, 1, 1)
            else:
                Zb = self.IGSO3sample(
                    math.sqrt(beta_tilde_scalar[b].item()), H
                )
            Z_list.append(Zb.unsqueeze(0))

        Z = torch.cat(Z_list, dim=0).to(device)

        nonzero_mask = (t != 0).float().reshape(B, 1, 1, 1)

        R_prev = torch.matmul(
            mu_rot,
            nonzero_mask * Z + (1 - nonzero_mask) * torch.eye(3, device=device)
        )                                             # (B, H, 3, 3)

        # --------------------------------------------------
        # 8. Translation posterior  (unchanged)
        # --------------------------------------------------
        alpha_t_xyz = self.alphas[t].reshape(B, 1, 1)
        beta_t_xyz = self.betas[t].reshape(B, 1, 1)
        alpha_bar_t_xyz = self.alphas_cumprod[t].reshape(B, 1, 1)

        alpha_bar_tm1_xyz = torch.where(
            t == 0,
            torch.ones_like(self.alphas_cumprod[t]),
            self.alphas_cumprod[t - 1]
        ).reshape(B, 1, 1)

        coef1 = (torch.sqrt(alpha_bar_tm1_xyz) *
                 beta_t_xyz) / (1 - alpha_bar_t_xyz)
        coef2 = (torch.sqrt(alpha_t_xyz) * (1 - alpha_bar_tm1_xyz)) / \
            (1 - alpha_bar_t_xyz)

        mu_xyz = coef1 * xyz0 + coef2 * xyz_t

        beta_tilde_xyz = ((1 - alpha_bar_tm1_xyz) /
                          (1 - alpha_bar_t_xyz)) * beta_t_xyz
        nonzero_mask_xyz = (t != 0).float().reshape(B, 1, 1)

        xyz_prev = mu_xyz + nonzero_mask_xyz * \
            torch.sqrt(beta_tilde_xyz) * torch.randn_like(xyz_t)

        # --------------------------------------------------
        # 9. Combine back to 12D internal state
        #    R_prev stored as flat 9D matrix, consistent with q_sample output
        # --------------------------------------------------
        x_prev = torch.cat(
            [R_prev.reshape(B, H, 9), xyz_prev], dim=-1)  # (B, H, 12)

        return x_prev

    @torch.no_grad()
    def p_sample_loop(
        self,
        shape,
        cond,
        global_cond,
        verbose=True,
        return_diffusion=False
    ):
        device = self.betas.device
        batch_size, H, _ = shape

        # --------------------------------------------------
        # 1. Prepare global conditioning
        # --------------------------------------------------
        obj_points = global_cond.to(device)
        if obj_points.shape[0] == 1 and batch_size > 1:
            obj_points = obj_points.expand(batch_size, -1, -1)

        latent = None
        global_cond = (obj_points, latent)

        # --------------------------------------------------
        # 2. Initialize x_T as 12D internal state
        #    Rotation ~ Uniform SO(3) stored as flat 9D
        #    Translation ~ Gaussian
        # --------------------------------------------------
        R_T = self.sample_uniform_SO3(batch_size, H).to(device)  # (B, H, 3, 3)
        # (B, H, 9)  flat
        R_T = R_T.reshape(batch_size, H, 9)
        xyz_T = torch.randn(batch_size, H, 3, device=device)       # (B, H, 3)

        x = torch.cat([R_T, xyz_T], dim=-1)                        # (B, H, 12)
        x = apply_conditioning(x, cond, self.action_dim)

        if return_diffusion:
            diffusion = [x]

        progress = utils.Progress(
            self.n_timesteps) if verbose else utils.Silent()

        # --------------------------------------------------
        # 3. Reverse diffusion loop
        #    x stays 12D throughout — 6D conversion happens
        #    inside p_sample at the model input boundary only
        # --------------------------------------------------
        for i in reversed(range(self.n_timesteps)):
            timesteps = torch.full(
                (batch_size,), i, device=device, dtype=torch.long
            )

            x = self.p_sample(x, global_cond, timesteps)   # in: 12D, out: 12D
            x = apply_conditioning(x, cond, self.action_dim)

            progress.update({'t': i})

            if return_diffusion:
                diffusion.append(x)

        progress.close()

        if return_diffusion:
            return x, torch.stack(diffusion, dim=1)
        else:
            return x

    def conditional_sample(self, cond, global_cond, batch_size, horizon=None, **kwargs):

        device = self.betas.device
        horizon = horizon or self.horizon
        shape = (batch_size, horizon, self.transition_dim)
        x = self.p_sample_loop(shape, cond, global_cond, **kwargs)  # B,H,9

        return x

    # def lambdaSO3(self, gamma, R):

    #     return torch.matrix_exp(gamma*log_SO3(R))
    def lambdaSO3(self, gamma, R):
        logR = log_SO3(R)
        return torch.matrix_exp((gamma * logR).contiguous())

    def q_sample(self, x_start, t):
        """
        IGSO3 forward diffusion for rotation.
        Euclidean forward diffusion for translation.

        Returns:
            x_t     : (B, H, 12) — noised state [R_t_flat(9) | xyz_t(3)]
            eps_xyz : (B, H, 3)  — Euclidean noise added to translation
        """
        B, H, _ = x_start.shape

        R0 = x_start[..., :9].reshape(B, H, 3, 3)
        xyz0 = x_start[..., 9:]

        alpha_bar = self.alphas_cumprod[t]          # (B,)
        sqrt_alpha_bar = torch.sqrt(alpha_bar)
        sqrt_one_minus = torch.sqrt(1 - alpha_bar)

        # ----------------------------------
        # ROTATION: IGSO3 forward process
        # q(xt|x0) = IGSO3(λ(√ᾱt, R0), 1-ᾱt)
        # λ(√ᾱt, R0) = exp(√ᾱt * log(R0))
        # ----------------------------------
        s_ab = sqrt_alpha_bar.view(B, 1, 1, 1)
        # (B, H, 3, 3) skew-symmetric
        log_R0 = log_SO3(R0)
        # (B, H, 3, 3) geodesic mean
        mu_t = torch.matrix_exp(s_ab * log_R0)

        # Sample Z ~ IGSO3(I, sqrt(1-ᾱt))
        Z_list = []
        for b in range(B):
            Z_b = self.IGSO3sample(sqrt_one_minus[b].item(), H)
            Z_list.append(Z_b.unsqueeze(0))
        Z = torch.cat(Z_list, dim=0).to(x_start.device)  # (B, H, 3, 3)

        # R_t = mu_t * Z  (composition on SO3 manifold)
        R_t = torch.matmul(mu_t, Z)                  # (B, H, 3, 3)
        R_t_flat = R_t.reshape(B, H, 9)

        # ----------------------------------
        # TRANSLATION: standard Euclidean DDPM
        # xyz_t = √ᾱt * xyz0 + √(1-ᾱt) * ε
        # ----------------------------------
        eps_xyz = torch.randn_like(xyz0)
        s_ab_xyz = sqrt_alpha_bar.view(B, 1, 1)
        s_om_xyz = sqrt_one_minus.view(B, 1, 1)
        xyz_t = s_ab_xyz * xyz0 + s_om_xyz * eps_xyz

        x_t = torch.cat([R_t_flat, xyz_t], dim=-1)        # (B, H, 12)
        return x_t, eps_xyz

    def p_losses(self, x_start, local_cond, t, global_cond):
        """
        x_start : (B, H, 12) — [R0_flat(9) | xyz0(3)]
                  Rotation stored as full 3×3 matrix for IGSO3 diffusion.
                  6D conversion happens at model boundary only.
        """
        B, H, _ = x_start.shape
        device = x_start.device

        # --------------------------------------------------
        # 1. Ground truth split (from 12D x_start)
        # --------------------------------------------------
        R_gt = x_start[..., :9].reshape(B, H, 3, 3)   # (B, H, 3, 3)
        xyz_gt = x_start[..., 9:]                         # (B, H, 3)

        # --------------------------------------------------
        # 2. Forward diffusion
        # --------------------------------------------------
        x_t, eps_xyz = self.q_sample(x_start, t)          # (B, H, 12)
        x_t = apply_conditioning(x_t, local_cond, self.action_dim)

        # --------------------------------------------------
        # 3. Convert noisy 12D → 6D model input
        #    Extract R_t, take first two columns → 6D
        # --------------------------------------------------
        R_t = x_t[..., :9].reshape(B, H, 3, 3)      # (B, H, 3, 3)
        xyz_t = x_t[..., 9:]                            # (B, H, 3)
        rot6d_t = R_t[..., :2].reshape(B, H, 6)          # (B, H, 6)
        x_t_6d = torch.cat([rot6d_t, xyz_t], dim=-1)    # (B, H, 9)

        # --------------------------------------------------
        # 4. Model predicts clean 6D rot + xyz
        #    NOW returns (model_out, rel_weights) tuple
        # --------------------------------------------------
        obj_points = global_cond
        model_out = self.model(
            x_t_6d, obj_points, t, None
        )                                                  # (B, H, 9), (B, N)

        rot6d_pred = model_out[..., :6]                    # (B, H, 6)
        xyz_pred = model_out[..., 6:]                    # (B, H, 3)

        # --------------------------------------------------
        # 5. 6D → SO(3) via Gram-Schmidt
        # --------------------------------------------------
        R_pred = compute_rotation_matrix_from_ortho6d(
            rot6d_pred.reshape(B * H, 6)
        ).reshape(B, H, 3, 3)                              # (B, H, 3, 3)

        # --------------------------------------------------
        # 6. Geodesic rotation loss
        #    θ = arccos( (tr(R_predᵀ · R_gt) − 1) / 2 )
        #    clamp before arccos: gradient undefined at ±1
        # --------------------------------------------------
        R_err = torch.bmm(
            R_pred.reshape(B * H, 3, 3).transpose(1, 2),
            R_gt.reshape(B * H, 3, 3)
        )                                                  # (B*H, 3, 3)

        trace = R_err[:, 0, 0] + R_err[:, 1, 1] + R_err[:, 2, 2]
        cos_theta = ((trace - 1.0) / 2.0).clamp(
            -1.0 + 1e-6, 1.0 - 1e-6
        )
        theta = torch.acos(cos_theta)                  # (B*H,)
        rot_loss = theta.mean()

        # --------------------------------------------------
        # 7. Translation MSE loss
        # --------------------------------------------------
        trans_loss = F.mse_loss(xyz_pred, xyz_gt)

        # --------------------------------------------------
        # 10. Total loss
        #     rot and trans are your existing terms
        #     rel_loss is small weight: just guides attention
        #     not the main learning signal
        # --------------------------------------------------
        loss = rot_loss + trans_loss

        return loss, {
            "rot_loss_rad": rot_loss,
            "rot_loss_deg": rot_loss * (180.0 / torch.pi),
            "trans_loss":   trans_loss,
        }, torch.tensor(0.0, device=device)

    def loss(self, x, local_cond, global_cond):
        batch_size = len(x)
        t = torch.randint(0, self.n_timesteps, (batch_size,),
                          device=x.device).long()
        # print("x", x.shape)

        return self.p_losses(x, local_cond, t, global_cond)

    def forward(self, cond, global_cond, batch_size=None, **kwargs):

        if batch_size is None:
            raise ValueError("batch_size must be provided for sampling")

        return self.conditional_sample(
            cond=cond,
            global_cond=global_cond,
            batch_size=batch_size,
            **kwargs
        )
