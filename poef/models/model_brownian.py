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
    B = omega.shape[0]
    wx, wy, wz = omega[:, 0], omega[:, 1], omega[:, 2]
    O = torch.zeros(B, 3, 3, device=omega.device)
    O[:, 0, 1] = -wz
    O[:, 0, 2] = wy
    O[:, 1, 0] = wz
    O[:, 1, 2] = -wx
    O[:, 2, 0] = -wy
    O[:, 2, 1] = wx
    return O


def log_SO3(R, eps=1e-6):
    """
    Log map from SO(3) to so(3).

    Args:
        R: (..., 3, 3) rotation matrices
    Returns:
        omega: (..., 3) axis-angle vectors
    """

    # Compute trace
    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]

    # Clamp for numerical stability
    cos_theta = (trace - 1.0) / 2.0
    cos_theta = torch.clamp(cos_theta, -1.0 + eps, 1.0 - eps)

    theta = torch.acos(cos_theta)

    # For small angles, use first-order approximation
    small = theta < 1e-5

    # Compute skew-symmetric part
    skew = 0.5 * (R - R.transpose(-1, -2))

    # Extract vector part from skew matrix
    omega = torch.stack([
        skew[..., 2, 1],
        skew[..., 0, 2],
        skew[..., 1, 0]
    ], dim=-1)

    # Normal case
    sin_theta = torch.sin(theta)
    factor = theta / (sin_theta + eps)

    omega = factor.unsqueeze(-1) * omega

    # Small angle correction (use first-order)
    omega[small] = torch.stack([
        skew[..., 2, 1][small],
        skew[..., 0, 2][small],
        skew[..., 1, 0][small]
    ], dim=-1)

    return omega


# class GaussianDiffusion(nn.Module):
#     def __init__(self, model, horizon, observation_dim, action_dim, n_timesteps=1000,
#                  loss_type='l1', clip_denoised=False, predict_epsilon=True,
#                  action_weight=1.0, loss_discount=1.0, loss_weights=None,
#                  ):
#         super().__init__()
#         self.horizon = horizon
#         self.observation_dim = observation_dim
#         self.action_dim = action_dim
#         self.observation_dim = 2  # xy
#         self.action_dim = 10    # 3x3+z
#         self.transition_dim = self.observation_dim+self.action_dim
#         self.model = model

#         betas = cosine_beta_schedule(n_timesteps)
#         alphas = 1. - betas
#         alphas_cumprod = torch.cumprod(alphas, axis=0)
#         alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]])
#         self.device = 'cuda'
#         self.n_timesteps = int(n_timesteps)
#         self.clip_denoised = clip_denoised
#         self.predict_epsilon = predict_epsilon

#         # self.register_buffer('betas', betas)
#         # betas = cosine_beta_schedule(n_timesteps)

#         self.register_buffer('betas', betas)

#         # alphas = 1. - betas
#         # self.register_buffer('alphas', alphas)

#         # alphas_cumprod = torch.cumprod(alphas, axis=0)
#         # self.register_buffer('alphas_cumprod', alphas_cumprod)

#         # alphas_cumprod_prev = torch.cat(
#         #     [torch.ones(1, device=betas.device), alphas_cumprod[:-1]]
#         # )
#         # self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)
#         # self.register_buffer('alphas_cumprod', alphas_cumprod)
#         # self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)

#         # calculations for diffusion q(x_t | x_{t-1}) and others
#         self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
#         self.register_buffer('sqrt_one_minus_alphas_cumprod',
#                              torch.sqrt(1. - alphas_cumprod))
#         self.register_buffer('log_one_minus_alphas_cumprod',
#                              torch.log(1. - alphas_cumprod))
#         self.register_buffer('sqrt_recip_alphas_cumprod',
#                              torch.sqrt(1. / alphas_cumprod))
#         self.register_buffer('sqrt_recipm1_alphas_cumprod',
#                              torch.sqrt(1. / alphas_cumprod - 1))

#         # calculations for posterior q(x_{t-1} | x_t, x_0)
#         posterior_variance = betas * \
#             (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
#         self.register_buffer('posterior_variance', posterior_variance)

#         # log calculation clipped because the posterior variance
#         # is 0 at the beginning of the diffusion chain
#         self.register_buffer('posterior_log_variance_clipped',
#                              torch.log(torch.clamp(posterior_variance, min=1e-20)))
#         self.register_buffer('posterior_mean_coef1',
#                              betas * np.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod))
#         self.register_buffer('posterior_mean_coef2',
#                              (1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod))

#         # get loss coefficients and initialize objective
#         loss_weights = self.get_loss_weights(
#             action_weight, loss_discount, loss_weights)
#         self.loss_fn = Losses[loss_type](loss_weights, self.action_dim)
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
        self.observation_dim = 2        # xy
        self.action_dim = 10            # 3x3 + z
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

    # Some modification required in this for different dimension conditioning
    def get_loss_weights(self, action_weight, discount, weights_dict):
        '''
            sets loss coefficients for trajectory

            action_weight   : float
                coefficient on first action loss
            discount   : float
                multiplies t^th timestep of trajectory loss by discount**t
            weights_dict    : dict
                { i: c } multiplies dimension i of observation loss by c
        '''
        self.action_weight = action_weight

        dim_weights = torch.ones(self.transition_dim, dtype=torch.float32)

        # set loss coefficients for dimensions of observation
        if weights_dict is None:
            weights_dict = {}
        for ind, w in weights_dict.items():
            dim_weights[self.action_dim + ind] *= w

        # decay loss with trajectory timestep: discount**t
        discounts = discount ** torch.arange(self.horizon, dtype=torch.float)
        discounts = discounts / discounts.mean()
        loss_weights = torch.einsum('h,t->ht', discounts, dim_weights)

        # manually set a0 weight
        loss_weights[0, :self.action_dim] = action_weight
        # print("loss_weights", loss_weights.shape)
        return loss_weights

    # ------------------------------------------ sampling ------------------------------------------#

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

    def q_posterior(self, x_start, x_t, t):
        posterior_mean = (
            extract(self.posterior_mean_coef1, t, x_t.shape) * x_start +
            extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = extract(
            self.posterior_log_variance_clipped, t, x_t.shape)
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def p_mean_variance(self, x, glob_cond, t):
        #  this cond should be global conditioning
        # x_recon = self.predict_start_from_noise(
        #     x, t=t, noise=self.model(x, glob_cond, t))
        obj_points, latent = glob_cond

        x_recon = self.predict_start_from_noise(
            x, t=t, noise=self.model(x, obj_points, t, latent))

        if self.clip_denoised:
            x_recon.clamp_(-1., 1.)
        else:
            assert RuntimeError()

        model_mean, posterior_variance, posterior_log_variance = self.q_posterior(
            x_start=x_recon, x_t=x, t=t)
        return model_mean, posterior_variance, posterior_log_variance

    @torch.no_grad()
    # def p_sample(self, x, global_cond, t):
    #     b, *_, device = *x.shape, x.device
    #     model_mean, _, model_log_variance = self.p_mean_variance(
    #         x=x, glob_cond=global_cond, t=t)
    #     noise = torch.randn_like(x)
    #     # no noise when t == 0
    #     nonzero_mask = (1 - (t == 0).float()).reshape(b,
    #                                                   *((1,) * (len(x.shape) - 1)))
    #     return model_mean + nonzero_mask * (0.5 * model_log_variance).exp() * noise
    @torch.no_grad()
    # def p_sample(self, x, global_cond, t):
    #     B, H, _ = x.shape
    #     obj_points, latent = global_cond
    #     # ----------------------------------
    #     # 1) Model predicts 6D noise
    #     # ----------------------------------
    #     # shape: (B, H, 6)
    #     pred_noise = self.model(x, obj_points, t, latent)
    #     pred_xyz = pred_noise[..., :3]      # (B, H, 3)
    #     pred_omega = pred_noise[..., 3:]    # (B, H, 3)
    #     # ----------------------------------
    #     # 2) Split state
    #     # ----------------------------------
    #     R_t = x[..., :9].reshape(B, H, 3, 3)
    #     xyz_t = x[..., 9:]
    #     # ----------------------------------
    #     # 3) Reverse XYZ (proper DDPM form)
    #     # ----------------------------------
    #     beta_t = extract(self.betas, t, xyz_t.shape)
    #     alpha_t = 1.0 - beta_t
    #     sqrt_one_minus_ab = extract(
    #         self.sqrt_one_minus_alphas_cumprod, t, xyz_t.shape)
    #     # DDPM mean estimate
    #     xyz_mean = (1.0 / torch.sqrt(alpha_t)) * (
    #         xyz_t - (beta_t / sqrt_one_minus_ab) * pred_xyz
    #     )
    #     # stochasticity
    #     noise = torch.randn_like(xyz_t)
    #     nonzero_mask = (t != 0).float().reshape(B, 1, 1)
    #     xyz_prev = xyz_mean + nonzero_mask * torch.sqrt(beta_t) * noise
    #     # ----------------------------------
    #     # 4) Reverse Rotation (manifold)
    #     # ----------------------------------
    #     # sigma_t = extract(self.sqrt_one_minus_alphas_cumprod,
    #     #                   t, pred_omega.shape)
    #     # delta_omega = pred_omega     # (B, H, 3)
    #     coef = beta_t / sqrt_one_minus_ab
    #     delta_omega = coef * pred_omega
    #     delta_omega_flat = delta_omega.reshape(-1, 3)
    #     Omega = hat(delta_omega_flat)
    #     R_update = torch.matrix_exp(-Omega)
    #     R_update = R_update.reshape(B, H, 3, 3)
    #     R_prev = torch.matmul(R_t, R_update)
    #     # stochastic rotation noise (correct DDPM scaling)
    #     beta_t = extract(self.betas, t, delta_omega.shape)
    #     noise_rot = torch.sqrt(beta_t) * torch.randn_like(delta_omega)
    #     noise_rot_flat = noise_rot.reshape(-1, 3)
    #     Omega_noise = hat(noise_rot_flat)
    #     R_noise = torch.matrix_exp(Omega_noise).reshape(B, H, 3, 3)
    #     R_prev = R_prev @ R_noise
    #     # ----------------------------------
    #     # 5) Combine back
    #     # ----------------------------------
    #     x_prev = torch.cat([R_prev.reshape(B, H, 9), xyz_prev], dim=-1)
    #     return x_prev
    # def p_sample(self, x, global_cond, t):
    #     B, H, _ = x.shape
    #     obj_points, latent = global_cond
    #     # ----------------------------------
    #     # 1) Model predicts CLEAN sample (x0)
    #     # ----------------------------------
    #     x0_pred = self.model(x, obj_points, t, latent)
    #     pred_xyz = x0_pred[..., 3:]                     # (B,H,3)
    #     pred_R = x0_pred[..., :3]                       # (B,H,3)
    #     # ----------------------------------
    #     # 2) Split current state
    #     # ----------------------------------
    #     R_t = x[..., :3]
    #     xyz_t = x[..., 3:]
    #     # ----------------------------------
    #     # 3) Reverse XYZ (x0 formulation)
    #     # ----------------------------------
    #     alpha_t = extract(self.alphas, t, xyz_t.shape)
    #     alpha_bar_t = extract(self.alphas_cumprod, t, xyz_t.shape)
    #     alpha_bar_prev = extract(self.alphas_cumprod_prev, t, xyz_t.shape)
    #     beta_t = extract(self.betas, t, xyz_t.shape)
    #     coef1 = (
    #         torch.sqrt(alpha_bar_prev) * beta_t
    #         / (1.0 - alpha_bar_t)
    #     )
    #     coef2 = (
    #         torch.sqrt(alpha_t) * (1.0 - alpha_bar_prev)
    #         / (1.0 - alpha_bar_t)
    #     )
    #     xyz_mean = coef1 * pred_xyz + coef2 * xyz_t
    #     noise = torch.randn_like(xyz_t)
    #     nonzero_mask = (t != 0).float().reshape(B, 1, 1)
    #     xyz_prev = xyz_mean + nonzero_mask * torch.sqrt(beta_t) * noise
    #     # ----------------------------------
    #     # 4) Reverse Rotation (Lie algebra DDPM)
    #     # ----------------------------------
    #     # Convert current rotation to algebra
    #     # omega_t = log_SO3(R_t)  # (B,H,3)
    #     omega_t = R_t
    #     # Convert predicted clean rotation to algebra
    #     # omega0_pred = log_SO3(pred_R)
    #     omega0_pred = pred_R
    #     alpha_t = extract(self.alphas, t, omega_t.shape)
    #     alpha_bar_t = extract(self.alphas_cumprod, t, omega_t.shape)
    #     alpha_bar_prev = extract(self.alphas_cumprod_prev, t, omega_t.shape)
    #     beta_t = extract(self.betas, t, omega_t.shape)
    #     coef1 = (
    #         torch.sqrt(alpha_bar_prev) * beta_t
    #         / (1.0 - alpha_bar_t)
    #     )
    #     coef2 = (
    #         torch.sqrt(alpha_t) * (1.0 - alpha_bar_prev)
    #         / (1.0 - alpha_bar_t)
    #     )
    #     omega_mean = coef1 * omega0_pred + coef2 * omega_t
    #     noise = torch.randn_like(omega_t)
    #     nonzero_mask = (t != 0).float().reshape(B, 1, 1)
    #     omega_prev = omega_mean + nonzero_mask * torch.sqrt(beta_t) * noise
    #     # Map back to SO(3)
    #     # Omega = hat(omega_prev.reshape(-1, 3))
    #     # R_prev = torch.matrix_exp(Omega).reshape(B, H, 3, 3)
    #     R_prev = omega_prev
    #     # ----------------------------------
    #     # 5) Combine
    #     # ----------------------------------
    #     x_prev = torch.cat([R_prev, xyz_prev], dim=-1)
    #     return x_prev
    def p_sample(self, x, global_cond, t):

        B, H, _ = x.shape

        obj_points, latent = global_cond

        # ----------------------------------
        # 1) Predict clean x0
        # ----------------------------------
        x0_pred = self.model(x, obj_points, t, latent)

        pred_R_flat = x0_pred[..., :9]          # (B,H,9)
        pred_xyz = x0_pred[..., 9:]             # (B,H,3)

        R0 = pred_R_flat.view(B, H, 3, 3)

        # ----------------------------------
        # 2) Split current state
        # ----------------------------------
        R_t_flat = x[..., :9]
        xyz_t = x[..., 9:]

        R_t = R_t_flat.view(B, H, 3, 3)

        # ----------------------------------
        # 3) Reverse XYZ (standard DDPM x0 formulation)
        # ----------------------------------
        # alpha_t = extract(self.alphas, t, xyz_t.shape)
        alpha_t = 1. - extract(self.betas, t, xyz_t.shape)
        alpha_bar_t = extract(self.alphas_cumprod, t, xyz_t.shape)
        alpha_bar_prev = extract(self.alphas_cumprod_prev, t, xyz_t.shape)
        beta_t = extract(self.betas, t, xyz_t.shape)

        coef1 = (
            torch.sqrt(alpha_bar_prev) * beta_t
            / (1.0 - alpha_bar_t)
        )

        coef2 = (
            torch.sqrt(alpha_t) * (1.0 - alpha_bar_prev)
            / (1.0 - alpha_bar_t)
        )

        xyz_mean = coef1 * pred_xyz + coef2 * xyz_t

        noise_xyz = torch.randn_like(xyz_t)
        nonzero_mask = (t != 0).float().view(B, 1, 1)

        xyz_prev = xyz_mean + nonzero_mask * torch.sqrt(beta_t) * noise_xyz

        # ----------------------------------
        # 4) Reverse Rotation (SO(3) Brownian)
        # ----------------------------------

        # Relative rotation
        R_rel = torch.matmul(R0.transpose(-1, -2), R_t)

        # Log map
        omega_t = log_map_SO3(R_rel)   # (B,H,3)

        # alpha_t = extract(self.alphas, t, omega_t.shape)
        alpha_t = 1. - extract(self.betas, t, omega_t.shape)
        alpha_bar_t = extract(self.alphas_cumprod, t, omega_t.shape)
        alpha_bar_prev = extract(self.alphas_cumprod_prev, t, omega_t.shape)
        beta_t = extract(self.betas, t, omega_t.shape)

        coef2 = (
            torch.sqrt(alpha_t) * (1.0 - alpha_bar_prev)
            / (1.0 - alpha_bar_t)
        )

        omega_mean = coef2 * omega_t

        noise_rot = torch.randn_like(omega_t)
        omega_prev = omega_mean + nonzero_mask * torch.sqrt(beta_t) * noise_rot

        # Map back
        Omega = hat(omega_prev.reshape(-1, 3))
        delta_R = torch.matrix_exp(Omega).view(B, H, 3, 3)

        R_prev = torch.matmul(R0, delta_R)

        # ----------------------------------
        # 5) SAFE Orthogonality Projection
        # ----------------------------------
        R_prev_reshaped = R_prev.reshape(-1, 3, 3)

        U, S, Vt = torch.linalg.svd(R_prev_reshaped)

        # Compute projected rotation
        R_proj = torch.matmul(U, Vt)

        # Fix determinant WITHOUT inplace ops
        det = torch.det(R_proj)

        # Create sign correction
        sign = torch.ones_like(det)
        sign = torch.where(det < 0, -torch.ones_like(sign), sign)

        # Build diagonal correction matrices
        diag = torch.diag_embed(
            torch.stack([
                torch.ones_like(sign),
                torch.ones_like(sign),
                sign
            ], dim=-1)
        )

        R_proj = torch.matmul(U, torch.matmul(diag, Vt))

        R_prev_flat = R_proj.view(B, H, 9)

        # ----------------------------------
        # 6) Combine
        # ----------------------------------
        x_prev = torch.cat([R_prev_flat, xyz_prev], dim=-1)
        return x_prev

    @torch.no_grad()
    # def p_sample_loop(self, shape, cond, global_cond, verbose=True, return_diffusion=False):
    #     device = self.betas.device
    #     # global_cond = global_cond.to(device)
    #     batch_size = shape[0]
    #     obj_points = global_cond.to(device)
    #     if obj_points.shape[0] == 1 and shape[0] > 1:
    #         obj_points = obj_points.expand(shape[0], -1, -1)
    #     latent = torch.randn(batch_size, self.model.latent_dim, device=device)
    #     latent = None
    #     global_cond = (obj_points, latent)
    #     x = torch.randn(shape, device=device)
    #     x = apply_conditioning(x, cond, self.action_dim)
    #     if return_diffusion:
    #         diffusion = [x]
    #     progress = utils.Progress(
    #         self.n_timesteps) if verbose else utils.Silent()
    #     for i in reversed(range(0, self.n_timesteps)):
    #         timesteps = torch.full(
    #             (batch_size,), i, device=device, dtype=torch.long)
    #         x = self.p_sample(x, global_cond, timesteps)
    #         x = apply_conditioning(x, cond, self.action_dim)
    #         progress.update({'t': i})
    #         if return_diffusion:
    #             diffusion.append(x)
    #     progress.close()
    #     if return_diffusion:
    #         return x, torch.stack(diffusion, dim=1)
    #     else:
    #         return x
    def p_sample_loop(self, shape, cond, global_cond, verbose=True, return_diffusion=False):

        device = self.betas.device
        batch_size = shape[0]
        B, H, D = shape

        # ----------------------------------
        # Prepare global conditioning
        # ----------------------------------
        obj_points = global_cond.to(device)

        if obj_points.shape[0] == 1 and batch_size > 1:
            obj_points = obj_points.expand(batch_size, -1, -1)

        latent = None
        global_cond = (obj_points, latent)

        # ----------------------------------
        # INITIALIZE FROM BROWNIAN PRIOR
        # ----------------------------------

        # --- Rotation: sample Gaussian in Lie algebra and exp-map
        eps = torch.randn(B, H, 3, device=device)
        Omega = hat(eps.reshape(-1, 3))                 # (B*H,3,3)
        R_init = torch.matrix_exp(Omega).view(B, H, 3, 3)
        R_init_flat = R_init.view(B, H, 9)

        # --- Translation: Euclidean Gaussian
        xyz_init = torch.randn(B, H, 3, device=device)

        # --- Combine
        x = torch.cat([R_init_flat, xyz_init], dim=-1)

        # Apply conditioning
        x = apply_conditioning(x, cond, self.action_dim)

        if return_diffusion:
            diffusion = [x]

        progress = utils.Progress(
            self.n_timesteps) if verbose else utils.Silent()

        # ----------------------------------
        # Reverse diffusion loop
        # ----------------------------------
        for i in reversed(range(0, self.n_timesteps)):

            timesteps = torch.full(
                (batch_size,),
                i,
                device=device,
                dtype=torch.long
            )

            x = self.p_sample(x, global_cond, timesteps)
            x = apply_conditioning(x, cond, self.action_dim)

            progress.update({'t': i})

            if return_diffusion:
                diffusion.append(x)

        progress.close()

        if return_diffusion:
            return x, torch.stack(diffusion, dim=1)
        else:
            return x

    def refine_pose_fast(
        self,
        q,
        robot,
        obj_pc,
        link_names,
        target_xy,
        step_size=0.005,
        w_collision=15.0,
        w_goal=3.0,
        margin=0.003,
        max_update_norm=0.05
    ):

        tree = cKDTree(obj_pc)

        dq = np.zeros_like(q)

        # ------------------------------------------------------------
        # 1️⃣ Get EE Jacobian once
        # ------------------------------------------------------------
        # Assumes jacobian_fn returns 6 x DoF
        J_full = robot.jacobian_fn(q).toarray()
        J_pos = J_full[:3, :]  # translational part only

        # ------------------------------------------------------------
        # 2️⃣ Collect ALL surface points from all links
        # ------------------------------------------------------------
        pts_all = []

        for name in link_names:
            pts = robot.compute_fk_link_surface_points(q, name)
            if pts.shape[0] > 0:
                pts_all.append(pts)

        if len(pts_all) == 0:
            return q

        pts_all = np.vstack(pts_all)

        # ------------------------------------------------------------
        # 3️⃣ Collision gradient (multi-point)
        # ------------------------------------------------------------
        dists, idx = tree.query(pts_all)

        dq_collision = np.zeros_like(q)

        for i in range(len(dists)):

            penetration = margin - dists[i]

            if penetration > 0:

                direction = pts_all[i] - obj_pc[idx[i]]
                norm = np.linalg.norm(direction)

                if norm > 1e-6:
                    direction /= norm
                else:
                    continue

                dq_collision += J_pos.T @ (direction * penetration)

        dq += w_collision * dq_collision

        # ------------------------------------------------------------
        # 4️⃣ Goal term (XY only)
        # ------------------------------------------------------------
        T_ee = robot.get_panda_grasp_pose(q)
        p_curr = T_ee[:3, 3]

        goal_error = p_curr[:2] - target_xy

        dq_goal = J_pos[:2, :].T @ (-goal_error)

        dq += w_goal * dq_goal

        # ------------------------------------------------------------
        # 5️⃣ Gradient clipping (VERY IMPORTANT)
        # ------------------------------------------------------------
        dq_norm = np.linalg.norm(dq)

        if dq_norm > max_update_norm:
            dq = dq / dq_norm * max_update_norm

        # ------------------------------------------------------------
        # 6️⃣ Apply update
        # ------------------------------------------------------------
        q_new = q + step_size * dq

        return q_new

    # def p_sample_loop(self, shape, cond, global_cond, verbose=True, return_diffusion=False):

    #     device = self.betas.device

    #     # ---- Separate properly ----
    #     target_pc_tensor = global_cond[0]              # keep as tensor
    #     target_pc_tensor = global_cond[0].to(self.device)
    #     target_pc_numpy = target_pc_tensor.cpu().numpy()
    #     robot = global_cond[1]

    #     collision_link_names = [
    #         "panda_hand",
    #         "panda_leftfinger",
    #         "panda_rightfinger"
    #     ]

    #     batch_size = shape[0]
    #     horizon = shape[1]

    #     x = torch.randn(shape, device=device)
    #     x = apply_conditioning(x, cond, self.action_dim)

    #     if return_diffusion:
    #         diffusion = [x]

    #     progress = utils.Progress(
    #         self.n_timesteps) if verbose else utils.Silent()

    #     for i in reversed(range(0, self.n_timesteps)):

    #         timesteps = torch.full(
    #             (batch_size,), i, device=device, dtype=torch.long)

    #         # ---- Diffusion step (tensor only) ----
    #         x = self.p_sample(x, target_pc_tensor, timesteps)
    #         x = apply_conditioning(x, cond, self.action_dim)

    #         # ---- Refinement only near end ----
    #         if i < 7:

    #             for b in range(batch_size):

    #                 q = x[b, -1, :-2].detach().cpu().numpy()
    #                 midpoint_xy = x[b, -1, -2:].detach().cpu().numpy()

    #                 q_refined = self.refine_pose_numpy(
    #                     q,
    #                     robot,
    #                     target_pc_numpy[0].T,  # convert to (N,3)
    #                     collision_link_names,
    #                     midpoint_xy
    #                 )

    #                 x[b, -1, :-2] = torch.tensor(q_refined, device=device)

    #                 T_ee = robot.get_panda_grasp_pose(q_refined)
    #                 xy_new = T_ee[:2, 3]
    #                 x[b, -1, -2:] = torch.tensor(xy_new, device=device)

    #         progress.update({'t': i})

    #         if return_diffusion:
    #             diffusion.append(x)

    #     progress.close()

    #     if return_diffusion:
    #         return x, torch.stack(diffusion, dim=1)
    #     else:
    #         return x

    @torch.no_grad()
    # def p_sample_loop(self, shape, cond, global_cond,
    #                   verbose=True, return_diffusion=False):
    #     device = self.betas.device
    #     # ---- global_cond structure ----
    #     # global_cond[0] = object point cloud tensor [1, 3, N]
    #     # global_cond[1] = robot model
    #     target_pc_tensor = global_cond[0].to(device)
    #     robot = global_cond[1]
    #     target_pc_numpy = target_pc_tensor.cpu().numpy()
    #     obj_pc = target_pc_numpy[0].T   # (N, 3)
    #     collision_link_names = [
    #         "panda_hand",
    #         "panda_leftfinger",
    #         "panda_rightfinger"
    #     ]
    #     batch_size = shape[0]
    #     horizon = shape[1]
    #     # ---- initial noise ----
    #     x = torch.randn(shape, device=device)
    #     if return_diffusion:
    #         diffusion = [x]
    #     progress = utils.Progress(
    #         self.n_timesteps) if verbose else utils.Silent()
    #     for i in reversed(range(0, self.n_timesteps)):
    #         timesteps = torch.full(
    #             (batch_size,), i, device=device, dtype=torch.long
    #         )
    #         # ---- Diffusion step ----
    #         x = self.p_sample(x, target_pc_tensor, timesteps)
    #         x = apply_conditioning(x, cond, self.action_dim)
    #         # ---- Refine ONLY at final denoising step ----
    #         if i <= 15:
    #             k_last = 5  # number of last timesteps to refine
    #             for b in range(batch_size):
    #                 # midpoint target from final state
    #                 target_xy = x[b, -1, -2:].detach().cpu().numpy()
    #                 for t in range(horizon - k_last, horizon):
    #                     q = x[b, t, :-2].detach().cpu().numpy()
    #                     # ---- Fast single-step refinement ----
    #                     q_refined = self.refine_pose_fast(
    #                         q,
    #                         robot,
    #                         obj_pc,
    #                         collision_link_names,
    #                         target_xy
    #                     )
    #                     # write back joints
    #                     x[b, t, :-2] = torch.tensor(
    #                         q_refined, device=device, dtype=x.dtype
    #                     )
    #                     # recompute XY from FK
    #                     T_ee = robot.get_panda_grasp_pose(q_refined)
    #                     xy_new = T_ee[:2, 3]
    #                     x[b, t, -2:] = torch.tensor(
    #                         xy_new, device=device, dtype=x.dtype
    #                     )
    #         x = apply_conditioning(x, cond, self.action_dim)
    #         progress.update({'t': i})
    #         if return_diffusion:
    #             diffusion.append(x)
    #     progress.close()
    #     if return_diffusion:
    #         return x, torch.stack(diffusion, dim=1)
    #     else:
    #         return x
    @torch.no_grad()
    # def conditional_sample(self, cond, global_cond, *args, horizon=None, **kwargs):
    #     '''
    #         conditions : [ (time, state), ... ]
    #     '''
    #     device = self.betas.device
    #     # batch_size = len(cond[0])
    #     horizon = horizon or self.horizon
    #     shape = (batch_size, horizon, self.transition_dim)
    #     return self.p_sample_loop(shape, cond, global_cond, *args, **kwargs)
    def conditional_sample(self, cond, global_cond, batch_size, horizon=None, **kwargs):

        device = self.betas.device
        horizon = horizon or self.horizon
        shape = (batch_size, horizon, self.transition_dim)

        return self.p_sample_loop(shape, cond, global_cond, **kwargs)
    # ------------------------------------------ training ------------------------------------------#

    # def q_sample(self, x_start, t, noise=None):
    #     if noise is None:
    #         noise = torch.randn_like(x_start)
    #     # R0 = x_start[..., :9].view(-1, 3, 3)
    #     # SO3_x_start = [x_start[:3], x_start[3:6], x_start[6:9]]
    #     #  noise is in so3 form
    #     # netrot = SO3_x_start@noise

    #     sample = (
    #         extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
    #         extract(self.sqrt_one_minus_alphas_cumprod,
    #                 t, x_start.shape) * noise
    #     )

    #     return sample

    # def q_sample(self, x_start, t, noise=None):
    #     xyz_noise = noise[0]
    #     omega = noise[1]

    #     R_start = x_start[..., :9].view(-1, 3, 3)

    #     sigma_t = extract(
    #         self.sqrt_one_minus_alphas_cumprod,
    #         t,
    #         omega.shape
    #     )
    #     omega = sigma_t * omega
    #     Omega = hat(omega)

    #     R_noise = torch.matrix_exp(Omega)
    #     R_t = R_start @ R_noise
    #     xyz_t = (
    #         extract(self.sqrt_alphas_cumprod, t, xyz_noise.shape) * x_start[..., 9:] +
    #         extract(self.sqrt_one_minus_alphas_cumprod,
    #                 t, xyz_noise.shape) * xyz_noise
    #     )

    #     return torch.cat([R_t.reshape(x_start.shape[0], 9), xyz_t], dim=-1)
    # def q_sample(self, x_start, t, noise=None):

    #     B, H, _ = x_start.shape
    #     xyz_noise, omega = noise   # both must be (B, H, 3)

    #     # ----------------------------------
    #     # 1) Split state
    #     # ----------------------------------
    #     R_start = x_start[..., :3]
    #     xyz_start = x_start[..., 3:]
    #     # omega0 = log_map_SO3(R_start)
    #     omega0 = R_start
    #     # ----------------------------------
    #     # 2) Forward xyz (Euclidean DDPM)
    #     # ----------------------------------
    #     sqrt_ab = extract(self.sqrt_alphas_cumprod, t, xyz_start.shape)
    #     sqrt_one_minus_ab = extract(
    #         self.sqrt_one_minus_alphas_cumprod, t, xyz_start.shape)

    #     xyz_t = sqrt_ab * xyz_start + sqrt_one_minus_ab * xyz_noise
    #     omega_t = sqrt_ab * omega0 + sqrt_one_minus_ab * omega
    #     # ----------------------------------
    #     # 3) Forward rotation (manifold)
    #     # ----------------------------------
    #     # sigma_t = extract(self.sqrt_one_minus_alphas_cumprod,
    #     #                   t, omega.shape)

    #     # omega_scaled = sigma_t * omega   # (B, H, 3)

    #     # omega_flat = omega_t.reshape(-1, 3)
    #     # Omega = hat(omega_flat)

    #     # R_t = torch.matrix_exp(Omega).reshape(B, H, 3, 3)
    #     R_t = omega_t

    #     # R_t = torch.matmul(R_start, R_noise)

    #     # ----------------------------------
    #     # 4) Combine back (KEEP H!)
    #     # ----------------------------------
    #     x_t = torch.cat([R_t, xyz_t], dim=-1)

    #     return x_t
    def q_sample(self, x_start, t, noise=None):

        B, H, _ = x_start.shape
        rotation_noise, xyz_noise = noise   # (B,H,3)

        # ----------------------------------
        # 1) Split state
        # ----------------------------------
        R_start_flat = x_start[..., :9]              # (B,H,9)
        xyz_start = x_start[..., 9:]                 # (B,H,3)

        R_start = R_start_flat.view(B, H, 3, 3)      # (B,H,3,3)

        # ----------------------------------
        # 2) Forward xyz (Euclidean DDPM)
        # ----------------------------------
        sqrt_ab = extract(self.sqrt_alphas_cumprod, t, xyz_start.shape)
        sqrt_one_minus_ab = extract(
            self.sqrt_one_minus_alphas_cumprod, t, xyz_start.shape)

        xyz_t = sqrt_ab * xyz_start + sqrt_one_minus_ab * xyz_noise

        # ----------------------------------
        # 3) Forward rotation (SO(3) Brownian)
        # ----------------------------------
        sigma_t = extract(
            self.sqrt_one_minus_alphas_cumprod,
            t,
            rotation_noise.shape
        )  # (B,H,1)
        
        omega = sigma_t * rotation_noise             # (B,H,3)

        omega_flat = omega.reshape(-1, 3)
        Omega = hat(omega_flat)                      # (B*H,3,3)

        delta_R = torch.matrix_exp(Omega)            # (B*H,3,3)
        delta_R = delta_R.view(B, H, 3, 3)

        R_t = torch.matmul(R_start, delta_R)         # (B,H,3,3)

        R_t_flat = R_t.view(B, H, 9)

        # ----------------------------------
        # 4) Combine
        # ----------------------------------
        x_t = torch.cat([R_t_flat, xyz_t], dim=-1)

        return x_t
    '''The below is for eucliean diffusion'''
    # def p_losses(self, x_start, local_cond, t, global_cond):

    #     # print("x_start", x_start.shape)
    #     noise = torch.randn_like(x_start)
    #     x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
    #     x_noisy = apply_conditioning(x_noisy, local_cond, self.action_dim)
    #     obj_points = global_cond
    #     batch_size = x_noisy.shape[0]

    #     latent = torch.randn(
    #         batch_size, self.model.latent_dim, device=x_noisy.device)
    #     latent = None
    #     x_recon = self.model(x_noisy, obj_points, t, latent)
    #     x_recon_raw = x_recon.clone()
    #     mid = obj_points.mean(dim=2)
    #     grasp_t = x_recon_raw.shape[1] - 2
    #     pred_xy = x_recon_raw[:, grasp_t,
    #                           self.action_dim:self.action_dim+self.observation_dim]
    #     diagnostic_loss = torch.norm(mid[:, :2]-pred_xy, dim=1).mean()

    #     # x_recon = self.model(x_noisy, global_cond, t)

    #     x_recon = apply_conditioning(x_recon, local_cond, self.action_dim)
    #     assert noise.shape == x_recon.shape

    #     if self.predict_epsilon:
    #         loss, info = self.loss_fn(x_recon, noise)
    #     else:
    #         loss, info = self.loss_fn(x_recon, x_start)

    #     return loss, info, diagnostic_loss.detach()
    '''The below is for SO(3) diffusion'''

    def p_losses(self, x_start, local_cond, t, global_cond):

        B, H, _ = x_start.shape

        # ----------------------------------
        # 1) Sample noise
        # ----------------------------------
        xyz_noise = torch.randn(B, H, 3, device=x_start.device)
        rotation_noise = torch.randn(B, H, 3, device=x_start.device)

        noise = [rotation_noise, xyz_noise]

        # ----------------------------------
        # 2) Forward diffusion
        # ----------------------------------
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        x_noisy = apply_conditioning(x_noisy, local_cond, self.action_dim)

        obj_points = global_cond
        latent = None

        # ----------------------------------
        # 3) Model predicts clean x0
        # ----------------------------------
        x_recon = self.model(x_noisy, obj_points, t, latent)

        # ----------------------------------
        # 4) SAFE SO(3) projection
        # ----------------------------------
        pred_R_flat = x_recon[..., :9]        # (B,H,9)
        pred_xyz = x_recon[..., 9:]           # (B,H,3)

        pred_R = pred_R_flat.reshape(-1, 3, 3)

        U, S, Vt = torch.linalg.svd(pred_R)

        R_proj = torch.matmul(U, Vt)

        # Fix determinant safely
        det = torch.det(R_proj)

        sign = torch.ones_like(det)
        sign = torch.where(det < 0, -torch.ones_like(sign), sign)

        diag = torch.diag_embed(
            torch.stack([
                torch.ones_like(sign),
                torch.ones_like(sign),
                sign
            ], dim=-1)
        )

        R_proj = torch.matmul(U, torch.matmul(diag, Vt))

        R_proj_flat = R_proj.reshape(B, H, 9)

        x_recon = torch.cat([R_proj_flat, pred_xyz], dim=-1)

        # ----------------------------------
        # 5) Diagnostic loss
        # ----------------------------------
        x_recon_raw = x_recon.clone()

        mid = obj_points.mean(dim=2)
        grasp_t = x_recon_raw.shape[1] - 2
        pred_xy = x_recon_raw[:, grasp_t, -self.observation_dim:]

        diagnostic_loss = torch.norm(mid[:, :2] - pred_xy, dim=1).mean()

        # ----------------------------------
        # 6) Apply conditioning
        # ----------------------------------
        x_recon = apply_conditioning(x_recon, local_cond, self.action_dim)

        # ----------------------------------
        # 7) Loss
        # ----------------------------------
        loss, info = self.loss_fn(x_recon, x_start)

        return loss, info, diagnostic_loss.detach()

    def loss(self, x, local_cond, global_cond):
        batch_size = len(x)
        t = torch.randint(0, self.n_timesteps, (batch_size,),
                          device=x.device).long()
        # print("x", x.shape)

        return self.p_losses(x, local_cond, t, global_cond)

    # def forward(self, cond, global_cond, *args, **kwargs):

    #     # global_cond = global_cond.unsqueeze(0)
    #     return self.conditional_sample(cond=cond, global_cond=global_cond, *args, **kwargs)
    # def forward(self, cond, global_cond, *args, batch_size=None, **kwargs):

    #     if batch_size is None:
    #         raise ValueError("batch_size must be provided for sampling")

    #     return self.conditional_sample(
    #         cond=cond,
    #         global_cond=global_cond,
    #         batch_size=batch_size,
    #         *args,
    #         **kwargs
    #     )
    def forward(self, cond, global_cond, batch_size=None, **kwargs):

        if batch_size is None:
            raise ValueError("batch_size must be provided for sampling")

        return self.conditional_sample(
            cond=cond,
            global_cond=global_cond,
            batch_size=batch_size,
            **kwargs
        )
