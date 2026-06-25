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

        omega_0 = log_map_SO3(R0)
        # ----------------------------------
        # 2) Split current state
        # ----------------------------------
        R_t_flat = x[..., :9]
        xyz_t = x[..., 9:]

        R_t = R_t_flat.view(B, H, 3, 3)

        omega_t = log_map_SO3(R_t)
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
        omega_mean = coef1 * omega_0 + coef2 * omega_t
        noise_xyz = torch.randn_like(xyz_t)
        noise_omega = torch.randn_like(omega_t)
        nonzero_mask = (t != 0).float().view(B, 1, 1)
        posterior_var = beta_t * (1 - alpha_bar_prev) / (1 - alpha_bar_t)
        xyz_prev = xyz_mean + nonzero_mask * \
            torch.sqrt(posterior_var) * noise_xyz
        omega_prev = omega_mean + nonzero_mask * \
            torch.sqrt(posterior_var) * noise_omega
        # Map back
        Omega = hat(omega_prev.reshape(-1, 3))
        R_final = torch.matrix_exp(Omega).view(B, H, 3, 3)

        R_final = R_final.reshape(B, H, 9)

        x_prev = torch.cat([R_final, xyz_prev], dim=-1)
        return x_prev

    @torch.no_grad()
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

    @torch.no_grad()
    def conditional_sample(self, cond, global_cond, batch_size, horizon=None, **kwargs):

        device = self.betas.device
        horizon = horizon or self.horizon
        shape = (batch_size, horizon, self.transition_dim)

        return self.p_sample_loop(shape, cond, global_cond, **kwargs)

    def q_sample(self, x_start, t, noise=None):

        B, H, _ = x_start.shape
        omega, xyz_noise = noise   # both must be (B, H, 3)

        R_start = x_start[..., :9].reshape(B, H, 3, 3)
        r_start = log_SO3(R_start)
        xyz_start = x_start[..., -3:]
        omega0 = r_start

        sqrt_ab = extract(self.sqrt_alphas_cumprod, t, xyz_start.shape)
        sqrt_one_minus_ab = extract(
            self.sqrt_one_minus_alphas_cumprod, t, xyz_start.shape)

        xyz_t = sqrt_ab * xyz_start + sqrt_one_minus_ab * xyz_noise
        omega_t = sqrt_ab * omega0 + sqrt_one_minus_ab * omega

        omega_flat = omega_t.reshape(-1, 3)
        Omega_flat = hat(omega_flat)
        R_t = torch.matrix_exp(Omega_flat).view(B, H, 3, 3)
        R_t = R_t.reshape(B, H, 9)

        x_t = torch.cat([R_t, xyz_t], dim=-1)

        return x_t

    '''The below is for SO(3) diffusion'''

    def p_losses(self, x_start, local_cond, t, global_cond):

        B, H, _ = x_start.shape

        # ----------------------------------
        # 1) Sample noise
        # ----------------------------------
        xyz_noise = torch.randn(B, H, 3, device=x_start.device)
        rotation_noise = torch.randn(B, H, 3, device=x_start.device)

        noise = [rotation_noise, xyz_noise]

        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        x_noisy = apply_conditioning(x_noisy, local_cond, self.action_dim)

        obj_points = global_cond
        latent = None

        x_recon = self.model(x_noisy, obj_points, t, latent)

        x_recon_raw = x_recon.clone()

        mid = obj_points.mean(dim=2)
        grasp_t = x_recon_raw.shape[1] - 1
        pred_xy = x_recon_raw[:, grasp_t, -self.observation_dim:]

        diagnostic_loss = torch.norm(mid[:, :2] - pred_xy, dim=1).mean()

        x_recon = apply_conditioning(x_recon, local_cond, self.action_dim)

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
