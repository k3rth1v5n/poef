# import torch
# import numpy as np
# import matplotlib.pyplot as plt
# from matplotlib.widgets import Slider
# from mpl_toolkits.mplot3d import Axes3D

# # ---------- Lie algebra helpers ----------


# def hat(omega):
#     wx, wy, wz = omega
#     return torch.tensor([
#         [0, -wz, wy],
#         [wz, 0, -wx],
#         [-wy, wx, 0]
#     ], dtype=torch.float32)


# def log_map_SO3(R):
#     """
#     R: (..., 3, 3)
#     Returns:
#         t: (..., 3)  # axis-angle vector
#     """
#     eps = 1e-7

#     trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
#     cos_theta = (trace - 1) / 2
#     cos_theta = torch.clamp(cos_theta, -1 + eps, 1 - eps)

#     theta = torch.acos(cos_theta)

#     skew_part = torch.stack([
#         R[..., 2, 1] - R[..., 1, 2],
#         R[..., 0, 2] - R[..., 2, 0],
#         R[..., 1, 0] - R[..., 0, 1]
#     ], dim=-1)

#     sin_theta = torch.sin(theta)

#     factor = 1 / (2 * sin_theta + eps)
#     w = factor.unsqueeze(-1) * skew_part

#     t = theta.unsqueeze(-1) * w

#     # small angle approximation
#     small = theta < 1e-5
#     if small.any():
#         t[small] = 0.5 * skew_part[small]

#     return t


# def exp_so3(omega):
#     theta = torch.norm(omega)
#     if theta < 1e-6:
#         return torch.eye(3)
#     Omega = hat(omega / theta)
#     return (
#         torch.eye(3)
#         + torch.sin(theta) * Omega
#         + (1 - torch.cos(theta)) * (Omega @ Omega)
#     )

# # ---------- Diffusion simulation ----------


# def sample_rotation_ddpm(R0, t, sqrt_ab, sqrt_one_minus_ab):
#     omega0 = log_map_SO3(R0)

#     eps = torch.randn(3)

#     omega_t = sqrt_ab[t] * omega0 + sqrt_one_minus_ab[t] * eps

#     return exp_so3(omega_t)

# # ---------- Settings ----------


# MAX_STEPS = 256
# BASE_SIGMA = 0.4  # change this to test strength

# # Linear noise schedule
# # sigma_schedule = torch.linspace(0.0, BASE_SIGMA, MAX_STEPS)
# betas = torch.linspace(1e-4, 0.02, MAX_STEPS)
# alphas = 1 - betas
# alphas_cumprod = torch.cumprod(alphas, dim=0)

# sqrt_ab = torch.sqrt(alphas_cumprod)
# sqrt_one_minus_ab = torch.sqrt(1 - alphas_cumprod)
# # ---------- Visualization ----------

# fig = plt.figure(figsize=(6, 6))
# ax = fig.add_subplot(111, projection='3d')
# plt.subplots_adjust(bottom=0.25)


# def update(val):
#     steps = int(slider.val)
#     ax.clear()

#     # draw sphere
#     u = np.linspace(0, 2*np.pi, 50)
#     v = np.linspace(0, np.pi, 25)
#     x = np.outer(np.cos(u), np.sin(v))
#     y = np.outer(np.sin(u), np.sin(v))
#     z = np.outer(np.ones_like(u), np.cos(v))
#     ax.plot_wireframe(x, y, z, color='lightgray', alpha=0.2)

#     R0 = torch.eye(3)

#     for _ in range(200):
#         R = sample_rotation_ddpm(R0, steps-1, sqrt_ab, sqrt_one_minus_ab)
#         vec = R @ torch.tensor([0., 0., 1.])
#     # ax.scatter(vec[0], vec[1], vec[2], color='blue', s=10)
#         ax.scatter(vec[0], vec[1], vec[2], color='blue', s=10)

#     ax.set_xlim([-1, 1])
#     ax.set_ylim([-1, 1])
#     ax.set_zlim([-1, 1])
#     ax.set_title(f"Steps = {steps}")


# slider_ax = plt.axes([0.2, 0.1, 0.6, 0.03])
# slider = Slider(slider_ax, 'Steps', 1, MAX_STEPS, valinit=1, valstep=1)
# slider.on_changed(update)

# update(1)
# plt.show()
import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def sample_uniform_sphere(n):
    v = torch.randn(n, 3)
    v = v / torch.norm(v, dim=1, keepdim=True)
    return v


def sample_tangent_gaussian(n, sigma):
    # tangent plane at north pole
    xy = sigma * torch.randn(n, 2)
    z = torch.ones(n, 1)
    v = torch.cat([xy, z], dim=1)
    v = v / torch.norm(v, dim=1, keepdim=True)
    return v


def sample_vmf(n, kappa, mu):
    # approximate vMF using rejection-free method for visualization
    dim = 3
    w = torch.randn(n, dim)
    w = w / torch.norm(w, dim=1, keepdim=True)

    weights = torch.exp(kappa * (w @ mu))
    weights = weights / weights.max()

    mask = torch.rand(n) < weights
    return w[mask]


# ---------- Plotting ----------

fig = plt.figure(figsize=(15, 5))

# Uniform
ax1 = fig.add_subplot(131, projection='3d')
u = sample_uniform_sphere(2000)
ax1.scatter(u[:,0], u[:,1], u[:,2], s=5)
ax1.set_title("Uniform on Sphere")

# Tangent Gaussian
ax2 = fig.add_subplot(132, projection='3d')
tg = sample_tangent_gaussian(2000, sigma=0.3)
ax2.scatter(tg[:,0], tg[:,1], tg[:,2], s=5)
ax2.set_title("Tangent Gaussian (σ=0.3)")

# vMF
ax3 = fig.add_subplot(133, projection='3d')
mu = torch.tensor([0.,0.,1.])
vmf = sample_vmf(4000, kappa=15, mu=mu)
ax3.scatter(vmf[:,0], vmf[:,1], vmf[:,2], s=5)
ax3.set_title("von Mises-Fisher (κ=15)")

for ax in [ax1, ax2, ax3]:
    ax.set_xlim([-1,1])
    ax.set_ylim([-1,1])
    ax.set_zlim([-1,1])

plt.show()