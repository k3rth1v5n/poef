import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
from scipy.ndimage import gaussian_filter1d

# -------------------------
# CONFIG
# -------------------------
H = 120
N_TRAJ = 200
TIMESTEPS = [0, 20, 64, 128]
T = 128

# -------------------------
# 1. BASE TRAJECTORY (3D sinusoid)
# -------------------------
t = np.linspace(0, 1, H)

x = 2*t - 1
y = 0.6*np.sin(2*np.pi*t) + 0.3*np.sin(4*np.pi*t)
z = 0.5*np.sin(2*np.pi*t + np.pi/4)

xyz0 = np.stack([x, y, z], axis=1)

# -------------------------
# 2. CONSISTENT ROTATION (tangent aligned)
# -------------------------
dx = np.gradient(x)
dy = np.gradient(y)
dz = np.gradient(z)

tangent = np.stack([dx, dy, dz], axis=1)
tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)

# map tangent direction → rotation
ref = np.array([1, 0, 0])
rotvecs = np.cross(ref, tangent)
angles = np.linalg.norm(rotvecs, axis=1)

rotvecs = rotvecs / (angles[:,None] + 1e-8)
rotvecs = rotvecs * angles[:,None]

R0 = R.from_rotvec(rotvecs).as_matrix()

# -------------------------
# 3. SAMPLE TRAJECTORIES
# -------------------------
def sample_translation_trajectories():
    trajs = []
    for _ in range(N_TRAJ):
        noise = np.random.randn(H,3)
        noise = gaussian_filter1d(noise, sigma=2, axis=0)
        trajs.append(xyz0 + 0.05*noise)
    return np.stack(trajs)

def sample_rotation_trajectories():
    trajs = []
    for _ in range(N_TRAJ):
        axis = np.random.randn(H,3)
        axis = gaussian_filter1d(axis, sigma=2, axis=0)
        axis /= np.linalg.norm(axis, axis=1, keepdims=True)

        angle = np.random.randn(H)
        angle = gaussian_filter1d(angle, sigma=2)

        R_noise = R.from_rotvec(0.1 * axis * angle[:,None]).as_matrix()
        trajs.append(R0 @ R_noise)

    return np.stack(trajs)

# -------------------------
# 4. DIFFUSION
# -------------------------
def diffuse_translation(trajs, t):
    alpha = 1 - t/T
    noise = np.random.randn(*trajs.shape)
    return np.sqrt(alpha)*trajs + np.sqrt(1-alpha)*noise

def diffuse_rotation(trajs, t):
    scale = t/T
    B = trajs.shape[0]

    axis = np.random.randn(B, H, 3)
    axis /= np.linalg.norm(axis, axis=2, keepdims=True)

    angle = np.random.randn(B, H) * scale * 2.0

    R_noise = R.from_rotvec(
        axis.reshape(-1,3) * angle.reshape(-1,1)
    ).as_matrix().reshape(B, H, 3, 3)

    return trajs @ R_noise

# -------------------------
# 5. SO3 → SPHERE
# -------------------------
def rotation_to_sphere(Rmats):
    ref = np.array([1, 0, 0])
    pts = (Rmats @ ref[:,None]).squeeze(-1)
    pts /= np.linalg.norm(pts, axis=2, keepdims=True)
    return pts

# -------------------------
# SAMPLE
# -------------------------
trans_trajs = sample_translation_trajectories()
rot_trajs = sample_rotation_trajectories()

# -------------------------
# PLOT
# -------------------------
fig = plt.figure(figsize=(14,6))

for i, tstep in enumerate(TIMESTEPS):

    # ---- Translation ----
    xt = diffuse_translation(trans_trajs, tstep)
    pts = xt.reshape(-1,3)

    ax = fig.add_subplot(2, len(TIMESTEPS), i+1, projection='3d')
    ax.scatter(pts[:,0], pts[:,1], pts[:,2], s=0.01,color = 'dimgray')

    ax.set_title(f"Translation t={tstep}")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])

    # fixed camera
    ax.view_init(elev=20, azim=45)

    # ---- Rotation ----
    Rt = diffuse_rotation(rot_trajs, tstep)
    sphere_pts = rotation_to_sphere(Rt).reshape(-1,3)

    ax = fig.add_subplot(2, len(TIMESTEPS), len(TIMESTEPS)+i+1, projection='3d')

    # draw sphere
    u, v = np.mgrid[0:2*np.pi:30j, 0:np.pi:15j]
    xs = np.cos(u)*np.sin(v)
    ys = np.sin(u)*np.sin(v)
    zs = np.cos(v)

    ax.plot_wireframe(xs, ys, zs, color='gray', alpha=0.2)

    ax.scatter(sphere_pts[:,0], sphere_pts[:,1], sphere_pts[:,2], s=0.01, color='dimgray')

    ax.set_title(f"Rotation t={tstep}")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])

    # IMPORTANT: sphere view
    ax.view_init(elev=20, azim=0)

plt.tight_layout()
plt.show()