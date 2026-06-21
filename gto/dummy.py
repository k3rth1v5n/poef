import roboticstoolbox as rtb
import swift
import spatialgeometry as sg
import spatialmath as sm
import numpy as np
from scipy.interpolate import CubicSpline

# ── Load trajectory ──────────────────────────────────────────
Tee_traj = np.load('/home/keerthi/GraspTrajOpt/Tee_traj.npy')
print(f"Loaded Tee_traj.npy  shape: {Tee_traj.shape}")
print(f"dtype: {Tee_traj.dtype}")

# ── Handle different possible shapes ─────────────────────────
if Tee_traj.ndim == 2:
    Tee_traj = Tee_traj[np.newaxis, ...]
elif Tee_traj.ndim == 3 and Tee_traj.shape[1] != 4:
    Tee_traj = Tee_traj.transpose(2, 0, 1)

N = Tee_traj.shape[0]
print(f"Number of poses: {N}")

# ── Fix each matrix to be a valid SE3 ────────────────────────
def to_valid_SE3(mat):
    T = mat.astype(float).copy()
    R = T[:3, :3]
    U, _, Vt = np.linalg.svd(R)
    R_ortho = U @ Vt
    if np.linalg.det(R_ortho) < 0:
        U[:, -1] *= -1
        R_ortho = U @ Vt
    T[:3, :3] = R_ortho
    T[3, :]   = [0, 0, 0, 1]
    return sm.SE3(T, check=False)

# ── Setup robot and confirm link names ───────────────────────
panda_ik = rtb.models.Panda()

print("\nAvailable links:")
for link in panda_ik.links:
    print(f"  {link.name}")

# ── Solve IK wrt panda_hand ───────────────────────────────────
print("\nSolving IK wrt panda_hand ...")
q_waypoints = []
q_prev = panda_ik.qr

for i in range(N):
    Tep = to_valid_SE3(Tee_traj[i])

    # KEY FIX: end='panda_hand' targets the hand frame, not the finger tips
    sol = panda_ik.ik_LM(Tep, q0=q_prev, end='panda_hand')

    if sol[1]:
        q_waypoints.append(sol[0])
        q_prev = sol[0]
    else:
        print(f"  IK failed at waypoint {i}, reusing previous solution")
        q_waypoints.append(q_prev)

q_waypoints = np.array(q_waypoints)  # (N, 7)
print(f"IK solved: {q_waypoints.shape}")

# ── FK verification at first waypoint ────────────────────────
T_check = panda_ik.fkine(q_waypoints[0], end='panda_hand')
print(f"\nFK check (waypoint 0):")
print(f"  Desired  t: {Tee_traj[0][:3, 3].round(4)}")
print(f"  Achieved t: {T_check.t.round(4)}")

# ── Cubic Spline smoothing ────────────────────────────────────
print("\nSmoothing with Cubic Spline ...")
t_orig   = np.linspace(0, 1, N)
n_smooth = max(200, N * 10)
t_smooth = np.linspace(0, 1, n_smooth)

cs         = CubicSpline(t_orig, q_waypoints, bc_type='clamped')
q_smooth   = cs(t_smooth)
qd_smooth  = cs(t_smooth, 1)
qdd_smooth = cs(t_smooth, 2)

# Clamp to joint limits
qlim     = panda_ik.qlim
q_smooth = np.clip(q_smooth, qlim[0], qlim[1])
print(f"Smoothed to {n_smooth} points")

# ── Launch Swift ─────────────────────────────────────────────
env = swift.Swift()
env.launch(realtime=True)

panda = rtb.models.Panda()
panda.q = q_smooth[0]
env.add(panda)

# ── Plot desired trajectory axes (static) ────────────────────
k = max(1, N // 20)
for i in range(0, N, k):
    env.add(sg.Axes(length=0.06, pose=to_valid_SE3(Tee_traj[i])))

env.add(sg.Axes(length=0.10, pose=to_valid_SE3(Tee_traj[0])))   # start
env.add(sg.Axes(length=0.10, pose=to_valid_SE3(Tee_traj[-1])))  # end
print(f"Plotted {len(range(0, N, k)) + 2} desired trajectory frames")

# ── Animate ───────────────────────────────────────────────────
print("\nExecuting smoothed trajectory ...")
dt = 0.02

for i, q in enumerate(q_smooth):
    panda.q = q
    env.step(dt)
    if i % 50 == 0:
        print(f"  Progress: {100*i/n_smooth:.1f}%", end='\r')

print("\nTrajectory complete!")
env.hold()