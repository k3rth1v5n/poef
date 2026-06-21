import pybullet as p
import pybullet_data
import numpy as np

p.connect(p.DIRECT)

urdf_path = "/home/keerthi/GraspTrajOpt/data/robots/panda/panda.urdf"
robot = p.loadURDF(urdf_path, useFixedBase=True)

# Print all joints and links
num_joints = p.getNumJoints(robot)
print("Num joints:", num_joints)
for i in range(num_joints):
    info = p.getJointInfo(robot, i)
    print(f"joint {i}: name={info[1].decode()} type={info[2]} "
          f"parent={info[16]} child_link={info[12].decode()}")

# Get link transforms at zero config (default state)
link_names = ["panda_hand", "panda_leftfinger", "panda_rightfinger"]

def get_link_transform(robot, link_name):
    for i in range(p.getNumJoints(robot)):
        info = p.getJointInfo(robot, i)
        if info[12].decode() == link_name:
            state = p.getLinkState(robot, i, computeForwardKinematics=True)
            pos = state[4]   # world position
            orn = state[5]   # world orientation quaternion xyzw
            T = np.eye(4)
            T[:3, 3]  = pos
            T[:3, :3] = np.array(p.getMatrixFromQuaternion(orn)).reshape(3,3)
            return T
    return None

T_hand  = get_link_transform(robot, "panda_hand")
T_left  = get_link_transform(robot, "panda_leftfinger")
T_right = get_link_transform(robot, "panda_rightfinger")

print("T_hand:\n", np.round(T_hand, 4))
print("T_leftfinger:\n", np.round(T_left, 4))
print("T_rightfinger:\n", np.round(T_right, 4))

p_mid = 0.5 * (T_left[:3,3] + T_right[:3,3])
print("\nfinger midpoint:", np.round(p_mid, 4))

T_mid = np.eye(4)
T_mid[:3,:3] = T_hand[:3,:3]
T_mid[:3, 3] = p_mid

T_mid_to_hand = np.linalg.inv(T_mid) @ T_hand
print("\nT_mid_to_hand:\n", np.round(T_mid_to_hand, 6))
print("translation:", np.round(T_mid_to_hand[:3,3], 6))

p.disconnect()