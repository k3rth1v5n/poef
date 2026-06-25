import numpy as np

grasp_file = "/home/keerthi/GraspTrajOpt/scenereplica_data/grasp_data/panda_simulated/003_cracker_box.npy"

data = np.load(grasp_file, allow_pickle=True, fix_imports=True, encoding="bytes").item()
print("Keys:", data.keys())

for k, v in data.items():
    if hasattr(v, 'shape'):
        print(f"  {k}: shape={v.shape}, dtype={v.dtype}")
    else:
        print(f"  {k}: {type(v)} = {v}")