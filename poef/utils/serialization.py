import os
import pickle
import glob
import torch
import pdb
from torch.utils.data import Dataset
from collections import namedtuple
import json

DiffusionExperiment = namedtuple(
    'Diffusion', 'dataset renderer model diffusion ema trainer epoch')

Batch = namedtuple('Batch', ['trajectories', 'conditions'])
folder = "/home/keerthi/GraspTrajOpt/scenereplica_data/my_scenes/metadata"


class TrajectoryDataset(Dataset):
    def __init__(self, folder, horizon=10, action_dim=9, cond_dim=300):
        self.samples = []
        self.horizon = horizon
        self.action_dim = 10
        self.cond_dim = 2
        self.transition_dim = 12

        # Load all json files in the folder
        for file in os.listdir(folder):
            if file.endswith(".json"):
                file_path = os.path.join(folder, file)
                with open(file_path, "r") as f:
                    data = json.load(f)
                    self.samples.append(data)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        data = self.samples[idx]

        # [T, action_dim]
        traj = torch.tensor(data["joints"], dtype=torch.float32)
        # [T, cond_dim]
        sdf = torch.tensor(data["sdf"], dtype=torch.float32)

        # take last horizon steps
        traj = traj[-self.horizon:]
        sdf = sdf[-self.horizon:]

        # concat actions + sdf -> [H, action_dim + cond_dim]
        _, smallest_indices = torch.topk(
            torch.abs(sdf[-1, :]), k=100, largest=False)
        sdf_20 = sdf[:, smallest_indices]
        traj_full = torch.cat([traj, sdf_20], dim=-1)

        # conditions: (start state full vector, last sdf only)
        conditions = {
            0: traj_full[0, :],
            self.horizon-1: traj_full[-1, :]   # only sdf at last step
        }

        return Batch(
            trajectories=traj_full,
            conditions=conditions
        )


def mkdir(savepath):
    """
        returns `True` iff `savepath` is created
    """
    if not os.path.exists(savepath):
        os.makedirs(savepath)
        return True
    else:
        return False


def get_latest_epoch(loadpath):
    states = glob.glob1(os.path.join(*loadpath), 'state_*')
    latest_epoch = -1
    for state in states:
        epoch = int(state.replace('state_', '').replace('.pt', ''))
        latest_epoch = max(epoch, latest_epoch)
    return latest_epoch


def load_config(*loadpath):
    loadpath = os.path.join(*loadpath)
    config = pickle.load(open(loadpath, 'rb'))
    print(f'[ utils/serialization ] Loaded config from {loadpath}')
    print(config)
    return config


def load_diffusion(*loadpath, epoch='latest', device='cuda:0'):
    # dataset_config = load_config(*loadpath, 'dataset_config.pkl')
    dataset_config = None
    # render_config = load_config(*loadpath, 'render_config.pkl')
    render_config = None
    model_config = load_config(*loadpath, 'model_config.pkl')
    diffusion_config = load_config(*loadpath, 'diffusion_config.pkl')
    trainer_config = load_config(*loadpath, 'trainer_config.pkl')

    # remove absolute path for results loaded from azure
    # @TODO : remove results folder from within trainer class
    trainer_config._dict['results_folder'] = os.path.join(*loadpath)

    # dataset = dataset_config()
    # renderer = render_config()
    dataset = TrajectoryDataset(folder, 16, 12, 2)
    renderer = None

    model = model_config()
    diffusion = diffusion_config(model)
    trainer = trainer_config(diffusion, dataset, renderer)

    if epoch == 'latest':
        epoch = get_latest_epoch(loadpath)

    print(f'\n[ utils/serialization ] Loading model epoch: {epoch}\n')

    trainer.load(epoch)

    return DiffusionExperiment(dataset, renderer, model, diffusion, trainer.ema_model, trainer, epoch)
