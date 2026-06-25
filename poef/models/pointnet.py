import torch
import torch.nn as nn
import torch.nn.functional as F
# supress pytorch user warnings
import warnings
warnings.filterwarnings("ignore")


class Tnet(nn.Module):
    def __init__(self, dim, num_points=300):
        super(Tnet, self).__init__()   # ← REQUIRED

        self.dim = dim
        self.conv1 = nn.Conv1d(dim,64,1)
        self.conv2 = nn.Conv1d(64,128,1)
        self.conv3 = nn.Conv1d(128,1024,1)
        self.linear1 = nn.Linear(1024,512)
        self.linear2 = nn.Linear(512,256)
        self.linear3 = nn.Linear(256,dim*dim)

        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)

        self.max_pool = nn.MaxPool1d(num_points)

    def forward(self, x):
        bs = x.shape[0]

        # pass through shared MLP layers (conv1d)
        x = self.bn1(F.relu(self.conv1(x)))
        x = self.bn2(F.relu(self.conv2(x)))
        x = self.bn3(F.relu(self.conv3(x)))

        # max pool over num points
        x = self.max_pool(x).view(bs, -1)
        
        # pass through MLP
        x = self.bn4(F.relu(self.linear1(x)))
        x = self.bn5(F.relu(self.linear2(x)))
        x = self.linear3(x)

        # initialize identity matrix
        iden = torch.eye(self.dim, requires_grad=True).repeat(bs, 1, 1)
        if x.is_cuda:
            iden = iden.cuda()

        x = x.view(-1, self.dim, self.dim) + iden

        return x
        
class PointNetBackbone(nn.Module):
    def __init__(self, num_points=300, num_global_feats=1024, local_feat=False):
        super(PointNetBackbone, self).__init__()

        self.local_feat = local_feat

        self.tnet_input = Tnet(3, num_points)

        self.conv1 = nn.Conv1d(3, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, num_global_feats, 1)

        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(num_global_feats)

        self.max_pool = nn.MaxPool1d(num_points)

    def forward(self, x):
        # x: [B, 3, N]
        B, _, N = x.shape

        # input transform
        A_input = self.tnet_input(x)
        x = torch.bmm(A_input, x)

        # shared MLP
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.bn3(self.conv3(x))

        # global feature
        global_feat = self.max_pool(x).view(B, -1)

        if self.local_feat:
            # concatenate local + global
            global_expanded = global_feat.unsqueeze(-1).repeat(1,1,N)
            return torch.cat([x, global_expanded], dim=1)
        else:
            return global_feat

