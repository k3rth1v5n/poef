import torch
import torch.nn as nn
import torch.nn.functional as F


# class ObjectConditioningModule(nn.Module):
#     """
#     Lightweight object conditioning — designed for 4GB GPU.

#     No graph conv, no multi-scale, no linalg.
#     Just: pairwise distances + dot products with centroid direction
#     -> MLP -> surface tokens + orientation tokens + global token.

#     All features are rotation invariant (no equivariance overhead).
#     """

#     def __init__(self, dim=64, k=8):
#         super().__init__()
#         self.k   = k
#         self.dim = dim

#         # per-point features: dist_to_centroid(1) + dot_with_centroid_dir(1)
#         #                     + mean_neighbor_dist(1) + std_neighbor_dist(1) = 4
#         self.feat_mlp = nn.Sequential(
#             nn.Linear(4, dim),
#             nn.SiLU(),
#             nn.Linear(dim, dim),
#             nn.LayerNorm(dim),
#         )

#         # grasp relevance: which points matter?
#         self.relevance = nn.Sequential(
#             nn.Linear(dim, 32),
#             nn.SiLU(),
#             nn.Linear(32, 1),
#         )

#         # surface token: feat + world_xyz(3) + centroid_dir(3) + relevance(1)
#         self.surface_tok = nn.Sequential(
#             nn.Linear(dim + 7, dim),
#             nn.SiLU(),
#             nn.LayerNorm(dim),
#         )

#         # orientation token: centroid_dir as gripper approach hint (3 -> dim)
#         self.orient_tok = nn.Sequential(
#             nn.Linear(3, dim),
#             nn.SiLU(),
#             nn.LayerNorm(dim),
#         )

#         # global summary
#         self.global_tok = nn.Sequential(
#             nn.Linear(dim, dim),
#             nn.SiLU(),
#             nn.LayerNorm(dim),
#         )

#     def forward(self, obj_points):
#         """
#         obj_points: [B, N, 3]  world frame, already permuted

#         returns:
#             tokens:      [B, N+2, dim]
#             rel_weights: [B, N]
#         """
#         B, N, _ = obj_points.shape

#         # ---- normalize ----
#         centroid = obj_points.mean(dim=1, keepdim=True)   # [B, 1, 3]
#         xyz_c    = obj_points - centroid                   # [B, N, 3]
#         scale    = xyz_c.norm(dim=-1).max(
#             dim=1
#         )[0].clamp(min=1e-8).view(B, 1, 1)
#         xyz_n    = xyz_c / scale                           # [B, N, 3]

#         # ---- rotation invariant per-point features ----
#         # distance to centroid
#         dist_to_c = xyz_n.norm(dim=-1, keepdim=True)      # [B, N, 1]

#         # direction from centroid to point (unit vector)
#         cent_dir  = F.normalize(xyz_n, dim=-1)             # [B, N, 3]

#         # dot product of each point with its centroid direction
#         # (always 1.0 for unit vector, but useful after MLP mixing)
#         dot_c     = (xyz_n * cent_dir).sum(
#             dim=-1, keepdim=True
#         )                                                  # [B, N, 1]

#         # simple knn neighbor stats — no gather, just pairwise dist matrix
#         # memory: [B, N, N] float32 = 16*300*300*4 = 5.4MB, fine for 4GB
#         D         = torch.cdist(xyz_n, xyz_n)              # [B, N, N]
#         k_safe    = min(self.k, N - 1)
#         knn_dists = D.topk(
#             k_safe + 1, largest=False
#         )[0][:, :, 1:]                                     # [B, N, k]  exclude self

#         mean_nd   = knn_dists.mean(dim=-1, keepdim=True)   # [B, N, 1]
#         std_nd    = knn_dists.std(dim=-1, keepdim=True)    # [B, N, 1]

#         # stack all 4 rotation invariant features
#         feat_in   = torch.cat(
#             [dist_to_c, dot_c, mean_nd, std_nd], dim=-1
#         )                                                  # [B, N, 4]

#         h         = self.feat_mlp(feat_in)                 # [B, N, dim]

#         # ---- grasp relevance ----
#         rel = torch.softmax(
#             self.relevance(h).squeeze(-1), dim=1
#         )                                                  # [B, N]

#         # ---- surface tokens ----
#         surf_in   = torch.cat([
#             h,                                             # [B, N, dim]
#             obj_points,                                    # [B, N, 3]  world xyz
#             cent_dir,                                      # [B, N, 3]  orientation hint
#             rel.unsqueeze(-1),                             # [B, N, 1]
#         ], dim=-1)                                         # [B, N, dim+7]
#         surf_tok  = self.surface_tok(surf_in)              # [B, N, dim]
#         surf_tok  = surf_tok * (1 + rel.unsqueeze(-1))

#         # ---- orientation tokens ----
#         # centroid_dir = rough approach direction for each surface point
#         orient_tok    = self.orient_tok(cent_dir)          # [B, N, dim]
#         orient_tok    = orient_tok * (1 + rel.unsqueeze(-1))
#         orient_global = (
#             orient_tok * rel.unsqueeze(-1)
#         ).sum(dim=1, keepdim=True)                         # [B, 1, dim]

#         # ---- global token ----
#         global_tok = self.global_tok(
#             (h * rel.unsqueeze(-1)).sum(dim=1, keepdim=True)
#         )                                                  # [B, 1, dim]

#         # ---- stack: [global | orient | surface] ----
#         tokens = torch.cat([
#             global_tok,                                    # [B, 1,   dim]
#             orient_global,                                 # [B, 1,   dim]
#             surf_tok,                                      # [B, N,   dim]
#         ], dim=1)                                          # [B, N+2, dim]

#         return tokens, rel
import torch
import torch.nn as nn
import torch.nn.functional as F


class ObjectConditioningModule(nn.Module):
    """
    Lightweight object conditioning — NO relevance weighting.

    Pure geometric encoding:
    - rotation invariant features
    - uniform contribution from all points
    - mean pooling instead of attention

    Good as a clean baseline.
    """

    def __init__(self, dim=64, k=8):
        super().__init__()
        self.k = k
        self.dim = dim

        # per-point features: 4 dims
        self.feat_mlp = nn.Sequential(
            nn.Linear(4, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )

        # surface token: feat + xyz(3) + cent_dir(3) = dim + 6
        self.surface_tok = nn.Sequential(
            nn.Linear(dim + 6, dim),
            nn.SiLU(),
            nn.LayerNorm(dim),
        )

        # orientation token
        self.orient_tok = nn.Sequential(
            nn.Linear(3, dim),
            nn.SiLU(),
            nn.LayerNorm(dim),
        )

        # global token
        self.global_tok = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.LayerNorm(dim),
        )

    def forward(self, obj_points):
        """
        obj_points: [B, N, 3]

        returns:
            tokens: [B, N+2, dim]
        """
        B, N, _ = obj_points.shape

        # ---- normalize ----
        centroid = obj_points.mean(dim=1, keepdim=True)
        xyz_c = obj_points - centroid

        scale = xyz_c.norm(dim=-1).pow(2).mean(dim=1).sqrt().clamp(min=1e-8).view(B, 1, 1)
        xyz_n = xyz_c / scale

        # ---- features ----
        dist_to_c = xyz_n.norm(dim=-1, keepdim=True)
        cent_dir = F.normalize(xyz_n, dim=-1)

        # pairwise distances
        D = torch.cdist(xyz_n, xyz_n)

        k_safe = min(self.k, N - 1)
        knn = D.topk(k_safe + 1, largest=False)
        knn_dists = knn.values[:, :, 1:]

        idx = knn.indices[:, :, 1:]
        idx_expanded = idx.unsqueeze(-1).expand(-1, -1, -1, 3)

        neighbors = torch.gather(
            xyz_n.unsqueeze(1).expand(-1, N, -1, 3),
            2,
            idx_expanded
        )

        local_diff = neighbors - xyz_n.unsqueeze(2)
        normal_est = F.normalize(local_diff.mean(dim=2), dim=-1)

        tilt = (normal_est * cent_dir).sum(dim=-1, keepdim=True)

        mean_nd = knn_dists.mean(dim=-1, keepdim=True)
        std_nd = knn_dists.std(dim=-1, keepdim=True)
        cv_nd = std_nd / (mean_nd + 1e-8)

        feat_in = torch.cat([dist_to_c, tilt, mean_nd, cv_nd], dim=-1)
        h = self.feat_mlp(feat_in)

        # ---- surface tokens ----
        surf_in = torch.cat([
            h,
            obj_points,
            cent_dir
        ], dim=-1)

        surf_tok = self.surface_tok(surf_in)

        # ---- orientation token (mean pooling) ----
        orient_tok = self.orient_tok(cent_dir)
        orient_global = orient_tok.mean(dim=1, keepdim=True)

        # ---- global token (mean pooling) ----
        global_tok = self.global_tok(
            h.mean(dim=1, keepdim=True)
        )

        # ---- stack ----
        tokens = torch.cat([
            global_tok,     # [B, 1, dim]
            orient_global,  # [B, 1, dim]
            surf_tok        # [B, N, dim]
        ], dim=1)

        return tokens