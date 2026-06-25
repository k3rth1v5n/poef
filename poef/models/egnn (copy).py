import torch
import torch.nn as nn
import torch.nn.functional as F
# class ObjectConditioningModule(nn.Module):
#     """
#     Surface-aware point cloud conditioning.

#     Key insight: instead of eigenvalue decomposition to detect
#     flat/cylindrical/corner surfaces, we directly encode the
#     RELATIVE POSITIONS of neighbors. The MLP learns to recognize
#     surface types from the spatial pattern of neighbors.

#     flat face   -> neighbors spread in a plane  -> specific pattern
#     cylinder    -> neighbors spread along axis  -> different pattern
#     corner      -> neighbors spread in 3D       -> another pattern

#     This is what PointNet++ does at its core, but with explicit
#     surface token output for cross-attention.
#     """
#     def __init__(self, dim=64, k=16, boundary_cap=3.0):
#         super().__init__()
#         self.k   = k
#         self.dim = dim
#         self.boundary_cap = boundary_cap

#         # local patch encoder
#         # input per neighbor: rel_xyz(3) + dist(1) + center_xyz(3) = 7
#         # this directly sees the SHAPE of the local neighborhood
#         self.patch_mlp = nn.Sequential(
#             nn.Linear(7, dim),
#             nn.LayerNorm(dim),
#             nn.SiLU(),
#             nn.Linear(dim, dim),
#             nn.LayerNorm(dim),
#             nn.SiLU(),
#             nn.Linear(dim, dim),
#             nn.LayerNorm(dim),
#         )

#         # grasp relevance
#         self.relevance = nn.Sequential(
#             nn.Linear(dim, 32),
#             nn.SiLU(),
#             nn.Linear(32, 1),
#         )

#         # surface token
#         # h[dim] + world_xyz[3] + patch_size[1] + rel[1] = dim+5
#         self.surface_tok = nn.Sequential(
#             nn.Linear(dim + 5, dim),
#             nn.SiLU(),
#             nn.LayerNorm(dim),
#         )

#         # geometry summary token
#         # weighted_h[dim] + object_extent[1] = dim+1
#         self.geom_tok = nn.Sequential(
#             nn.Linear(dim + 1, dim),
#             nn.SiLU(),
#             nn.LayerNorm(dim),
#         )

#         # spatial summary token
#         # weighted_h[dim] + centroid[3] = dim+3
#         self.global_tok = nn.Sequential(
#             nn.Linear(dim + 3, dim),
#             nn.SiLU(),
#             nn.LayerNorm(dim),
#         )

#         # orthogonal projections
#         self.geom_proj   = nn.Linear(dim, dim, bias=False)
#         self.global_proj = nn.Linear(dim, dim, bias=False)

#     def forward(self, obj_points):
#         """
#         obj_points: [B, N, 3]  world frame
#         returns:
#             tokens     : [B, N+2, dim]
#             rel_weights: [B, N]
#         """
#         B, N, _ = obj_points.shape

#         # ── 1. Normalize ─────────────────────────────────────────────────
#         centroid      = obj_points.mean(dim=1, keepdim=True)     # [B, 1, 3]
#         xyz_c         = obj_points - centroid                     # [B, N, 3]
#         scale         = xyz_c.norm(dim=-1).max(dim=1)[0]\
#                             .clamp(min=1e-8).view(B, 1, 1)
#         xyz_n         = xyz_c / scale                             # [B, N, 3]
#         object_extent = scale.view(B, 1)                         # [B, 1]

#         # ── 2. KNN ───────────────────────────────────────────────────────
#         k_safe   = min(self.k, N - 1)
#         D        = torch.cdist(xyz_n, xyz_n)                     # [B, N, N]
#         topk_out = D.topk(k_safe + 1, largest=False)
#         knn_d    = topk_out[0][:, :, 1:]                         # [B, N, k]
#         knn_idx  = topk_out[1][:, :, 1:]                         # [B, N, k]

#         # ── 3. Gather neighbor positions ─────────────────────────────────
#         idx_exp  = knn_idx.unsqueeze(-1).expand(-1, -1, -1, 3)
#         nbr_xyz  = torch.gather(
#             xyz_n.unsqueeze(2).expand(-1, -1, N, -1),
#             dim=2, index=idx_exp
#         )                                                         # [B, N, k, 3]

#         # ── 4. Local patch features ───────────────────────────────────────
#         # relative positions directly encode surface shape
#         rel_xyz  = nbr_xyz - xyz_n.unsqueeze(2)                  # [B, N, k, 3]
#         dist     = knn_d.unsqueeze(-1)                           # [B, N, k, 1]
#         center   = xyz_n.unsqueeze(2).expand_as(rel_xyz)         # [B, N, k, 3]

#         # [B, N, k, 7]  each neighbor: where it is relative + absolute center
#         patch_in = torch.cat([rel_xyz, dist, center], dim=-1)

#         # encode each neighbor independently
#         patch_feat = self.patch_mlp(patch_in)                    # [B, N, k, dim]

#         # max pool over neighbors → surface shape summary per point
#         # max pool picks the most "activated" neighbor pattern
#         h = patch_feat.max(dim=2)[0]                             # [B, N, dim]

#         # ── 5. Boundary-aware relevance ───────────────────────────────────
#         mean_nd    = knn_d.mean(-1)                              # [B, N]
#         std_nd     = knn_d.std(-1)                               # [B, N]
#         boundary_w = (std_nd / (mean_nd + 1e-8))\
#                          .clamp(0, self.boundary_cap)

#         raw_rel = self.relevance(h).squeeze(-1)
#         rel     = torch.sigmoid(raw_rel) / (1.0 + boundary_w)
#         rel     = rel / rel.sum(dim=1, keepdim=True).clamp(min=1e-8)

#         # ── 6. Surface tokens ─────────────────────────────────────────────
#         patch_size = knn_d.mean(-1, keepdim=True) \
#                          * scale.squeeze(-1).unsqueeze(-1)       # [B, N, 1]

#         surf_in  = torch.cat([
#             h,
#             xyz_n,                   # where on normalized object
#             patch_size,              # local region world size
#             rel.unsqueeze(-1),       # relevance
#         ], dim=-1)                                               # [B, N, dim+5]
#         surf_tok = self.surface_tok(surf_in)                     # [B, N, dim]

#         # ── 7. Summary tokens ─────────────────────────────────────────────
#         weighted_h = (h * rel.unsqueeze(-1)).sum(dim=1)          # [B, dim]

#         geom_raw   = self.geom_tok(
#             torch.cat([weighted_h, object_extent], dim=-1)
#         )                                                         # [B, dim]
#         global_raw = self.global_tok(
#             torch.cat([weighted_h, centroid.squeeze(1)], dim=-1)
#         )                                                         # [B, dim]

#         # ── 8. Orthogonalize summary tokens ──────────────────────────────
#         g_tok = self.geom_proj(geom_raw).unsqueeze(1)            # [B, 1, dim]
#         s_tok = self.global_proj(global_raw).unsqueeze(1)        # [B, 1, dim]

#         u_n   = F.normalize(g_tok, dim=-1)
#         s_tok = s_tok - (s_tok * u_n).sum(-1, keepdim=True) * u_n

#         # ── 9. Stack ──────────────────────────────────────────────────────
#         tokens = torch.cat([g_tok, s_tok, surf_tok], dim=1)      # [B, N+2, dim]
#         return tokens, rel

# # # # class EGNNLayer(nn.Module):
# # # #     def __init__(self, feat_dim, use_normals=False):
# # # #         super().__init__()

# # # #         self.use_normals = use_normals
# # # #         self.coord_dim = 6 if use_normals else 3

# # # #         # edge input = hi + hj + relative_vector + distance
# # # #         edge_input_dim = feat_dim * 2 + self.coord_dim + 1

# # # #         self.edge_mlp = nn.Sequential(
# # # #             nn.Linear(edge_input_dim, feat_dim),
# # # #             nn.SiLU(),
# # # #             nn.Linear(feat_dim, feat_dim)
# # # #         )

# # # #         self.node_mlp = nn.Sequential(
# # # #             nn.Linear(feat_dim * 2, feat_dim),
# # # #             nn.SiLU(),
# # # #             nn.Linear(feat_dim, feat_dim)
# # # #         )

# # # #     def forward(self, x, h, k=16):
# # # #         """
# # # #         x: [B, N, C]  (C=3 or 6)
# # # #         h: [B, N, F]
# # # #         """

# # # #         B, N, F = h.shape

# # # #         # pairwise distances (only first 3 dims for xyz)
# # # #         xyz = x[..., :3]
# # # #         dist_matrix = torch.cdist(xyz, xyz)  # [B, N, N]

# # # #         idx = dist_matrix.topk(k=k+1, largest=False)[1][:, :, 1:]  # [B,N,k]

# # # #         idx_base = torch.arange(B, device=x.device).view(B, 1, 1) * N
# # # #         idx = idx + idx_base

# # # #         x_flat = x.reshape(B*N, -1)
# # # #         h_flat = h.reshape(B*N, F)

# # # #         neighbors_x = x_flat[idx.reshape(-1)].view(B, N, k, -1)
# # # #         neighbors_h = h_flat[idx.reshape(-1)].view(B, N, k, F)

# # # #         xi = x.unsqueeze(2).expand(-1, -1, k, -1)
# # # #         hi = h.unsqueeze(2).expand(-1, -1, k, -1)

# # # #         # 🔥 Relative direction vector
# # # #         rel = neighbors_x - xi  # [B,N,k,C]

# # # #         # distance magnitude
# # # #         # only xyz for distance
# # # #         dist = (rel[..., :3].pow(2).sum(-1, keepdim=True))

# # # #         # Edge features
# # # #         edge_input = torch.cat([hi, neighbors_h, rel, dist], dim=-1)
# # # #         edge_feat = self.edge_mlp(edge_input)

# # # #         # Aggregate
# # # #         agg = edge_feat.mean(dim=2)

# # # #         node_input = torch.cat([h, agg], dim=-1)
# # # #         h = self.node_mlp(node_input)

# # # #         return x, h


# # # # class EGNNBackbone(nn.Module):
# # # #     def __init__(self, feat_dim=128, num_layers=4, use_normals=False):
# # # #         super().__init__()

# # # #         self.use_normals = use_normals
# # # #         input_dim = 6 if use_normals else 3

# # # #         self.input_mlp = nn.Linear(input_dim, feat_dim)

# # # #         self.layers = nn.ModuleList([
# # # #             EGNNLayer(feat_dim, use_normals=use_normals)
# # # #             for _ in range(num_layers)
# # # #         ])

# # # #         self.output_mlp = nn.Sequential(
# # # #             nn.Linear(feat_dim, 256),
# # # #             nn.ReLU(),
# # # #             nn.Linear(256, 256)
# # # #         )

# # # #     def forward(self, x):
# # # #         """
# # # #         x: [B, N, 3] or [B, N, 6] (if normals)
# # # #         """

# # # #         h = self.input_mlp(x)

# # # #         for layer in self.layers:
# # # #             x, h = layer(x, h)

# # # #         h = self.output_mlp(h)

# # # #         return h  # [B, N, 256]

# # # # class EGNNLayer(nn.Module):
# # # #     def __init__(self, feat_dim, use_normals=False):
# # # #         super().__init__()

# # # #         self.use_normals = use_normals
# # # #         self.coord_dim = 6 if use_normals else 3

# # # #         edge_input_dim = feat_dim * 2 + self.coord_dim + 1

# # # #         self.edge_mlp = nn.Sequential(
# # # #             nn.Linear(edge_input_dim, feat_dim),
# # # #             nn.SiLU(),
# # # #             nn.Linear(feat_dim, feat_dim)
# # # #         )

# # # #         self.node_mlp = nn.Sequential(
# # # #             nn.Linear(feat_dim * 2, feat_dim),
# # # #             nn.SiLU(),
# # # #             nn.Linear(feat_dim, feat_dim)
# # # #         )

# # # #     def forward(self, x, h, k=16):
# # # #         B, N, F = h.shape

# # # #         xyz = x[..., :3]
# # # #         dist_matrix = torch.cdist(xyz, xyz)

# # # #         idx = dist_matrix.topk(k=k+1, largest=False)[1][:, :, 1:]

# # # #         idx_base = torch.arange(B, device=x.device).view(B, 1, 1) * N
# # # #         idx = idx + idx_base

# # # #         x_flat = x.reshape(B*N, -1)
# # # #         h_flat = h.reshape(B*N, F)

# # # #         neighbors_x = x_flat[idx.reshape(-1)].view(B, N, k, -1)
# # # #         neighbors_h = h_flat[idx.reshape(-1)].view(B, N, k, F)

# # # #         xi = x.unsqueeze(2).expand(-1, -1, k, -1)
# # # #         hi = h.unsqueeze(2).expand(-1, -1, k, -1)

# # # #         rel = neighbors_x - xi
# # # #         dist = (rel[..., :3].pow(2).sum(-1, keepdim=True))

# # # #         edge_input = torch.cat([hi, neighbors_h, rel, dist], dim=-1)
# # # #         edge_feat = self.edge_mlp(edge_input)

# # # #         agg = edge_feat.mean(dim=2)

# # # #         node_input = torch.cat([h, agg], dim=-1)
# # # #         h = self.node_mlp(node_input)

# # # #         return x, h


# # # # class EGNNBackbone(nn.Module):
# # # #     def __init__(self, feat_dim=128, num_layers=4, use_normals=False):
# # # #         super().__init__()

# # # #         self.use_normals = use_normals
# # # #         input_dim = 6 if use_normals else 3

# # # #         self.input_mlp = nn.Linear(input_dim, feat_dim)

# # # #         self.layers = nn.ModuleList([
# # # #             EGNNLayer(feat_dim, use_normals=use_normals)
# # # #             for _ in range(num_layers)
# # # #         ])

# # # #         self.output_mlp = nn.Sequential(
# # # #             nn.Linear(feat_dim, 256),
# # # #             nn.ReLU(),
# # # #             nn.Linear(256, 256)
# # # #         )

# # # #         # 🔥 Per-point hotspot head
# # # #         self.hotspot_head = nn.Sequential(
# # # #             nn.Linear(256, 128),
# # # #             nn.ReLU(),
# # # #             nn.Linear(128, 1)
# # # #         )

# # # #         # 🔥 Optional projection for diffusion conditioning
# # # #         self.cond_proj = nn.Linear(256, 256)

# # # #     def forward(self, x, return_hotspots=False):
# # # #         """
# # # #         x: [B, N, 3] or [B, N, 6]
# # # #         """

# # # #         h = self.input_mlp(x)

# # # #         for layer in self.layers:
# # # #             x, h = layer(x, h)

# # # #         h = self.output_mlp(h)   # [B, N, 256]

# # # #         # # 🔥 Per-point hotspot logits
# # # #         # hotspot_logits = self.hotspot_head(h)  # [B, N, 1]

# # # #         # # 🔥 Attention weights over points
# # # #         # attn = torch.softmax(hotspot_logits, dim=1)  # [B, N, 1]

# # # #         # # 🔥 Geometry-aware conditioning vector
# # # #         # cond = torch.sum(attn * h, dim=1)  # [B, 256]

# # # #         # cond = self.cond_proj(cond)

# # # #         # if return_hotspots:
# # # #         #     return cond, hotspot_logits.squeeze(-1)

# # # #         return h

# # # import torch
# # # import torch.nn as nn
# # # import torch.nn.functional as F


# # # # ============================================================
# # # # ORIGINAL EGNN (kept for reference / other uses)
# # # # ============================================================

# # # class EGNNLayer(nn.Module):
# # #     def __init__(self, feat_dim, use_normals=False):
# # #         super().__init__()
# # #         self.use_normals = use_normals
# # #         self.coord_dim = 6 if use_normals else 3
# # #         edge_input_dim = feat_dim * 2 + self.coord_dim + 1
# # #         self.edge_mlp = nn.Sequential(
# # #             nn.Linear(edge_input_dim, feat_dim),
# # #             nn.SiLU(),
# # #             nn.Linear(feat_dim, feat_dim)
# # #         )
# # #         self.node_mlp = nn.Sequential(
# # #             nn.Linear(feat_dim * 2, feat_dim),
# # #             nn.SiLU(),
# # #             nn.Linear(feat_dim, feat_dim)
# # #         )

# # #     def forward(self, x, h, k=16):
# # #         B, N, F = h.shape
# # #         xyz = x[..., :3]
# # #         dist_matrix = torch.cdist(xyz, xyz)
# # #         idx = dist_matrix.topk(k=k + 1, largest=False)[1][:, :, 1:]
# # #         idx_base = torch.arange(B, device=x.device).view(B, 1, 1) * N
# # #         idx = idx + idx_base
# # #         x_flat = x.reshape(B * N, -1)
# # #         h_flat = h.reshape(B * N, F)
# # #         neighbors_x = x_flat[idx.reshape(-1)].view(B, N, k, -1)
# # #         neighbors_h = h_flat[idx.reshape(-1)].view(B, N, k, F)
# # #         xi = x.unsqueeze(2).expand(-1, -1, k, -1)
# # #         hi = h.unsqueeze(2).expand(-1, -1, k, -1)
# # #         rel = neighbors_x - xi
# # #         dist = (rel[..., :3].pow(2).sum(-1, keepdim=True))
# # #         edge_input = torch.cat([hi, neighbors_h, rel, dist], dim=-1)
# # #         edge_feat = self.edge_mlp(edge_input)
# # #         agg = edge_feat.mean(dim=2)
# # #         node_input = torch.cat([h, agg], dim=-1)
# # #         h = self.node_mlp(node_input)
# # #         return x, h


# # # class EGNNBackbone(nn.Module):
# # #     def __init__(self, feat_dim=128, num_layers=4, use_normals=False):
# # #         super().__init__()
# # #         self.use_normals = use_normals
# # #         input_dim = 6 if use_normals else 3
# # #         self.input_mlp = nn.Linear(input_dim, feat_dim)
# # #         self.layers = nn.ModuleList([
# # #             EGNNLayer(feat_dim, use_normals=use_normals)
# # #             for _ in range(num_layers)
# # #         ])
# # #         self.output_mlp = nn.Sequential(
# # #             nn.Linear(feat_dim, 256),
# # #             nn.ReLU(),
# # #             nn.Linear(256, 256)
# # #         )
# # #         self.hotspot_head = nn.Sequential(
# # #             nn.Linear(256, 128),
# # #             nn.ReLU(),
# # #             nn.Linear(128, 1)
# # #         )
# # #         self.cond_proj = nn.Linear(256, 256)

# # #     def forward(self, x, return_hotspots=False):
# # #         h = self.input_mlp(x)
# # #         for layer in self.layers:
# # #             x, h = layer(x, h)
# # #         h = self.output_mlp(h)
# # #         return h


# ============================================================
# OBJECT CONDITIONING MODULE
# Drop-in replacement for EGNN conditioning block

# Fixes:
#   1. dimension bugs (mean dim=1 not dim=2, no wrong permute)
#   2. rotation invariant features via PPF + curvature
#   3. orientation hints for gripper (fixes orientation problem)
#   4. surface aware tokens for collision avoidance
#   5. multi scale graph conv for local geometry understanding

# Usage:
#   self.obj_cond = egnn.ObjectConditioningModule(dim=dim, k=8)
#   surface_tokens, rel_weights = self.obj_cond(obj_points)
#   surface_tokens: [B, N+2, dim]  drop-in for cross attention
#   rel_weights:    [B, N]         for supervision in p_losses
# ============================================================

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
#         self.k = k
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
#         xyz_c = obj_points - centroid                   # [B, N, 3]
#         scale = xyz_c.norm(dim=-1).max(
#             dim=1
#         )[0].clamp(min=1e-8).view(B, 1, 1)
#         xyz_n = xyz_c / scale                           # [B, N, 3]

#         # ---- rotation invariant per-point features ----
#         # distance to centroid
#         dist_to_c = xyz_n.norm(dim=-1, keepdim=True)      # [B, N, 1]

#         # direction from centroid to point (unit vector)
#         cent_dir = F.normalize(xyz_n, dim=-1)             # [B, N, 3]

#         # dot product of each point with its centroid direction
#         # (always 1.0 for unit vector, but useful after MLP mixing)
#         dot_c = (xyz_n * cent_dir).sum(
#             dim=-1, keepdim=True
#         )                                                  # [B, N, 1]

#         # simple knn neighbor stats — no gather, just pairwise dist matrix
#         # memory: [B, N, N] float32 = 16*300*300*4 = 5.4MB, fine for 4GB
#         D = torch.cdist(xyz_n, xyz_n)              # [B, N, N]
#         k_safe = min(self.k, N - 1)
#         knn_dists = D.topk(
#             k_safe + 1, largest=False
#         )[0][:, :, 1:]                                     # [B, N, k]  exclude self

#         mean_nd = knn_dists.mean(dim=-1, keepdim=True)   # [B, N, 1]
#         std_nd = knn_dists.std(dim=-1, keepdim=True)    # [B, N, 1]

#         # stack all 4 rotation invariant features
#         feat_in = torch.cat(
#             [dist_to_c, dot_c, mean_nd, std_nd], dim=-1
#         )                                                  # [B, N, 4]

#         h = self.feat_mlp(feat_in)                 # [B, N, dim]

#         # ---- grasp relevance ----
#         rel = torch.softmax(
#             self.relevance(h).squeeze(-1), dim=1
#         )                                                  # [B, N]

#         # ---- surface tokens ----
#         surf_in = torch.cat([
#             h,                                             # [B, N, dim]
#             # [B, N, 3]  world xyz
#             obj_points,
#             # [B, N, 3]  orientation hint
#             cent_dir,
#             rel.unsqueeze(-1),                             # [B, N, 1]
#         ], dim=-1)                                         # [B, N, dim+7]
#         surf_tok = self.surface_tok(surf_in)              # [B, N, dim]
#         surf_tok = surf_tok * (1 + rel.unsqueeze(-1))

#         # ---- orientation tokens ----
#         # centroid_dir = rough approach direction for each surface point
#         orient_tok = self.orient_tok(cent_dir)          # [B, N, dim]
#         orient_tok = orient_tok * (1 + rel.unsqueeze(-1))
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

class ObjectConditioningModule(nn.Module):
    """
    Lightweight object conditioning — designed for 4GB GPU.

    No graph conv, no multi-scale, no linalg.
    Just: pairwise distances + dot products with centroid direction
    -> MLP -> surface tokens + orientation tokens + global token.

    All features are rotation invariant (no equivariance overhead).
    """

    def __init__(self, dim=64, k=8):
        super().__init__()
        self.k   = k
        self.dim = dim

        # per-point features: dist_to_centroid(1) + dot_with_centroid_dir(1)
        #                     + mean_neighbor_dist(1) + std_neighbor_dist(1) = 4
        self.feat_mlp = nn.Sequential(
            nn.Linear(4, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )

        # grasp relevance: which points matter?
        self.relevance = nn.Sequential(
            nn.Linear(dim, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

        # surface token: feat + world_xyz(3) + centroid_dir(3) + relevance(1)
        self.surface_tok = nn.Sequential(
            nn.Linear(dim + 7, dim),
            nn.SiLU(),
            nn.LayerNorm(dim),
        )

        # orientation token: centroid_dir as gripper approach hint (3 -> dim)
        self.orient_tok = nn.Sequential(
            nn.Linear(3, dim),
            nn.SiLU(),
            nn.LayerNorm(dim),
        )

        # global summary
        self.global_tok = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.LayerNorm(dim),
        )

    def forward(self, obj_points):
        """
        obj_points: [B, N, 3]  world frame, already permuted

        returns:
            tokens:      [B, N+2, dim]
            rel_weights: [B, N]
        """
        B, N, _ = obj_points.shape

        # ---- normalize ----
        centroid = obj_points.mean(dim=1, keepdim=True)   # [B, 1, 3]
        xyz_c    = obj_points - centroid                   # [B, N, 3]
        scale    = xyz_c.norm(dim=-1).max(
            dim=1
        )[0].clamp(min=1e-8).view(B, 1, 1)
        xyz_n    = xyz_c / scale                           # [B, N, 3]

        # ---- rotation invariant per-point features ----
        # distance to centroid
        dist_to_c = xyz_n.norm(dim=-1, keepdim=True)      # [B, N, 1]

        # direction from centroid to point (unit vector)
        cent_dir  = F.normalize(xyz_n, dim=-1)             # [B, N, 3]

        # dot product of each point with its centroid direction
        # (always 1.0 for unit vector, but useful after MLP mixing)
        dot_c     = (xyz_n * cent_dir).sum(
            dim=-1, keepdim=True
        )                                                  # [B, N, 1]

        # simple knn neighbor stats — no gather, just pairwise dist matrix
        # memory: [B, N, N] float32 = 16*300*300*4 = 5.4MB, fine for 4GB
        D         = torch.cdist(xyz_n, xyz_n)              # [B, N, N]
        k_safe    = min(self.k, N - 1)
        knn_dists = D.topk(
            k_safe + 1, largest=False
        )[0][:, :, 1:]                                     # [B, N, k]  exclude self

        mean_nd   = knn_dists.mean(dim=-1, keepdim=True)   # [B, N, 1]
        std_nd    = knn_dists.std(dim=-1, keepdim=True)    # [B, N, 1]

        # stack all 4 rotation invariant features
        feat_in   = torch.cat(
            [dist_to_c, dot_c, mean_nd, std_nd], dim=-1
        )                                                  # [B, N, 4]

        h         = self.feat_mlp(feat_in)                 # [B, N, dim]

        # ---- grasp relevance ----
        rel = torch.softmax(
            self.relevance(h).squeeze(-1), dim=1
        )                                                  # [B, N]

        # ---- surface tokens ----
        surf_in   = torch.cat([
            h,                                             # [B, N, dim]
            obj_points,                                    # [B, N, 3]  world xyz
            cent_dir,                                      # [B, N, 3]  orientation hint
            rel.unsqueeze(-1),                             # [B, N, 1]
        ], dim=-1)                                         # [B, N, dim+7]
        surf_tok  = self.surface_tok(surf_in)              # [B, N, dim]
        surf_tok  = surf_tok * (1 + rel.unsqueeze(-1))

        # ---- orientation tokens ----
        # centroid_dir = rough approach direction for each surface point
        orient_tok    = self.orient_tok(cent_dir)          # [B, N, dim]
        orient_tok    = orient_tok * (1 + rel.unsqueeze(-1))
        orient_global = (
            orient_tok * rel.unsqueeze(-1)
        ).sum(dim=1, keepdim=True)                         # [B, 1, dim]

        # ---- global token ----
        global_tok = self.global_tok(
            (h * rel.unsqueeze(-1)).sum(dim=1, keepdim=True)
        )                                                  # [B, 1, dim]

        # ---- stack: [global | orient | surface] ----
        tokens = torch.cat([
            global_tok,                                    # [B, 1,   dim]
            orient_global,                                 # [B, 1,   dim]
            surf_tok,                                      # [B, N,   dim]
        ], dim=1)                                          # [B, N+2, dim]

        return tokens, rel
# # # # class ObjectConditioningModule(nn.Module):
# # # #     """
# # # #     Eigenvalue-based object conditioning for partial point clouds.

# # # #     Design:
# # # #     - Fixed camera, consistent partiality: simple mean centroid is fine
# # # #     - Novel objects: rotation-invariant eigenvalue features
# # # #     - Scale variation: absolute patch size + object extent in scale token
# # # #     - Partial cloud boundaries: downweighted via std/mean neighborhood ratio
# # # #     - No normal estimation: avoids sign ambiguity on partial clouds

# # # #     Interface (identical to original):
# # # #         obj_points  : [B, N, 3]
# # # #         tokens      : [B, N+2, dim]   for UNet cross-attention
# # # #         rel_weights : [B, N]          for p_losses supervision
# # # #     """

# # # #     def __init__(self, dim=64, k_coarse=16, k_fine=8):
# # # #         super().__init__()
# # # #         self.k_coarse = k_coarse
# # # #         self.k_fine = k_fine
# # # #         self.dim = dim

# # # #         # ---- feature MLP ----
# # # #         # input: 8 coarse eigenvalue features + 8 fine eigenvalue features
# # # #         # coarse (k=16): captures part-level shape
# # # #         #   e.g. "this neighborhood is cylindrical at the handle scale"
# # # #         # fine (k=8): captures surface detail
# # # #         #   e.g. "this point is on a sharp edge vs smooth curve"
# # # #         # together: model sees both what the primitive is AND its detail
# # # #         self.feat_mlp = nn.Sequential(
# # # #             nn.Linear(16, dim),
# # # #             nn.SiLU(),
# # # #             nn.Linear(dim, dim),
# # # #             nn.LayerNorm(dim),
# # # #         )

# # # #         # ---- grasp relevance ----
# # # #         # learns from demonstrations: which geometry gets grasped?
# # # #         # after training: high planarity → high relevance on flat-face objects
# # # #         #                 high linearity → high relevance on cylindrical objects
# # # #         # boundary penalty applied at inference: partial cloud edges suppressed
# # # #         self.relevance = nn.Sequential(
# # # #             nn.Linear(dim, 32),
# # # #             nn.SiLU(),
# # # #             nn.Linear(32, 1),
# # # #         )

# # # #         # ---- surface token MLP ----
# # # #         # combines:
# # # #         #   h        [dim]  : what geometry type is at this point
# # # #         #   xyz_n    [3]    : where on the normalized object (NOT world xyz)
# # # #         #   cent_dir [3]    : direction from centroid — rough spatial hint
# # # #         #   rel      [1]    : how relevant is this point for grasping
# # # #         #   patch_sz [1]    : absolute size of local region (world units)
# # # #         #                     small bottle patch ≠ large bottle patch
# # # #         # NOTE: xyz_n not obj_points — rotation invariant
# # # #         self.surface_tok = nn.Sequential(
# # # #             # dim + xyz_n(3) + cent_dir(3) + rel(1) + patch_sz(1)
# # # #             nn.Linear(dim + 8, dim),
# # # #             nn.SiLU(),
# # # #             nn.LayerNorm(dim),
# # # #         )

# # # #         # ---- scale token MLP ----
# # # #         # replaces orient token from original module
# # # #         # orient token used centroid_dir — unreliable because:
# # # #         #   centroid direction just points radially outward from center
# # # #         #   not informative about grasp orientation
# # # #         #   same for any convex object regardless of geometry
# # # #         # scale token instead encodes:
# # # #         #   mean eigenvalue features over relevant points [8]
# # # #         #     → "this object is mostly cylindrical"
# # # #         #     → "this object has large flat faces"
# # # #         #   object_extent [1]
# # # #         #     → absolute size in world units
# # # #         #     → small mug (8cm) vs large bottle (20cm)
# # # #         #     → diffusion model uses this to scale grasp width
# # # #         # both are rotation invariant and more informative
# # # #         # self.scale_tok = nn.Sequential(
# # # #         #     nn.Linear(9, dim),         # 8 mean eigval features + extent
# # # #         #     nn.SiLU(),
# # # #         #     nn.LayerNorm(dim),
# # # #         # )
# # # #         self.scale_tok = nn.Sequential(
# # # #             nn.Linear(9 + 3, dim),   # 8 eigval + extent + centroid xyz
# # # #             nn.SiLU(),
# # # #             nn.LayerNorm(dim),
# # # #         )
# # # #         # ---- global token MLP ----
# # # #         # relevance-weighted summary of the whole object
# # # #         # answers: what kind of object is this overall?
# # # #         # used by coarse UNet levels for approach strategy
# # # #         self.global_tok = nn.Sequential(
# # # #             nn.Linear(dim+3, dim),
# # # #             nn.SiLU(),
# # # #             nn.LayerNorm(dim),
# # # #         )

# # # #     # ------------------------------------------------------------------
# # # #     def _eigenvalue_features(self, xyz_n, k, N):
# # # #         """
# # # #         Compute 8 rotation-invariant eigenvalue features per point.

# # # #         For each point, fit an ellipsoid to its k nearest neighbors
# # # #         via covariance matrix. Eigenvalues of this matrix describe
# # # #         the shape of the local point distribution:

# # # #             flat face   : λ1 large, λ2 large, λ3 ≈ 0  → planarity high
# # # #             cylinder    : λ1 large, λ2 medium, λ3 small → linearity high
# # # #             edge        : λ1 large, λ2 small, λ3 small  → linearity high
# # # #                           (distinguished from cylinder by curvature)
# # # #             sphere/corner: λ1 ≈ λ2 ≈ λ3               → scattering high

# # # #         All features are rotation invariant: rotating the point cloud
# # # #         rotates the eigenvectors but NOT the eigenvalues.

# # # #         Args:
# # # #             xyz_n : [B, N, 3]  normalized point cloud
# # # #             k     : int        neighborhood size
# # # #             N     : int        number of points

# # # #         Returns:
# # # #             features  : [B, N, 8]
# # # #             knn_dists : [B, N, k]  used for boundary detection + patch size
# # # #         """
# # # #         B = xyz_n.shape[0]

# # # #         # pairwise distances
# # # #         D = torch.cdist(xyz_n, xyz_n)              # [B, N, N]
# # # #         k_safe = min(k, N - 1)
# # # #         topk_out = D.topk(k_safe + 1, largest=False)
# # # #         # [B, N, k]  exclude self
# # # #         knn_dists = topk_out[0][:, :, 1:]
# # # #         knn_idx = topk_out[1][:, :, 1:]                  # [B, N, k]

# # # #         # gather neighbor positions
# # # #         idx_exp = knn_idx.unsqueeze(-1).expand(-1, -1, -1, 3)
# # # #         nbr_xyz = torch.gather(
# # # #             xyz_n.unsqueeze(2).expand(-1, -1, N, -1),
# # # #             dim=2,
# # # #             index=idx_exp
# # # #         )                                                  # [B, N, k, 3]

# # # #         # vectors from each point to its neighbors
# # # #         d_vec = nbr_xyz - xyz_n.unsqueeze(2)           # [B, N, k, 3]

# # # #         # covariance matrix of local neighborhood
# # # #         # shape of this matrix encodes local geometry type
# # # #         cov = torch.einsum(
# # # #             'bnki,bnkj->bnij', d_vec, d_vec
# # # #         ) / k_safe                                         # [B, N, 3, 3]

# # # #         # eigenvalues of symmetric matrix
# # # #         # eigh: stable for symmetric, returns ascending order
# # # #         # clamp: numerical noise can give tiny negatives
# # # #         eigvals = torch.linalg.eigh(cov)[0].clamp(min=0)  # [B, N, 3] ascending

# # # #         # sort descending: l1 >= l2 >= l3
# # # #         l1 = eigvals[:, :, 2].clamp(min=1e-8)            # largest
# # # #         l2 = eigvals[:, :, 1].clamp(min=0)
# # # #         l3 = eigvals[:, :, 0].clamp(min=0)
# # # #         lsum = (l1 + l2 + l3).clamp(min=1e-8)

# # # #         # ---- 8 geometric features ----

# # # #         # planarity: (λ2 - λ3) / λ1
# # # #         # flat surface → neighbors spread in 2 directions, flat in 3rd
# # # #         # → λ2 large, λ3 ≈ 0 → planarity high
# # # #         # grasp relevance: palm grasp, suction, parallel jaw on face
# # # #         planarity = (l2 - l3) / l1

# # # #         # linearity: (λ1 - λ2) / λ1
# # # #         # cylinder/edge → neighbors spread mainly along one axis
# # # #         # → λ1 >> λ2 → linearity high
# # # #         # grasp relevance: wrap grasp, power grasp around handle
# # # #         linearity = (l1 - l2) / l1

# # # #         # scattering: λ3 / λ1
# # # #         # sphere or corner → neighbors spread equally in all directions
# # # #         # → λ1 ≈ λ3 → scattering high
# # # #         # grasp relevance: fingertip precision grasp
# # # #         scattering = l3 / l1

# # # #         # curvature: λ3 / (λ1 + λ2 + λ3)
# # # #         # local surface curvature magnitude
# # # #         # flat: curvature low, curved: curvature higher
# # # #         # distinguishes smooth cylinder from sharp edge
# # # #         # (both have high linearity, different curvature)
# # # #         curvature = l3 / lsum

# # # #         # omnivariance: (λ1 * λ2 * λ3)^(1/3) / λ1
# # # #         # geometric mean of spread, normalized
# # # #         # distinguishes scale: small dense cluster vs large sparse cluster
# # # #         omnivariance = (l1 * l2 * l3).clamp(min=1e-24).pow(1.0/3.0) / l1

# # # #         # anisotropy: (λ1 - λ3) / λ1
# # # #         # how directionally biased is the neighborhood?
# # # #         # isotropic: anisotropy ≈ 0
# # # #         # elongated: anisotropy ≈ 1
# # # #         # also useful as boundary detector:
# # # #         # boundary points have anisotropic neighborhoods
# # # #         # pulled toward visible surface
# # # #         anisotropy = (l1 - l3) / l1

# # # #         # mean neighbor distance: local point density
# # # #         # small → dense region (center, clearly visible)
# # # #         # large → sparse region (boundary, oblique surface)
# # # #         mean_nd = knn_dists.mean(dim=-1)               # [B, N]

# # # #         # std of neighbor distances: neighborhood consistency
# # # #         # low → uniform neighborhood (interior point)
# # # #         # high → mixed neighborhood (boundary point)
# # # #         # KEY boundary detector: boundary points have some neighbors
# # # #         # close (on visible surface) and some far (reaching around)
# # # #         std_nd = knn_dists.std(dim=-1)                # [B, N]

# # # #         features = torch.stack([
# # # #             planarity, linearity, scattering, curvature,
# # # #             omnivariance, anisotropy, mean_nd, std_nd
# # # #         ], dim=-1)                                          # [B, N, 8]

# # # #         return features, knn_dists

# # # #     # ------------------------------------------------------------------
# # # #     def forward(self, obj_points):
# # # #         """
# # # #         obj_points : [B, N, 3]  world frame

# # # #         returns:
# # # #             tokens      : [B, N+2, dim]
# # # #                 token 0       : global summary
# # # #                 token 1       : scale + geometry type token
# # # #                 tokens 2..N+1 : per-point surface tokens
# # # #             rel_weights : [B, N]
# # # #         """
# # # #         B, N, _ = obj_points.shape

# # # #         # ----------------------------------------------------------------
# # # #         # 1. Normalize
# # # #         #    centroid subtraction + max-norm scaling
# # # #         #    fixed camera → consistent partiality → mean centroid is stable
# # # #         #    xyz_n is used for ALL feature computation (not obj_points)
# # # #         #    this is what makes features rotation invariant
# # # #         # ----------------------------------------------------------------
# # # #         centroid = obj_points.mean(dim=1, keepdim=True)   # [B, 1, 3]
# # # #         xyz_c = obj_points - centroid                   # [B, N, 3]
# # # #         scale = xyz_c.norm(dim=-1).max(dim=1)[0]\
# # # #             .clamp(min=1e-8).view(B, 1, 1)     # [B, 1, 1]
# # # #         xyz_n = xyz_c / scale                          # [B, N, 3]  normalized

# # # #         # centroid direction: rough spatial hint per point
# # # #         # used in surface token to give WHERE signal
# # # #         cent_dir = F.normalize(xyz_n, dim=-1)             # [B, N, 3]

# # # #         # object extent in world units
# # # #         # critical for scale token: small object vs large object
# # # #         object_extent = scale.view(B, 1)                   # [B, 1]

# # # #         # ----------------------------------------------------------------
# # # #         # 2. Eigenvalue features at two scales
# # # #         #
# # # #         #    coarse (k_coarse=16): larger neighborhood
# # # #         #      captures part-level shape
# # # #         #      example: "the handle region is cylindrical"
# # # #         #               "the body region is flat-faced"
# # # #         #
# # # #         #    fine (k_fine=8): smaller neighborhood
# # # #         #      captures surface detail
# # # #         #      example: "this edge is sharp (high curvature)"
# # # #         #               "this cylinder is smooth (low curvature)"
# # # #         #
# # # #         #    together: 16 features per point
# # # #         #    the model sees both WHAT primitive type AND surface detail
# # # #         # ----------------------------------------------------------------
# # # #         feat_c, knn_dists_c = self._eigenvalue_features(
# # # #             xyz_n, self.k_coarse, N
# # # #         )                                                  # [B, N, 8]

# # # #         feat_f, knn_dists_f = self._eigenvalue_features(
# # # #             xyz_n, self.k_fine, N
# # # #         )                                                  # [B, N, 8]

# # # #         feat_in = torch.cat([feat_c, feat_f], dim=-1)     # [B, N, 16]
# # # #         h = self.feat_mlp(feat_in)                  # [B, N, dim]

# # # #         # ----------------------------------------------------------------
# # # #         # 3. Patch size in world units
# # # #         #
# # # #         #    mean_nd is in normalized space
# # # #         #    multiply by scale to get world units
# # # #         #    this tells the model: "this flat face is 3cm wide"
# # # #         #    vs "this flat face is 8cm wide" → different finger spread
# # # #         #
# # # #         #    example:
# # # #         #      small bottle: patch_size ≈ 0.003m, linearity=0.8
# # # #         #      large bottle: patch_size ≈ 0.006m, linearity=0.8
# # # #         #      same geometry, different size → different grasp width
# # # #         #      model sees the difference via patch_size
# # # #         # ----------------------------------------------------------------
# # # #         patch_size = (
# # # #             knn_dists_c.mean(dim=-1, keepdim=True) *
# # # #             scale.squeeze(-1).unsqueeze(-1)
# # # #         )                                                  # [B, N, 1]  world units

# # # #         # ----------------------------------------------------------------
# # # #         # 4. Grasp relevance with boundary penalty
# # # #         #
# # # #         #    relevance head: learns from demonstrations
# # # #         #      "which eigenvalue patterns correspond to grasped geometry?"
# # # #         #      after training on mugs+bottles+screwdrivers:
# # # #         #        high linearity → high relevance (handles get grasped)
# # # #         #        high planarity → medium relevance (faces sometimes grasped)
# # # #         #
# # # #         #    boundary penalty: std/mean ratio of neighbor distances
# # # #         #      interior point: consistent neighborhood → std/mean low → no penalty
# # # #         #      boundary point: mixed neighborhood → std/mean high → penalized
# # # #         #      prevents corrupted boundary tokens from dominating attention
# # # #         #
# # # #         #    result: attention focuses on reliable interior geometry
# # # #         # ----------------------------------------------------------------
# # # #         mean_nd_c = knn_dists_c.mean(dim=-1)        # [B, N]
# # # #         std_nd_c = knn_dists_c.std(dim=-1)         # [B, N]
# # # #         boundary_penalty = -(std_nd_c / (mean_nd_c + 1e-8)).clamp(0, 3)

# # # #         raw_rel = self.relevance(h).squeeze(-1)          # [B, N]
# # # #         rel = torch.softmax(
# # # #             raw_rel + boundary_penalty, dim=1
# # # #         )                                                  # [B, N]

# # # #         # ----------------------------------------------------------------
# # # #         # 5. Surface tokens
# # # #         #
# # # #         #    each token encodes everything about one point:
# # # #         #      h         : what geometry type (eigenvalue features → MLP)
# # # #         #      xyz_n     : where on the normalized object
# # # #         #      cent_dir  : direction from centroid (spatial hint)
# # # #         #      rel       : how relevant for grasping
# # # #         #      patch_size: how big is the local graspable region
# # # #         #
# # # #         #    IMPORTANT: xyz_n not obj_points
# # # #         #      obj_points contains world coordinates
# # # #         #      world coordinates change with object position → not invariant
# # # #         #      xyz_n is centered and normalized → position invariant
# # # #         #      rotation invariance comes from eigenvalue features
# # # #         # ----------------------------------------------------------------
# # # #         # surf_in  = torch.cat([
# # # #         #     h,                                             # [B, N, dim]
# # # #         #     xyz_n,                                         # [B, N, 3]
# # # #         #     cent_dir,                                      # [B, N, 3]
# # # #         #     rel.unsqueeze(-1),                             # [B, N, 1]
# # # #         #     patch_size,                                    # [B, N, 1]
# # # #         # ], dim=-1)                                         # [B, N, dim+8]
# # # #         surf_in = torch.cat([
# # # #             h,
# # # #             obj_points,   # ✅ world xyz — tells diffusion model WHERE the object is
# # # #             cent_dir,
# # # #             rel.unsqueeze(-1),
# # # #             patch_size,
# # # #         ], dim=-1)
# # # #         surf_tok = self.surface_tok(surf_in)               # [B, N, dim]
# # # #         # surf_in = torch.cat([
# # # #         #     h,
# # # #         #     xyz_n,              # normalized, no absolute position
# # # #         #     cent_dir,
# # # #         #     rel.unsqueeze(-1),
# # # #         #     patch_size,
# # # #         # ], dim=-1)
# # # #         # surf_tok = self.surface_tok(surf_in)
# # # #         # weight by relevance
# # # #         surf_tok = surf_tok * (1 + rel.unsqueeze(-1))

# # # #         # ----------------------------------------------------------------
# # # #         # 6. Global token
# # # #         #
# # # #         #    relevance-weighted mean over all points
# # # #         #    answers: what kind of object is this overall?
# # # #         #    used by coarse UNet levels for approach strategy
# # # #         #    example: "this is mostly a cylindrical object"
# # # #         #             → coarse approach from side, not top
# # # #         # ----------------------------------------------------------------
# # # #         global_tok = self.global_tok(
# # # #             (h * rel.unsqueeze(-1)).sum(dim=1, keepdim=True)
# # # #         )                                                  # [B, 1, dim]
# # # #         # global_feat = (h * rel.unsqueeze(-1)).sum(dim=1)      # [B, dim]
# # # #         # global_tok = self.global_tok(
# # # #         #     torch.cat([global_feat, centroid.squeeze(1)], dim=-1)  # [B, dim+3]
# # # #         # ).unsqueeze(1)                                             # [B, 1, dim]
# # # #         # ----------------------------------------------------------------
# # # #         # 7. Scale token
# # # #         #
# # # #         #    encodes TWO things the original orient token missed:
# # # #         #
# # # #         #    a) dominant geometric character of the object
# # # #         #       mean of coarse eigenvalue features weighted by relevance
# # # #         #       "mostly cylindrical" vs "mostly flat-faced" vs "mixed"
# # # #         #       rotation invariant — eigenvalues don't change with rotation
# # # #         #
# # # #         #    b) absolute object extent in world units
# # # #         #       small mug (8cm) vs large bottle (20cm)
# # # #         #       diffusion model uses this to scale grasp appropriately
# # # #         #
# # # #         #    example:
# # # #         #      training: small screwdriver, linearity=0.85, extent=0.12m
# # # #         #        → model learns: cylindrical at this scale → power grasp 3cm wide
# # # #         #      test: large wrench handle, linearity=0.82, extent=0.25m
# # # #         #        → model sees: same geometry type, bigger object
# # # #         #        → correctly generates wider power grasp
# # # #         # ----------------------------------------------------------------
# # # #         mean_geom = (feat_c * rel.unsqueeze(-1)).sum(dim=1)   # [B, 8]
# # # #         scale_tok = self.scale_tok(
# # # #             torch.cat([mean_geom, object_extent], dim=-1)     # [B, 9]
# # # #         ).unsqueeze(1)                                        # [B, 1, dim]
# # # #         # scale_tok = self.scale_tok(
# # # #         #     torch.cat([mean_geom, object_extent,
# # # #         #               centroid.squeeze(1)], dim=-1)  # [B, 12]
# # # #         # ).unsqueeze(1)
# # # #         # ----------------------------------------------------------------
# # # #         # 8. Stack tokens
# # # #         #
# # # #         #    layout matches original: [global | special | surface x N]
# # # #         #    UNet cross-attention sees all N+2 tokens simultaneously
# # # #         #    different UNet levels learn to attend to different tokens:
# # # #         #      coarse levels: attend to global + scale tokens
# # # #         #      fine levels: attend to specific surface tokens
# # # #         # ----------------------------------------------------------------
# # # #         tokens = torch.cat([
# # # #             global_tok,   # [B, 1, dim]   object-level summary
# # # #             scale_tok,    # [B, 1, dim]   geometry type + absolute size
# # # #             surf_tok,     # [B, N, dim]   per-point local geometry
# # # #         ], dim=1)                                          # [B, N+2, dim]

# # # #         return tokens, rel

# # # # class ObjectConditioningModule(nn.Module):
# # # #     """
# # # #     Eigenvalue-based object conditioning for partial point clouds.

# # # #     Changes from previous version:
# # # #         1. Chunked knn for 1000-point clouds — avoids [B, 1000, 1000] full
# # # #            distance matrix. Processes points in chunks to stay memory-safe.
# # # #         2. Centroid only in global_tok — removed from scale_tok. Was causing
# # # #            redundant gradient paths between the two special tokens.
# # # #         3. Boundary penalty is now multiplicative not additive — prevents
# # # #            learned relevance from drowning out the penalty late in training.
# # # #         4. Removed (1 + rel) scaling on surf_tok — rel is already L1
# # # #            normalized so this was double-weighting high-relevance points.

# # # #     Interface (unchanged):
# # # #         obj_points  : [B, N, 3]
# # # #         tokens      : [B, N+2, dim]   for UNet cross-attention
# # # #         rel_weights : [B, N]          for p_losses supervision
# # # #     """

# # # #     def __init__(self, dim=64, k_coarse=16, k_fine=8, chunk_size=256):
# # # #         super().__init__()
# # # #         self.k_coarse = k_coarse
# # # #         self.k_fine = k_fine
# # # #         self.dim = dim
# # # #         self.chunk_size = chunk_size  # how many points to process at once in knn

# # # #         # ---- feature MLP ----
# # # #         # 8 coarse eigenvalue features + 8 fine eigenvalue features = 16
# # # #         self.feat_mlp = nn.Sequential(
# # # #             nn.Linear(16, dim),
# # # #             nn.SiLU(),
# # # #             nn.Linear(dim, dim),
# # # #             nn.LayerNorm(dim),
# # # #         )

# # # #         # ---- grasp relevance ----
# # # #         self.relevance = nn.Sequential(
# # # #             nn.Linear(dim, 32),
# # # #             nn.SiLU(),
# # # #             nn.Linear(32, 1),
# # # #         )

# # # #         # ---- surface token MLP ----
# # # #         # h[dim] + xyz_n[3] + cent_dir[3] + rel[1] + patch_sz[1] = dim+8
# # # #         # uses xyz_n not obj_points — no absolute world position here
# # # #         # world position flows through global_tok only (single clean path)
# # # #         self.surface_tok = nn.Sequential(
# # # #             nn.Linear(dim + 8, dim),
# # # #             nn.SiLU(),
# # # #             nn.LayerNorm(dim),
# # # #         )

# # # #         # ---- scale token MLP ----
# # # #         # 8 mean eigval features + 1 object extent = 9
# # # #         # NO centroid here — centroid lives in global_tok only
# # # #         self.scale_tok = nn.Sequential(
# # # #             nn.Linear(9, dim),
# # # #             nn.SiLU(),
# # # #             nn.LayerNorm(dim),
# # # #         )

# # # #         # ---- global token MLP ----
# # # #         # dim weighted geometry summary + 3 centroid xyz = dim+3
# # # #         # this is the ONLY place world position enters the tokens
# # # #         self.global_tok = nn.Sequential(
# # # #             nn.Linear(dim + 3, dim),
# # # #             nn.SiLU(),
# # # #             nn.LayerNorm(dim),
# # # #         )

# # # #     # ------------------------------------------------------------------
# # # #     def _chunked_knn(self, xyz_n, k, N):
# # # #         """
# # # #         Compute knn distances and indices without building the full [B,N,N]
# # # #         distance matrix.

# # # #         For N=1000 the full matrix is [B, 1000, 1000] = 4MB per item.
# # # #         With chunk_size=256 the peak is [B, 256, 1000] = 1MB per item.

# # # #         Args:
# # # #             xyz_n : [B, N, 3]
# # # #             k     : int  number of neighbors (excluding self)
# # # #             N     : int  total number of points

# # # #         Returns:
# # # #             knn_dists : [B, N, k]
# # # #             knn_idx   : [B, N, k]
# # # #         """
# # # #         B = xyz_n.shape[0]
# # # #         k_safe = min(k, N - 1)

# # # #         all_dists = []
# # # #         all_idx = []

# # # #         for start in range(0, N, self.chunk_size):
# # # #             end = min(start + self.chunk_size, N)
# # # #             chunk = xyz_n[:, start:end, :]           # [B, chunk, 3]

# # # #             # distances from this chunk to ALL points
# # # #             # [B, chunk, N] — much smaller than [B, N, N]
# # # #             D_chunk = torch.cdist(chunk, xyz_n)

# # # #             # set self-distance to large value so topk skips self
# # # #             for i in range(start, end):
# # # #                 D_chunk[:, i - start, i] = 1e9

# # # #             topk = D_chunk.topk(k_safe, largest=False)
# # # #             all_dists.append(topk[0])                  # [B, chunk, k]
# # # #             all_idx.append(topk[1])                    # [B, chunk, k]

# # # #         knn_dists = torch.cat(all_dists, dim=1)        # [B, N, k]
# # # #         knn_idx = torch.cat(all_idx,   dim=1)        # [B, N, k]

# # # #         return knn_dists, knn_idx

# # # #     # ------------------------------------------------------------------
# # # #     def _eigenvalue_features(self, xyz_n, k, N):
# # # #         """
# # # #         Compute 8 rotation-invariant eigenvalue features per point.

# # # #         Uses chunked knn so memory stays bounded at 1000 points.

# # # #         Args:
# # # #             xyz_n : [B, N, 3]
# # # #             k     : int
# # # #             N     : int

# # # #         Returns:
# # # #             features  : [B, N, 8]
# # # #             knn_dists : [B, N, k]
# # # #         """
# # # #         B = xyz_n.shape[0]

# # # #         knn_dists, knn_idx = self._chunked_knn(xyz_n, k, N)
# # # #         k_safe = knn_dists.shape[-1]

# # # #         # gather neighbor positions
# # # #         idx_exp = knn_idx.unsqueeze(-1).expand(-1, -1, -1, 3)
# # # #         nbr_xyz = torch.gather(
# # # #             xyz_n.unsqueeze(2).expand(-1, -1, N, -1),
# # # #             dim=2,
# # # #             index=idx_exp,
# # # #         )                                              # [B, N, k, 3]

# # # #         # vectors from each point to its neighbors
# # # #         d_vec = nbr_xyz - xyz_n.unsqueeze(2)          # [B, N, k, 3]

# # # #         # covariance matrix of local neighborhood
# # # #         cov = torch.einsum(
# # # #             'bnki,bnkj->bnij', d_vec, d_vec
# # # #         ) / k_safe                                     # [B, N, 3, 3]

# # # #         # eigenvalues — eigh returns ascending order, stable for symmetric
# # # #         eigvals = torch.linalg.eigh(cov)[0].clamp(min=0)   # [B, N, 3]

# # # #         l1 = eigvals[:, :, 2].clamp(min=1e-8)       # largest
# # # #         l2 = eigvals[:, :, 1].clamp(min=0)
# # # #         l3 = eigvals[:, :, 0].clamp(min=0)
# # # #         lsum = (l1 + l2 + l3).clamp(min=1e-8)

# # # #         planarity = (l2 - l3) / l1
# # # #         linearity = (l1 - l2) / l1
# # # #         scattering = l3 / l1
# # # #         curvature = l3 / lsum
# # # #         omnivariance = (l1 * l2 * l3).clamp(min=1e-24).pow(1.0 / 3.0) / l1
# # # #         anisotropy = (l1 - l3) / l1
# # # #         mean_nd = knn_dists.mean(dim=-1)          # [B, N]
# # # #         std_nd = knn_dists.std(dim=-1)           # [B, N]

# # # #         features = torch.stack([
# # # #             planarity, linearity, scattering, curvature,
# # # #             omnivariance, anisotropy, mean_nd, std_nd,
# # # #         ], dim=-1)                                     # [B, N, 8]

# # # #         return features, knn_dists

# # # #     # ------------------------------------------------------------------
# # # #     def forward(self, obj_points):
# # # #         """
# # # #         obj_points : [B, N, 3]  world frame

# # # #         returns:
# # # #             tokens      : [B, N+2, dim]
# # # #                 token 0       : global summary + world position
# # # #                 token 1       : scale + geometry type (no position)
# # # #                 tokens 2..N+1 : per-point surface tokens (no world position)
# # # #             rel_weights : [B, N]
# # # #         """
# # # #         B, N, _ = obj_points.shape

# # # #         # ----------------------------------------------------------------
# # # #         # 1. Normalize
# # # #         # ----------------------------------------------------------------
# # # #         centroid = obj_points.mean(dim=1, keepdim=True)    # [B, 1, 3]
# # # #         xyz_c = obj_points - centroid                   # [B, N, 3]
# # # #         scale = xyz_c.norm(dim=-1).max(dim=1)[0] \
# # # #             .clamp(min=1e-8).view(B, 1, 1)      # [B, 1, 1]
# # # #         xyz_n = xyz_c / scale                           # [B, N, 3]

# # # #         cent_dir = F.normalize(xyz_n, dim=-1)          # [B, N, 3]
# # # #         object_extent = scale.view(B, 1)                   # [B, 1]

# # # #         # ----------------------------------------------------------------
# # # #         # 2. Eigenvalue features at two scales (chunked knn)
# # # #         # ----------------------------------------------------------------
# # # #         feat_c, knn_dists_c = self._eigenvalue_features(
# # # #             xyz_n, self.k_coarse, N)
# # # #         feat_f, _ = self._eigenvalue_features(xyz_n, self.k_fine,   N)

# # # #         feat_in = torch.cat([feat_c, feat_f], dim=-1)      # [B, N, 16]
# # # #         h = self.feat_mlp(feat_in)                   # [B, N, dim]

# # # #         # ----------------------------------------------------------------
# # # #         # 3. Patch size in world units
# # # #         # ----------------------------------------------------------------
# # # #         patch_size = (
# # # #             knn_dists_c.mean(dim=-1, keepdim=True) *
# # # #             scale.squeeze(-1).unsqueeze(-1)
# # # #         )                                                  # [B, N, 1]

# # # #         # ----------------------------------------------------------------
# # # #         # 4. Grasp relevance — multiplicative boundary penalty
# # # #         #
# # # #         #    OLD (additive): softmax(raw_rel + penalty)
# # # #         #      problem: late training raw_rel grows large (e.g. 8.0),
# # # #         #      penalty is small (e.g. -0.4) → penalty completely ignored
# # # #         #
# # # #         #    NEW (multiplicative): sigmoid(raw_rel) * 1/(1 + boundary_w)
# # # #         #      boundary_w is always a multiplier regardless of raw_rel size
# # # #         #      a boundary point with boundary_w=2.0 always gets weight /3
# # # #         #      cannot escape the penalty no matter how confident the network
# # # #         # ----------------------------------------------------------------
# # # #         mean_nd_c = knn_dists_c.mean(dim=-1)              # [B, N]
# # # #         std_nd_c = knn_dists_c.std(dim=-1)               # [B, N]

# # # #         raw_rel = self.relevance(h).squeeze(-1)         # [B, N]
# # # #         boundary_w = (std_nd_c / (mean_nd_c + 1e-8)).clamp(0, 2)
# # # #         rel = torch.sigmoid(raw_rel) * (1.0 / (1.0 + boundary_w))
# # # #         rel = rel / rel.sum(dim=1, keepdim=True).clamp(min=1e-8)

# # # #         # ----------------------------------------------------------------
# # # #         # 5. Surface tokens — xyz_n only, no world position
# # # #         #
# # # #         #    world position is NOT here — it lives in global_tok only
# # # #         #    this avoids N redundant position gradient paths fighting
# # # #         #    each other near convergence
# # # #         # ----------------------------------------------------------------
# # # #         surf_in = torch.cat([
# # # #             h,                    # [B, N, dim]  geometry fingerprint
# # # #             xyz_n,                # [B, N, 3]    where on normalized object
# # # #             cent_dir,             # [B, N, 3]    direction from centroid
# # # #             rel.unsqueeze(-1),    # [B, N, 1]    relevance
# # # #             patch_size,           # [B, N, 1]    local region size
# # # #         ], dim=-1)                                         # [B, N, dim+8]
# # # #         surf_tok = self.surface_tok(surf_in)               # [B, N, dim]
# # # #         # no (1 + rel) scaling here — rel is already L1 normalized
# # # #         # double-weighting would just amplify high-relevance noise

# # # #         # ----------------------------------------------------------------
# # # #         # 6. Global token — ONLY place world position enters tokens
# # # #         #
# # # #         #    centroid xyz gives the diffusion model WHERE the object is
# # # #         #    single clean gradient path, not N copies
# # # #         #    cross-attention combines this with surface tokens naturally
# # # #         # ----------------------------------------------------------------
# # # #         global_feat = (h * rel.unsqueeze(-1)).sum(dim=1)  # [B, dim]
# # # #         global_tok = self.global_tok(
# # # #             torch.cat([global_feat, centroid.squeeze(1)], dim=-1)
# # # #         ).unsqueeze(1)                                     # [B, 1, dim]

# # # #         # ----------------------------------------------------------------
# # # #         # 7. Scale token — geometry type + object size, NO position
# # # #         #
# # # #         #    centroid removed from here — was redundant with global_tok
# # # #         #    and created a second gradient path for the same information
# # # #         # ----------------------------------------------------------------
# # # #         mean_geom = (feat_c * rel.unsqueeze(-1)).sum(dim=1)   # [B, 8]
# # # #         scale_tok = self.scale_tok(
# # # #             torch.cat([mean_geom, object_extent], dim=-1)     # [B, 9]
# # # #         ).unsqueeze(1)                                         # [B, 1, dim]

# # # #         # ----------------------------------------------------------------
# # # #         # 8. Stack tokens
# # # #         # ----------------------------------------------------------------
# # # #         tokens = torch.cat([
# # # #             global_tok,    # [B, 1, dim]  object summary + world position
# # # #             scale_tok,     # [B, 1, dim]  geometry type + size only
# # # #             surf_tok,      # [B, N, dim]  per-point geometry
# # # #         ], dim=1)                                          # [B, N+2, dim]

# # # #         return tokens, rel
# # # import torch
# # # import torch.nn as nn
# # # import torch.nn.functional as F


# # # class ObjectConditioningModule(nn.Module):
# # #     """
# # #     Eigenvalue-based object conditioning for partial point clouds.

# # #     Design:
# # #     - Fixed camera, consistent partiality: simple mean centroid is fine
# # #     - Novel objects: rotation-invariant eigenvalue features
# # #     - Scale variation: absolute patch size + object extent in scale token
# # #     - Partial cloud boundaries: downweighted via std/mean neighborhood ratio
# # #     - No normal estimation: avoids sign ambiguity on partial clouds

# # #     Interface (identical to original):
# # #         obj_points  : [B, N, 3]
# # #         tokens      : [B, N+2, dim]   for UNet cross-attention
# # #         rel_weights : [B, N]          for p_losses supervision
# # #     """

# # #     def __init__(self, dim=64, k_coarse=16, k_fine=8):
# # #         super().__init__()
# # #         self.k_coarse = k_coarse
# # #         self.k_fine   = k_fine
# # #         self.dim      = dim

# # #         # ---- feature MLP ----
# # #         # input: 8 coarse eigenvalue features + 8 fine eigenvalue features
# # #         # coarse (k=16): captures part-level shape
# # #         #   e.g. "this neighborhood is cylindrical at the handle scale"
# # #         # fine (k=8): captures surface detail
# # #         #   e.g. "this point is on a sharp edge vs smooth curve"
# # #         # together: model sees both what the primitive is AND its detail
# # #         self.feat_mlp = nn.Sequential(
# # #             nn.Linear(16, dim),
# # #             nn.SiLU(),
# # #             nn.Linear(dim, dim),
# # #             nn.LayerNorm(dim),
# # #         )

# # #         # ---- grasp relevance ----
# # #         # learns from demonstrations: which geometry gets grasped?
# # #         # after training: high planarity → high relevance on flat-face objects
# # #         #                 high linearity → high relevance on cylindrical objects
# # #         # boundary penalty applied at inference: partial cloud edges suppressed
# # #         self.relevance = nn.Sequential(
# # #             nn.Linear(dim, 32),
# # #             nn.SiLU(),
# # #             nn.Linear(32, 1),
# # #         )

# # #         # ---- surface token MLP ----
# # #         # combines:
# # #         #   h        [dim]  : what geometry type is at this point
# # #         #   xyz_n    [3]    : where on the normalized object (NOT world xyz)
# # #         #   cent_dir [3]    : direction from centroid — rough spatial hint
# # #         #   rel      [1]    : how relevant is this point for grasping
# # #         #   patch_sz [1]    : absolute size of local region (world units)
# # #         #                     small bottle patch ≠ large bottle patch
# # #         # NOTE: xyz_n not obj_points — rotation invariant
# # #         self.surface_tok = nn.Sequential(
# # #             nn.Linear(dim + 8, dim),   # dim + xyz_n(3) + cent_dir(3) + rel(1) + patch_sz(1)
# # #             nn.SiLU(),
# # #             nn.LayerNorm(dim),
# # #         )

# # #         # ---- scale token MLP ----
# # #         # replaces orient token from original module
# # #         # orient token used centroid_dir — unreliable because:
# # #         #   centroid direction just points radially outward from center
# # #         #   not informative about grasp orientation
# # #         #   same for any convex object regardless of geometry
# # #         # scale token instead encodes:
# # #         #   mean eigenvalue features over relevant points [8]
# # #         #     → "this object is mostly cylindrical"
# # #         #     → "this object has large flat faces"
# # #         #   object_extent [1]
# # #         #     → absolute size in world units
# # #         #     → small mug (8cm) vs large bottle (20cm)
# # #         #     → diffusion model uses this to scale grasp width
# # #         # both are rotation invariant and more informative
# # #         self.scale_tok = nn.Sequential(
# # #             nn.Linear(9, dim),         # 8 mean eigval features + extent
# # #             nn.SiLU(),
# # #             nn.LayerNorm(dim),
# # #         )

# # #         # ---- global token MLP ----
# # #         # relevance-weighted summary of the whole object
# # #         # answers: what kind of object is this overall?
# # #         # used by coarse UNet levels for approach strategy
# # #         self.global_tok = nn.Sequential(
# # #             nn.Linear(dim, dim),
# # #             nn.SiLU(),
# # #             nn.LayerNorm(dim),
# # #         )

# # #     # ------------------------------------------------------------------
# # #     def _eigenvalue_features(self, xyz_n, k, N):
# # #         """
# # #         Compute 8 rotation-invariant eigenvalue features per point.

# # #         For each point, fit an ellipsoid to its k nearest neighbors
# # #         via covariance matrix. Eigenvalues of this matrix describe
# # #         the shape of the local point distribution:

# # #             flat face   : λ1 large, λ2 large, λ3 ≈ 0  → planarity high
# # #             cylinder    : λ1 large, λ2 medium, λ3 small → linearity high
# # #             edge        : λ1 large, λ2 small, λ3 small  → linearity high
# # #                           (distinguished from cylinder by curvature)
# # #             sphere/corner: λ1 ≈ λ2 ≈ λ3               → scattering high

# # #         All features are rotation invariant: rotating the point cloud
# # #         rotates the eigenvectors but NOT the eigenvalues.

# # #         Args:
# # #             xyz_n : [B, N, 3]  normalized point cloud
# # #             k     : int        neighborhood size
# # #             N     : int        number of points

# # #         Returns:
# # #             features  : [B, N, 8]
# # #             knn_dists : [B, N, k]  used for boundary detection + patch size
# # #         """
# # #         B = xyz_n.shape[0]

# # #         # pairwise distances
# # #         D         = torch.cdist(xyz_n, xyz_n)              # [B, N, N]
# # #         k_safe    = min(k, N - 1)
# # #         topk_out  = D.topk(k_safe + 1, largest=False)
# # #         knn_dists = topk_out[0][:, :, 1:]                  # [B, N, k]  exclude self
# # #         knn_idx   = topk_out[1][:, :, 1:]                  # [B, N, k]

# # #         # gather neighbor positions
# # #         idx_exp   = knn_idx.unsqueeze(-1).expand(-1, -1, -1, 3)
# # #         nbr_xyz   = torch.gather(
# # #             xyz_n.unsqueeze(2).expand(-1, -1, N, -1),
# # #             dim=2,
# # #             index=idx_exp
# # #         )                                                  # [B, N, k, 3]

# # #         # vectors from each point to its neighbors
# # #         d_vec     = nbr_xyz - xyz_n.unsqueeze(2)           # [B, N, k, 3]

# # #         # covariance matrix of local neighborhood
# # #         # shape of this matrix encodes local geometry type
# # #         cov       = torch.einsum(
# # #             'bnki,bnkj->bnij', d_vec, d_vec
# # #         ) / k_safe                                         # [B, N, 3, 3]

# # #         # eigenvalues of symmetric matrix
# # #         # eigh: stable for symmetric, returns ascending order
# # #         # clamp: numerical noise can give tiny negatives
# # #         eigvals   = torch.linalg.eigh(cov)[0].clamp(min=0) # [B, N, 3] ascending

# # #         # sort descending: l1 >= l2 >= l3
# # #         l1   = eigvals[:, :, 2].clamp(min=1e-8)            # largest
# # #         l2   = eigvals[:, :, 1].clamp(min=0)
# # #         l3   = eigvals[:, :, 0].clamp(min=0)
# # #         lsum = (l1 + l2 + l3).clamp(min=1e-8)

# # #         # ---- 8 geometric features ----

# # #         # planarity: (λ2 - λ3) / λ1
# # #         # flat surface → neighbors spread in 2 directions, flat in 3rd
# # #         # → λ2 large, λ3 ≈ 0 → planarity high
# # #         # grasp relevance: palm grasp, suction, parallel jaw on face
# # #         planarity    = (l2 - l3) / l1

# # #         # linearity: (λ1 - λ2) / λ1
# # #         # cylinder/edge → neighbors spread mainly along one axis
# # #         # → λ1 >> λ2 → linearity high
# # #         # grasp relevance: wrap grasp, power grasp around handle
# # #         linearity    = (l1 - l2) / l1

# # #         # scattering: λ3 / λ1
# # #         # sphere or corner → neighbors spread equally in all directions
# # #         # → λ1 ≈ λ3 → scattering high
# # #         # grasp relevance: fingertip precision grasp
# # #         scattering   = l3 / l1

# # #         # curvature: λ3 / (λ1 + λ2 + λ3)
# # #         # local surface curvature magnitude
# # #         # flat: curvature low, curved: curvature higher
# # #         # distinguishes smooth cylinder from sharp edge
# # #         # (both have high linearity, different curvature)
# # #         curvature    = l3 / lsum

# # #         # omnivariance: (λ1 * λ2 * λ3)^(1/3) / λ1
# # #         # geometric mean of spread, normalized
# # #         # distinguishes scale: small dense cluster vs large sparse cluster
# # #         omnivariance = (l1 * l2 * l3).clamp(min=1e-24).pow(1.0/3.0) / l1

# # #         # anisotropy: (λ1 - λ3) / λ1
# # #         # how directionally biased is the neighborhood?
# # #         # isotropic: anisotropy ≈ 0
# # #         # elongated: anisotropy ≈ 1
# # #         # also useful as boundary detector:
# # #         # boundary points have anisotropic neighborhoods
# # #         # pulled toward visible surface
# # #         anisotropy   = (l1 - l3) / l1

# # #         # mean neighbor distance: local point density
# # #         # small → dense region (center, clearly visible)
# # #         # large → sparse region (boundary, oblique surface)
# # #         mean_nd      = knn_dists.mean(dim=-1)               # [B, N]

# # #         # std of neighbor distances: neighborhood consistency
# # #         # low → uniform neighborhood (interior point)
# # #         # high → mixed neighborhood (boundary point)
# # #         # KEY boundary detector: boundary points have some neighbors
# # #         # close (on visible surface) and some far (reaching around)
# # #         std_nd       = knn_dists.std(dim=-1)                # [B, N]

# # #         features = torch.stack([
# # #             planarity, linearity, scattering, curvature,
# # #             omnivariance, anisotropy, mean_nd, std_nd
# # #         ], dim=-1)                                          # [B, N, 8]

# # #         return features, knn_dists

# # #     # ------------------------------------------------------------------
# # #     def forward(self, obj_points):
# # #         """
# # #         obj_points : [B, N, 3]  world frame

# # #         returns:
# # #             tokens      : [B, N+2, dim]
# # #                 token 0       : global summary
# # #                 token 1       : scale + geometry type token
# # #                 tokens 2..N+1 : per-point surface tokens
# # #             rel_weights : [B, N]
# # #         """
# # #         B, N, _ = obj_points.shape

# # #         # ----------------------------------------------------------------
# # #         # 1. Normalize
# # #         #    centroid subtraction + max-norm scaling
# # #         #    fixed camera → consistent partiality → mean centroid is stable
# # #         #    xyz_n is used for ALL feature computation (not obj_points)
# # #         #    this is what makes features rotation invariant
# # #         # ----------------------------------------------------------------
# # #         centroid  = obj_points.mean(dim=1, keepdim=True)   # [B, 1, 3]
# # #         xyz_c     = obj_points - centroid                   # [B, N, 3]
# # #         scale     = xyz_c.norm(dim=-1).max(dim=1)[0]\
# # #                         .clamp(min=1e-8).view(B, 1, 1)     # [B, 1, 1]
# # #         xyz_n     = xyz_c / scale                          # [B, N, 3]  normalized

# # #         # centroid direction: rough spatial hint per point
# # #         # used in surface token to give WHERE signal
# # #         cent_dir  = F.normalize(xyz_n, dim=-1)             # [B, N, 3]

# # #         # object extent in world units
# # #         # critical for scale token: small object vs large object
# # #         object_extent = scale.view(B, 1)                   # [B, 1]

# # #         # ----------------------------------------------------------------
# # #         # 2. Eigenvalue features at two scales
# # #         #
# # #         #    coarse (k_coarse=16): larger neighborhood
# # #         #      captures part-level shape
# # #         #      example: "the handle region is cylindrical"
# # #         #               "the body region is flat-faced"
# # #         #
# # #         #    fine (k_fine=8): smaller neighborhood
# # #         #      captures surface detail
# # #         #      example: "this edge is sharp (high curvature)"
# # #         #               "this cylinder is smooth (low curvature)"
# # #         #
# # #         #    together: 16 features per point
# # #         #    the model sees both WHAT primitive type AND surface detail
# # #         # ----------------------------------------------------------------
# # #         feat_c, knn_dists_c = self._eigenvalue_features(
# # #             xyz_n, self.k_coarse, N
# # #         )                                                  # [B, N, 8]

# # #         feat_f, knn_dists_f = self._eigenvalue_features(
# # #             xyz_n, self.k_fine, N
# # #         )                                                  # [B, N, 8]

# # #         feat_in = torch.cat([feat_c, feat_f], dim=-1)     # [B, N, 16]
# # #         h       = self.feat_mlp(feat_in)                  # [B, N, dim]

# # #         # ----------------------------------------------------------------
# # #         # 3. Patch size in world units
# # #         #
# # #         #    mean_nd is in normalized space
# # #         #    multiply by scale to get world units
# # #         #    this tells the model: "this flat face is 3cm wide"
# # #         #    vs "this flat face is 8cm wide" → different finger spread
# # #         #
# # #         #    example:
# # #         #      small bottle: patch_size ≈ 0.003m, linearity=0.8
# # #         #      large bottle: patch_size ≈ 0.006m, linearity=0.8
# # #         #      same geometry, different size → different grasp width
# # #         #      model sees the difference via patch_size
# # #         # ----------------------------------------------------------------
# # #         patch_size = (
# # #             knn_dists_c.mean(dim=-1, keepdim=True) * scale.squeeze(-1).unsqueeze(-1)
# # #         )                                                  # [B, N, 1]  world units

# # #         # ----------------------------------------------------------------
# # #         # 4. Grasp relevance with boundary penalty
# # #         #
# # #         #    relevance head: learns from demonstrations
# # #         #      "which eigenvalue patterns correspond to grasped geometry?"
# # #         #      after training on mugs+bottles+screwdrivers:
# # #         #        high linearity → high relevance (handles get grasped)
# # #         #        high planarity → medium relevance (faces sometimes grasped)
# # #         #
# # #         #    boundary penalty: std/mean ratio of neighbor distances
# # #         #      interior point: consistent neighborhood → std/mean low → no penalty
# # #         #      boundary point: mixed neighborhood → std/mean high → penalized
# # #         #      prevents corrupted boundary tokens from dominating attention
# # #         #
# # #         #    result: attention focuses on reliable interior geometry
# # #         # ----------------------------------------------------------------
# # #         mean_nd_c        = knn_dists_c.mean(dim=-1)        # [B, N]
# # #         std_nd_c         = knn_dists_c.std(dim=-1)         # [B, N]
# # #         boundary_penalty = -(std_nd_c / (mean_nd_c + 1e-8)).clamp(0, 3)

# # #         raw_rel   = self.relevance(h).squeeze(-1)          # [B, N]
# # #         rel       = torch.softmax(
# # #             raw_rel + boundary_penalty, dim=1
# # #         )                                                  # [B, N]

# # #         # ----------------------------------------------------------------
# # #         # 5. Surface tokens
# # #         #
# # #         #    each token encodes everything about one point:
# # #         #      h         : what geometry type (eigenvalue features → MLP)
# # #         #      xyz_n     : where on the normalized object
# # #         #      cent_dir  : direction from centroid (spatial hint)
# # #         #      rel       : how relevant for grasping
# # #         #      patch_size: how big is the local graspable region
# # #         #
# # #         #    IMPORTANT: xyz_n not obj_points
# # #         #      obj_points contains world coordinates
# # #         #      world coordinates change with object position → not invariant
# # #         #      xyz_n is centered and normalized → position invariant
# # #         #      rotation invariance comes from eigenvalue features
# # #         # ----------------------------------------------------------------
# # #         surf_in  = torch.cat([
# # #             h,                                             # [B, N, dim]
# # #             xyz_n,                                         # [B, N, 3]
# # #             cent_dir,                                      # [B, N, 3]
# # #             rel.unsqueeze(-1),                             # [B, N, 1]
# # #             patch_size,                                    # [B, N, 1]
# # #         ], dim=-1)                                         # [B, N, dim+8]

# # #         surf_tok = self.surface_tok(surf_in)               # [B, N, dim]
# # #         surf_tok = surf_tok * (1 + rel.unsqueeze(-1))      # weight by relevance

# # #         # ----------------------------------------------------------------
# # #         # 6. Global token
# # #         #
# # #         #    relevance-weighted mean over all points
# # #         #    answers: what kind of object is this overall?
# # #         #    used by coarse UNet levels for approach strategy
# # #         #    example: "this is mostly a cylindrical object"
# # #         #             → coarse approach from side, not top
# # #         # ----------------------------------------------------------------
# # #         global_tok = self.global_tok(
# # #             (h * rel.unsqueeze(-1)).sum(dim=1, keepdim=True)
# # #         )                                                  # [B, 1, dim]

# # #         # ----------------------------------------------------------------
# # #         # 7. Scale token
# # #         #
# # #         #    encodes TWO things the original orient token missed:
# # #         #
# # #         #    a) dominant geometric character of the object
# # #         #       mean of coarse eigenvalue features weighted by relevance
# # #         #       "mostly cylindrical" vs "mostly flat-faced" vs "mixed"
# # #         #       rotation invariant — eigenvalues don't change with rotation
# # #         #
# # #         #    b) absolute object extent in world units
# # #         #       small mug (8cm) vs large bottle (20cm)
# # #         #       diffusion model uses this to scale grasp appropriately
# # #         #
# # #         #    example:
# # #         #      training: small screwdriver, linearity=0.85, extent=0.12m
# # #         #        → model learns: cylindrical at this scale → power grasp 3cm wide
# # #         #      test: large wrench handle, linearity=0.82, extent=0.25m
# # #         #        → model sees: same geometry type, bigger object
# # #         #        → correctly generates wider power grasp
# # #         # ----------------------------------------------------------------
# # #         mean_geom = (feat_c * rel.unsqueeze(-1)).sum(dim=1)   # [B, 8]
# # #         scale_tok = self.scale_tok(
# # #             torch.cat([mean_geom, object_extent], dim=-1)     # [B, 9]
# # #         ).unsqueeze(1)                                        # [B, 1, dim]

# # #         # ----------------------------------------------------------------
# # #         # 8. Stack tokens
# # #         #
# # #         #    layout matches original: [global | special | surface x N]
# # #         #    UNet cross-attention sees all N+2 tokens simultaneously
# # #         #    different UNet levels learn to attend to different tokens:
# # #         #      coarse levels: attend to global + scale tokens
# # #         #      fine levels: attend to specific surface tokens
# # #         # ----------------------------------------------------------------
# # #         tokens = torch.cat([
# # #             global_tok,   # [B, 1, dim]   object-level summary
# # #             scale_tok,    # [B, 1, dim]   geometry type + absolute size
# # #             surf_tok,     # [B, N, dim]   per-point local geometry
# # #         ], dim=1)                                          # [B, N+2, dim]

# # #         return tokens, rel

# # import torch
# # import torch.nn as nn
# # import torch.nn.functional as F


# # class ObjectConditioningModule(nn.Module):

# #     def __init__(self, dim=64, k=16):
# #         super().__init__()
# #         self.k   = k
# #         self.dim = dim

# #         # 4 features, single scale (not 16)
# #         self.feat_mlp = nn.Sequential(
# #             nn.Linear(4, dim),
# #             nn.SiLU(),
# #             nn.Linear(dim, dim),
# #             nn.LayerNorm(dim),
# #         )

# #         self.relevance = nn.Sequential(
# #             nn.Linear(dim, 32),
# #             nn.SiLU(),
# #             nn.Linear(32, 1),
# #         )

# #         # dim + obj_points(3) + cent_dir(3) + rel(1) = dim+7 (no patch_size)
# #         self.surface_tok = nn.Sequential(
# #             nn.Linear(dim + 7, dim),
# #             nn.SiLU(),
# #             nn.LayerNorm(dim),
# #         )

# #         # orient_tok: in=3 (mean centroid direction)
# #         self.orient_tok = nn.Sequential(
# #             nn.Linear(3, dim),
# #             nn.SiLU(),
# #             nn.LayerNorm(dim),
# #         )

# #         self.global_tok = nn.Sequential(
# #             nn.Linear(dim, dim),
# #             nn.SiLU(),
# #             nn.LayerNorm(dim),
# #         )

# #     def _eigenvalue_features(self, xyz, k, N):
# #         """4 eigenvalue features, single scale."""
# #         B = xyz.shape[0]

# #         D         = torch.cdist(xyz, xyz)
# #         k_safe    = min(k, N - 1)
# #         topk_out  = D.topk(k_safe + 1, largest=False)
# #         knn_dists = topk_out[0][:, :, 1:]
# #         knn_idx   = topk_out[1][:, :, 1:]

# #         idx_exp = knn_idx.unsqueeze(-1).expand(-1, -1, -1, 3)
# #         nbr_xyz = torch.gather(
# #             xyz.unsqueeze(2).expand(-1, -1, N, -1),
# #             dim=2,
# #             index=idx_exp
# #         )

# #         d_vec = nbr_xyz - xyz.unsqueeze(2)
# #         cov   = torch.einsum('bnki,bnkj->bnij', d_vec, d_vec) / k_safe

# #         eigvals = torch.linalg.eigh(cov)[0].clamp(min=0)

# #         l1   = eigvals[:, :, 2].clamp(min=1e-8)
# #         l2   = eigvals[:, :, 1].clamp(min=0)
# #         l3   = eigvals[:, :, 0].clamp(min=0)
# #         lsum = (l1 + l2 + l3).clamp(min=1e-8)

# #         planarity  = (l2 - l3) / l1
# #         linearity  = (l1 - l2) / l1
# #         scattering = l3 / l1
# #         curvature  = l3 / lsum

# #         features = torch.stack([
# #             planarity, linearity, scattering, curvature
# #         ], dim=-1)                                         # [B, N, 4]

# #         return features, knn_dists

# #     def forward(self, obj_points):
# #         """
# #         obj_points : [B, N, 3]

# #         returns:
# #             tokens      : [B, N+2, dim]
# #             rel_weights : [B, N]
# #         """
# #         B, N, _ = obj_points.shape

# #         # normalize
# #         centroid = obj_points.mean(dim=1, keepdim=True)
# #         xyz_c    = obj_points - centroid
# #         scale    = xyz_c.norm(dim=-1).max(dim=1)[0]\
# #                        .clamp(min=1e-8).view(B, 1, 1)
# #         xyz_n    = xyz_c / scale

# #         cent_dir = F.normalize(xyz_n, dim=-1)              # [B, N, 3]

# #         # single scale, 4 features
# #         feat, knn_dists = self._eigenvalue_features(
# #             xyz_n, self.k, N
# #         )                                                  # [B, N, 4]

# #         h = self.feat_mlp(feat)                            # [B, N, dim]

# #         # relevance (no boundary penalty)
# #         raw_rel = self.relevance(h).squeeze(-1)
# #         rel     = torch.softmax(raw_rel, dim=1)            # [B, N]

# #         # surface tokens: h + xyz_n(3) + cent_dir(3) + rel(1) = dim+7
# #         surf_in  = torch.cat([
# #             h,
# #             xyz_n,
# #             cent_dir,
# #             rel.unsqueeze(-1),
# #         ], dim=-1)                                         # [B, N, dim+7]

# #         surf_tok = self.surface_tok(surf_in)               # [B, N, dim]
# #         surf_tok = surf_tok * (1 + rel.unsqueeze(-1))

# #         # global token
# #         global_tok = self.global_tok(
# #             (h * rel.unsqueeze(-1)).sum(dim=1, keepdim=True)
# #         )                                                  # [B, 1, dim]

# #         # orient token: weighted mean centroid direction
# #         mean_cent_dir = (cent_dir * rel.unsqueeze(-1)).sum(dim=1, keepdim=True)  # [B, 1, 3]
# #         orient_tok    = self.orient_tok(mean_cent_dir)     # [B, 1, dim]

# #         tokens = torch.cat([
# #             global_tok,   # [B, 1, dim]
# #             orient_tok,   # [B, 1, dim]
# #             surf_tok,     # [B, N, dim]
# #         ], dim=1)                                          # [B, N+2, dim]

# #         return tokens, rel
# # import torch
# # import torch.nn as nn
# # import torch.nn.functional as F


# # class ObjectConditioningModule(nn.Module):
# #     """
# #     Multi-Scale Geometric Hash Conditioning (MSGHC).

# #     Three-scale eigenvalue fingerprint per point. Multiplicative boundary
# #     gating that cannot be drowned by large logits late in training.
# #     Two orthogonal output pathways: geometry-type and spatial-layout.

# #     Designed for: novel-object generalization, stable grasp conditioning,
# #     partial point clouds, 4GB GPU budget.

# #     Args:
# #         dim        : token dimension (match your UNet cross-attn dim)
# #         ks         : (k_fine, k_mid, k_coarse) neighbor counts
# #         boundary_cap: max penalty multiplier for boundary points
# #         orth_iters : power-iteration steps for soft orthogonality

# #     Input / Output (unchanged from your original):
# #         obj_points  : [B, N, 3]   world frame
# #         tokens      : [B, N+2, dim]
# #         rel_weights : [B, N]
# #     """

# #     def __init__(
# #         self,
# #         dim: int = 64,
# #         ks: tuple = (6, 14, 28),
# #         boundary_cap: float = 3.0,
# #         orth_iters: int = 1,
# #     ):
# #         super().__init__()
# #         self.ks           = ks
# #         self.dim          = dim
# #         self.boundary_cap = boundary_cap
# #         self.orth_iters   = orth_iters

# #         n_scales  = len(ks)
# #         feat_in   = n_scales * 5   # 5 features per scale

# #         # ── shared geometry encoder ──────────────────────────────────────
# #         # maps 15 rotation-invariant features → latent geometry fingerprint
# #         self.feat_mlp = nn.Sequential(
# #             nn.Linear(feat_in, dim * 2),
# #             nn.SiLU(),
# #             nn.Linear(dim * 2, dim),
# #             nn.LayerNorm(dim),
# #         )

# #         # ── grasp relevance head ─────────────────────────────────────────
# #         # scalar per point; multiplicative boundary penalty applied after
# #         self.relevance = nn.Sequential(
# #             nn.Linear(dim, 32),
# #             nn.SiLU(),
# #             nn.Linear(32, 1),
# #         )

# #         # ── surface tokens ───────────────────────────────────────────────
# #         # h[dim] + xyz_n[3] + patch_size[1] + rel[1] = dim+5
# #         self.surface_tok = nn.Sequential(
# #             nn.Linear(dim + 5, dim),
# #             nn.SiLU(),
# #             nn.LayerNorm(dim),
# #         )

# #         # ── geometry summary token ───────────────────────────────────────
# #         # relevance-weighted mean h [dim] + object_extent [1] = dim+1
# #         # answers: what SHAPE-TYPE is this object overall?
# #         self.geom_tok = nn.Sequential(
# #             nn.Linear(dim + 1, dim),
# #             nn.SiLU(),
# #             nn.LayerNorm(dim),
# #         )

# #         # ── spatial summary token ────────────────────────────────────────
# #         # relevance-weighted mean h [dim] + centroid [3] = dim+3
# #         # answers: WHERE is the graspable part in world frame?
# #         self.global_tok = nn.Sequential(
# #             nn.Linear(dim + 3, dim),
# #             nn.SiLU(),
# #             nn.LayerNorm(dim),
# #         )

# #         # ── orthogonality projection matrices ────────────────────────────
# #         # keep geom_tok and global_tok in orthogonal subspaces so they
# #         # cannot collapse to redundant information during training
# #         self.geom_proj   = nn.Linear(dim, dim, bias=False)
# #         self.global_proj = nn.Linear(dim, dim, bias=False)

# #     # ─────────────────────────────────────────────────────────────────────
# #     def _eigenvalue_features(
# #         self,
# #         xyz_n: torch.Tensor,   # [B, N, 3]
# #         k: int,
# #         N: int,
# #     ) -> tuple[torch.Tensor, torch.Tensor]:
# #         """
# #         5 rotation-invariant features per point at one scale.

# #         Drops omnivariance + anisotropy vs. your 8-feature version —
# #         those two were partially redundant and were responsible for
# #         most of the per-epoch variance you saw.

# #         Returns:
# #             features  : [B, N, 5]
# #             knn_dists : [B, N, k]
# #         """
# #         B      = xyz_n.shape[0]
# #         k_safe = min(k, N - 1)

# #         D        = torch.cdist(xyz_n, xyz_n)                # [B, N, N]
# #         topk_out = D.topk(k_safe + 1, largest=False)
# #         knn_d    = topk_out[0][:, :, 1:]                    # [B, N, k]
# #         knn_idx  = topk_out[1][:, :, 1:]                    # [B, N, k]

# #         # gather neighbors
# #         idx_exp = knn_idx.unsqueeze(-1).expand(-1, -1, -1, 3)
# #         nbr_xyz = torch.gather(
# #             xyz_n.unsqueeze(2).expand(-1, -1, N, -1),
# #             dim=2,
# #             index=idx_exp,
# #         )                                                    # [B, N, k, 3]

# #         d_vec = nbr_xyz - xyz_n.unsqueeze(2)                # [B, N, k, 3]
# #         cov   = torch.einsum(
# #             'bnki,bnkj->bnij', d_vec, d_vec
# #         ) / k_safe                                           # [B, N, 3, 3]

# #         eigvals = torch.linalg.eigh(cov)[0].clamp(min=0)    # [B, N, 3] asc
# #         l1   = eigvals[:, :, 2].clamp(min=1e-8)
# #         l2   = eigvals[:, :, 1].clamp(min=0)
# #         l3   = eigvals[:, :, 0].clamp(min=0)
# #         lsum = (l1 + l2 + l3).clamp(min=1e-8)

# #         planarity  = (l2 - l3) / l1                         # flat face
# #         linearity  = (l1 - l2) / l1                         # cylinder / edge
# #         scattering = l3 / l1                                 # sphere / corner
# #         curvature  = l3 / lsum                               # local bend
# #         # NEW: surface-to-volume ratio proxy — distinguishes thin shells
# #         # (high planarity, low volume) from solid cylinders
# #         s2v = (l1 * l2).clamp(min=1e-12).sqrt() / lsum      # [B, N]

# #         features = torch.stack(
# #             [planarity, linearity, scattering, curvature, s2v], dim=-1
# #         )                                                    # [B, N, 5]

# #         return features, knn_d

# #     # ─────────────────────────────────────────────────────────────────────
# #     def _orth_step(
# #         self,
# #         u: torch.Tensor,   # [B, 1, dim]
# #         v: torch.Tensor,   # [B, 1, dim]
# #     ) -> tuple[torch.Tensor, torch.Tensor]:
# #         """
# #         One step of Gram-Schmidt to push u and v toward orthogonality.
# #         Applied to the two summary tokens so they specialize differently.
# #         """
# #         u_n = F.normalize(u, dim=-1)
# #         proj = (v * u_n).sum(dim=-1, keepdim=True) * u_n   # projection of v onto u
# #         v_orth = v - proj
# #         return u, v_orth

# #     # ─────────────────────────────────────────────────────────────────────
# #     def forward(
# #         self,
# #         obj_points: torch.Tensor,   # [B, N, 3]
# #     ) -> tuple[torch.Tensor, torch.Tensor]:
# #         """
# #         Returns:
# #             tokens      : [B, N+2, dim]
# #                 [0]   geometry token — shape type + object scale
# #                 [1]   global token   — spatial position + relevance
# #                 [2:]  surface tokens — per-point geometry fingerprint
# #             rel_weights : [B, N]  (L1 normalized, boundary-penalized)
# #         """
# #         B, N, _ = obj_points.shape

# #         # ── 1. Normalize ─────────────────────────────────────────────────
# #         centroid      = obj_points.mean(dim=1, keepdim=True)     # [B, 1, 3]
# #         xyz_c         = obj_points - centroid                     # [B, N, 3]
# #         scale         = xyz_c.norm(dim=-1).max(dim=1)[0]\
# #                             .clamp(min=1e-8).view(B, 1, 1)       # [B, 1, 1]
# #         xyz_n         = xyz_c / scale                             # [B, N, 3]
# #         object_extent = scale.view(B, 1)                         # [B, 1]

# #         # ── 2. Multi-scale eigenvalue features ───────────────────────────
# #         all_feats    = []
# #         knn_dists_f  = None   # save fine scale for boundary + patch_size

# #         for i, k in enumerate(self.ks):
# #             feats, knn_d = self._eigenvalue_features(xyz_n, k, N)
# #             all_feats.append(feats)
# #             if i == 0:
# #                 knn_dists_f = knn_d       # fine scale dists for downstream use

# #         feat_in = torch.cat(all_feats, dim=-1)   # [B, N, n_scales*5]
# #         h       = self.feat_mlp(feat_in)          # [B, N, dim]

# #         # ── 3. Patch size in world units (fine scale) ─────────────────────
# #         patch_size = (
# #             knn_dists_f.mean(dim=-1, keepdim=True) * scale.squeeze(-1).unsqueeze(-1)
# #         )                                                         # [B, N, 1]

# #         # ── 4. Relevance with multiplicative boundary gating ──────────────
# #         #
# #         # additive penalty (your original) fails late in training because
# #         # raw_rel can grow to >>1, completely swamping the penalty term.
# #         # multiplicative gating: boundary_factor is always a divisor,
# #         # regardless of how confident the relevance head becomes.
# #         #
# #         mean_nd_f   = knn_dists_f.mean(dim=-1)                   # [B, N]
# #         std_nd_f    = knn_dists_f.std(dim=-1)                    # [B, N]
# #         boundary_w  = (std_nd_f / (mean_nd_f + 1e-8))\
# #                           .clamp(0, self.boundary_cap)            # [B, N]

# #         raw_rel = self.relevance(h).squeeze(-1)                   # [B, N]
# #         # sigmoid keeps it positive; dividing by (1 + boundary_w) is
# #         # inescapable — a boundary point with w=3 always gets /4
# #         rel     = torch.sigmoid(raw_rel) / (1.0 + boundary_w)
# #         # L1 normalize so rel is a proper attention distribution
# #         rel     = rel / rel.sum(dim=1, keepdim=True).clamp(min=1e-8)

# #         # ── 5. Surface tokens ─────────────────────────────────────────────
# #         surf_in  = torch.cat([
# #             h,                      # [B, N, dim]
# #             xyz_n,                  # [B, N, 3]   normalized position
# #             patch_size,             # [B, N, 1]   local region size
# #             rel.unsqueeze(-1),      # [B, N, 1]   relevance signal
# #         ], dim=-1)                                                # [B, N, dim+5]

# #         surf_tok = self.surface_tok(surf_in)                      # [B, N, dim]
# #         # no (1 + rel) scaling here — rel is L1 normalized, double-weighting
# #         # amplifies high-relevance noise (you noted this in your comments)

# #         # ── 6. Geometry summary token ─────────────────────────────────────
# #         # weighted mean of geometry fingerprints → what SHAPE-TYPE is this?
# #         weighted_h = (h * rel.unsqueeze(-1)).sum(dim=1)          # [B, dim]
# #         geom_raw   = self.geom_tok(
# #             torch.cat([weighted_h, object_extent], dim=-1)       # [B, dim+1]
# #         )                                                         # [B, dim]

# #         # ── 7. Spatial summary token ──────────────────────────────────────
# #         # same weighted mean + centroid → WHERE is the graspable part?
# #         global_raw = self.global_tok(
# #             torch.cat([weighted_h, centroid.squeeze(1)], dim=-1) # [B, dim+3]
# #         )                                                         # [B, dim]

# #         # ── 8. Orthogonalize geom and global tokens ───────────────────────
# #         # forces them to encode different information rather than both
# #         # collapsing to the same "summary of h" representation
# #         g_tok = self.geom_proj(geom_raw).unsqueeze(1)            # [B, 1, dim]
# #         s_tok = self.global_proj(global_raw).unsqueeze(1)        # [B, 1, dim]

# #         for _ in range(self.orth_iters):
# #             g_tok, s_tok = self._orth_step(g_tok, s_tok)

# #         # ── 9. Stack tokens ───────────────────────────────────────────────
# #         tokens = torch.cat([
# #             g_tok,      # [B, 1, dim]  geometry type + scale
# #             s_tok,      # [B, 1, dim]  spatial layout + position
# #             surf_tok,   # [B, N, dim]  per-point fingerprint
# #         ], dim=1)                                                 # [B, N+2, dim]

# #         return tokens, rel

# """
# egnn.py — DGCNN-based object conditioning

# Drop-in replacement. No changes needed anywhere else.

# Your TemporalUnet calls:
#     surface_tokens, rel_weights = self.obj_cond(obj_points.permute(0, 2, 1))

# Your p_losses already does the right thing:
#     - supervises rel_weights with KL divergence from Gaussian falloff
#       around the grasp endpoint (x_start[:, -1, 9:])
#     - that supervision teaches "points near where you grasp should get high weight"

# The only reason it wasn't working: your previous modules had rel_weights
# that couldn't learn this signal because:
#   - eigenvalues saturate → near-zero gradient after ~50 epochs
#   - max-pool over raw positions → destroys neighborhood structure that
#     distinguishes flat face from cylinder from corner

# DGCNN fixes both:
#   EdgeConv uses [h_i || h_j - h_i] per neighbor.
#   h_j - h_i encodes how the neighborhood varies around point i:
#     flat face   → all neighbors similar → small h_j - h_i
#     cylinder    → neighbors vary along one axis → medium variation
#     corner      → neighbors vary all directions → large variation
#   Max-pool over these features is valid (unlike max-pool over raw xyz)
#   because the features already encode neighborhood shape.
#   BatchNorm1d keeps gradients healthy throughout training.
# """

# import torch
# import torch.nn as nn
# import torch.nn.functional as F


# def _knn_idx(x: torch.Tensor, k: int) -> torch.Tensor:
#     """x: [B,N,3]  →  idx: [B,N,k]"""
#     k = min(k, x.shape[1] - 1)
#     D = torch.cdist(x, x)
#     return D.topk(k + 1, largest=False)[1][:, :, 1:]


# def _edge_features(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
#     """
#     Build [h_i || h_j - h_i] for every neighbor j of point i.
#     x   : [B, N, C]
#     idx : [B, N, k]
#     out : [B, N, k, 2C]
#     """
#     B, N, C = x.shape
#     k = idx.shape[2]
#     idx_exp = idx.unsqueeze(-1).expand(-1, -1, -1, C)
#     nbr = torch.gather(x.unsqueeze(2).expand(-1, -1, N, -1), 2, idx_exp)
#     x_i = x.unsqueeze(2).expand_as(nbr)
#     return torch.cat([x_i, nbr - x_i], dim=-1)          # [B, N, k, 2C]


# class _EdgeConv(nn.Module):
#     def __init__(self, in_ch: int, out_ch: int, k: int):
#         super().__init__()
#         self.k = k
#         self.mlp = nn.Sequential(
#             nn.Linear(2 * in_ch, out_ch),
#             nn.BatchNorm1d(out_ch),
#             nn.LeakyReLU(0.2, inplace=True),
#             nn.Linear(out_ch, out_ch),
#             nn.BatchNorm1d(out_ch),
#             nn.LeakyReLU(0.2, inplace=True),
#         )

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         """x: [B, N, in_ch]  →  [B, N, out_ch]"""
#         B, N, C = x.shape
#         k = min(self.k, N - 1)
#         idx  = _knn_idx(x, k)
#         edge = _edge_features(x, idx)                    # [B, N, k, 2C]
#         flat = edge.reshape(B * N * k, 2 * C)
#         out  = self.mlp(flat).reshape(B, N, k, -1)
#         return out.max(dim=2)[0]                          # [B, N, out_ch]


# class ObjectConditioningModule(nn.Module):
#     """
#     DGCNN-based object conditioning.

#     Interface (identical to your existing module):
#         obj_points     : [B, N, 3]   world frame  (already permuted in TemporalUnet)
#         surface_tokens : [B, N+2, dim]
#         rel_weights    : [B, N]      L1-normalized, supervised by p_losses KL loss

#     In TemporalUnet.__init__, change to:
#         self.obj_cond = egnn.ObjectConditioningModule(dim=dim, k=16)
#     Everything else (forward call, p_losses, p_sample) stays exactly as is.
#     """

#     def __init__(self, dim: int = 64, k: int = 16, **kwargs):
#         super().__init__()
#         self.dim = dim
#         self.k   = k
#         d = dim

#         # xyz → d//4 features
#         self.input_proj = nn.Sequential(
#             nn.Linear(3, d // 4),
#             nn.LeakyReLU(0.2, inplace=True),
#         )

#         # two EdgeConv layers: d//4 → d//2 → d
#         self.ec1 = _EdgeConv(d // 4, d // 2, k)
#         self.ec2 = _EdgeConv(d // 2, d,      k)

#         # skip-connection fusion: concat all scales, project to d
#         self.point_mlp = nn.Sequential(
#             nn.Linear(d // 4 + d // 2 + d, d),
#             nn.LayerNorm(d),
#             nn.LeakyReLU(0.2, inplace=True),
#             nn.Linear(d, d),
#             nn.LayerNorm(d),
#         )

#         # relevance: 1 logit per point, softmaxed
#         # supervised by KL loss in p_losses — learns grasp proximity
#         self.rel_head = nn.Sequential(
#             nn.Linear(d, d // 2),
#             nn.LeakyReLU(0.2, inplace=True),
#             nn.Linear(d // 2, 1),
#         )

#         # surface token: features + normalized xyz
#         self.surf_proj = nn.Sequential(
#             nn.Linear(d + 3, d),
#             nn.LayerNorm(d),
#             nn.LeakyReLU(0.2, inplace=True),
#         )

#         # token 0: global summary (weighted mean features + world centroid)
#         self.global_tok = nn.Sequential(
#             nn.Linear(d + 3, d),
#             nn.LayerNorm(d),
#             nn.LeakyReLU(0.2, inplace=True),
#         )

#         # token 1: scale (weighted mean features + object extent in world units)
#         self.scale_tok = nn.Sequential(
#             nn.Linear(d + 1, d),
#             nn.LayerNorm(d),
#             nn.LeakyReLU(0.2, inplace=True),
#         )

#     def forward(self, obj_points: torch.Tensor):
#         """
#         obj_points : [B, N, 3]
#         returns:
#             tokens      : [B, N+2, dim]
#             rel_weights : [B, N]
#         """
#         B, N, _ = obj_points.shape

#         # normalize: center + unit-scale (shape invariant to world position)
#         centroid = obj_points.mean(1, keepdim=True)               # [B, 1, 3]
#         xyz_c    = obj_points - centroid
#         scale    = xyz_c.norm(dim=-1).max(1)[0].clamp(1e-8).view(B, 1, 1)
#         xyz_n    = xyz_c / scale                                   # [B, N, 3]
#         extent   = scale.view(B, 1)                               # [B, 1]

#         # DGCNN forward
#         h0 = self.input_proj(xyz_n)                               # [B, N, d//4]
#         h1 = self.ec1(h0)                                         # [B, N, d//2]
#         h2 = self.ec2(h1)                                         # [B, N, d]
#         h  = self.point_mlp(torch.cat([h0, h1, h2], dim=-1))     # [B, N, d]

#         # relevance — supervised by p_losses KL divergence
#         rel = torch.softmax(self.rel_head(h).squeeze(-1), dim=1)  # [B, N]

#         # surface tokens: per-point features + where on normalized object
#         surf_tok = self.surf_proj(
#             torch.cat([h, xyz_n], dim=-1)
#         )                                                          # [B, N, d]

#         # summary tokens
#         w_h = (h * rel.unsqueeze(-1)).sum(1)                      # [B, d]

#         g_tok = self.global_tok(
#             torch.cat([w_h, centroid.squeeze(1)], dim=-1)
#         ).unsqueeze(1)                                             # [B, 1, d]

#         s_tok = self.scale_tok(
#             torch.cat([w_h, extent], dim=-1)
#         ).unsqueeze(1)                                             # [B, 1, d]

#         tokens = torch.cat([g_tok, s_tok, surf_tok], dim=1)       # [B, N+2, d]
#         return tokens, rel
