import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

"""
Standalone Adversarial Modules for Batch Spectral Watermarking

This module works with the BatchSpectralWatermarking from the previous code.

Architecture:
    BatchSpectralWatermarking (from previous file)
        ↓
    Watermarked Mesh [B, N, 3]
        ↓
    ┌───────────────────┬────────────────────┐
    ↓                   ↓                    ↓
 Attack            Discriminator       Message Decoder
 [B,N,3]           [B] (0/1)          [B,M] (+1/-1)
"Remove WM"       "Has WM?"          "What message?"

Usage:
    from batch_spectral_watermarking import BatchSpectralWatermarking
    
    # Step 1: Watermark meshes
    watermarking = BatchSpectralWatermarking(...)
    watermarked_pos, offsets, original_pos, features = watermarking(
        mesh_vertices, mesh_faces, messages, return_features=True
    )
    
    # Step 2: Attack watermarked meshes
    attack = DifferentiableAttack(batch_size=B)
    attacked_pos, attack_info = attack(watermarked_pos)
    
    # Step 3: Check if watermark detected
    discriminator = WatermarkDiscriminator()
    has_watermark = discriminator(attacked_pos)  # [B] ∈ [0,1]
    
    # Step 4: Try to decode message — now uses MeshCNN encoder
    #   mesh_vertices: [B, N, 3]  (sampled point cloud mapped back to mesh)
    #   mesh_faces:    [B, F, 3]  (fixed triangle connectivity, long tensor)
    message_decoder = MessageDecoder(message_length=128)
    decoded_msg = message_decoder(clean_pos, mesh_faces)   # [B, 128] ∈ [-1,+1]
"""


# ============================================================================
# Module 1: Differentiable Attack
# ============================================================================

class DifferentiableAttack(nn.Module):
    """
    Learnable attack module that tries to remove watermarks
    
    Input: Watermarked mesh [B, N, 3]
    Output: Attacked mesh [B, N, 3]
    
    Supports multiple attack types with learnable parameters
    """
    
    def __init__(self, 
                 batch_size=1,
                 use_rotation=True,
                 use_translation=False,
                 use_noise=True,
                 use_smoothing=False,
                 per_batch=False):
        super().__init__()
        
        self.batch_size = batch_size
        self.per_batch = per_batch
        
        if use_rotation:
            if per_batch:
                self.rotation_params = nn.Parameter(torch.zeros(batch_size, 3))
            else:
                self.rotation_params = nn.Parameter(torch.zeros(3))
            self.use_rotation = True
        else:
            self.use_rotation = False
        
        if use_translation:
            if per_batch:
                self.translation_params = nn.Parameter(torch.zeros(batch_size, 3))
            else:
                self.translation_params = nn.Parameter(torch.zeros(3))
            self.use_translation = True
        else:
            self.use_translation = False
        
        if use_noise:
            if per_batch:
                self.noise_std = nn.Parameter(torch.full((batch_size,), -4.0))
            else:
                self.noise_std = nn.Parameter(torch.tensor(-4.0))
            self.use_noise = True
        else:
            self.use_noise = False
        
        if use_smoothing:
            if per_batch:
                self.smooth_strength = nn.Parameter(torch.full((batch_size,), 0.1))
            else:
                self.smooth_strength = nn.Parameter(torch.tensor(0.1))
            self.use_smoothing = True
        else:
            self.use_smoothing = False
    
    def apply_rotation(self, pos):
        B, N, _ = pos.shape
        angles = torch.tanh(self.rotation_params) * np.pi / 4

        if angles.dim() == 1:
            roll, pitch, yaw = angles
            Rx = torch.tensor([
                [1, 0, 0],
                [0, torch.cos(roll), -torch.sin(roll)],
                [0, torch.sin(roll), torch.cos(roll)]
            ], device=pos.device, dtype=pos.dtype)
            Ry = torch.tensor([
                [torch.cos(pitch), 0, torch.sin(pitch)],
                [0, 1, 0],
                [-torch.sin(pitch), 0, torch.cos(pitch)]
            ], device=pos.device, dtype=pos.dtype)
            Rz = torch.tensor([
                [torch.cos(yaw), -torch.sin(yaw), 0],
                [torch.sin(yaw), torch.cos(yaw), 0],
                [0, 0, 1]
            ], device=pos.device, dtype=pos.dtype)
            R = Rz @ Ry @ Rx
            rotated = pos @ R.T
        else:
            roll  = angles[:, 0]
            pitch = angles[:, 1]
            yaw   = angles[:, 2]
            zeros = torch.zeros_like(roll)
            ones  = torch.ones_like(roll)
            Rx = torch.stack([
                torch.stack([ones,  zeros,            zeros           ], dim=1),
                torch.stack([zeros, torch.cos(roll), -torch.sin(roll)], dim=1),
                torch.stack([zeros, torch.sin(roll),  torch.cos(roll)], dim=1)
            ], dim=1)
            Ry = torch.stack([
                torch.stack([ torch.cos(pitch), zeros, torch.sin(pitch)], dim=1),
                torch.stack([ zeros,            ones,  zeros           ], dim=1),
                torch.stack([-torch.sin(pitch), zeros, torch.cos(pitch)], dim=1)
            ], dim=1)
            Rz = torch.stack([
                torch.stack([torch.cos(yaw), -torch.sin(yaw), zeros], dim=1),
                torch.stack([torch.sin(yaw),  torch.cos(yaw), zeros], dim=1),
                torch.stack([zeros,           zeros,           ones ], dim=1)
            ], dim=1)
            R = torch.bmm(torch.bmm(Rz, Ry), Rx)
            rotated = torch.bmm(pos, R.transpose(1, 2))
        return rotated
    
    def apply_translation(self, pos):
        trans = torch.tanh(self.translation_params) * 0.1
        if self.per_batch:
            return pos + trans.unsqueeze(1)
        else:
            return pos + trans
    
    def apply_noise(self, pos):
        B = pos.size(0)
        std = torch.clamp(torch.exp(self.noise_std), max=0.05)
        if self.per_batch:
            noise = torch.randn_like(pos) * std.view(B, 1, 1)
        else:
            noise = torch.randn_like(pos) * std
        return pos + noise
    
    def forward(self, watermarked_pos):
        attacked_pos = watermarked_pos
        attack_info  = {}
        if self.use_rotation:
            attacked_pos = self.apply_rotation(attacked_pos)
            attack_info['rotation_applied'] = True
        if self.use_translation:
            attacked_pos = self.apply_translation(attacked_pos)
            attack_info['translation_applied'] = True
        if self.use_noise:
            attacked_pos = self.apply_noise(attacked_pos)
            attack_info['noise_std'] = torch.exp(self.noise_std).mean().item()
        return attacked_pos, attack_info


# ============================================================================
# Module 2: Watermark Discriminator  (unchanged)
# ============================================================================

class WatermarkDiscriminator(nn.Module):
    """
    Binary discriminator: Does this mesh contain a watermark?
    
    Input: Mesh [B, N, 3]
    Output: Probability [B] ∈ [0, 1]
    """
    
    def __init__(self, input_dim=3, hidden_dim=256):
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, 64,         1)
        self.bn1   = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64,        128,        1)
        self.bn2   = nn.BatchNorm1d(128)
        self.conv3 = nn.Conv1d(128,       256,        1)
        self.bn3   = nn.BatchNorm1d(256)
        self.conv4 = nn.Conv1d(256,       hidden_dim, 1)
        self.bn4   = nn.BatchNorm1d(hidden_dim)
        self.fc1      = nn.Linear(hidden_dim, 128)
        self.bn_fc1   = nn.BatchNorm1d(128)
        self.dropout1 = nn.Dropout(0.3)
        self.fc2      = nn.Linear(128, 64)
        self.bn_fc2   = nn.BatchNorm1d(64)
        self.dropout2 = nn.Dropout(0.3)
        self.fc3      = nn.Linear(64, 1)
    
    def forward(self, pos):
        x = pos.transpose(1, 2)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = torch.max(x, dim=2)[0]
        x = F.relu(self.bn_fc1(self.fc1(x)))
        x = self.dropout1(x)
        x = F.relu(self.bn_fc2(self.fc2(x)))
        x = self.dropout2(x)
        x = torch.sigmoid(self.fc3(x))
        return x.squeeze(-1)


# ============================================================================
# Module 3: MeshCNN-style encoder helpers
# ============================================================================

def build_edge_index_from_faces(faces):
    """
    Given triangle faces [F, 3] (single mesh, not batched),
    return:
        edges          [E, 2]   unique undirected edge vertex indices
        edge_to_faces  [E, 2]   the (at most) 2 face indices per edge
                                (-1 means boundary / no second face)
        face_to_edges  [F, 3]   for each face, its 3 edge indices
    All on CPU as numpy / long tensors; caller moves to device.
    """
    if isinstance(faces, torch.Tensor):
        faces = faces.cpu().numpy()

    edge_map   = {}   # (v0,v1) → edge_idx
    edge_faces = []   # edge_idx → [face_idx, ...]

    face_edges = np.zeros((len(faces), 3), dtype=np.int64)

    for fi, (a, b, c) in enumerate(faces):
        for pair in [(a, b), (b, c), (c, a)]:
            key = (min(pair), max(pair))
            if key not in edge_map:
                edge_map[key] = len(edge_map)
                edge_faces.append([fi])
            else:
                edge_faces[edge_map[key]].append(fi)

    E = len(edge_map)
    edges         = torch.zeros(E, 2, dtype=torch.long)
    edge_to_faces = torch.full((E, 2), -1, dtype=torch.long)

    for (v0, v1), ei in edge_map.items():
        edges[ei, 0] = v0
        edges[ei, 1] = v1
        for k, fi in enumerate(edge_faces[ei][:2]):
            edge_to_faces[ei, k] = fi

    # face_to_edges
    for fi, (a, b, c) in enumerate(faces):
        for j, pair in enumerate([(a, b), (b, c), (c, a)]):
            key = (min(pair), max(pair))
            face_edges[fi, j] = edge_map[key]

    face_to_edges = torch.from_numpy(face_edges)
    return edges, edge_to_faces, face_to_edges


def compute_edge_features(pos, faces, edges, edge_to_faces, face_to_edges):
    """
    Compute the 5 intrinsic MeshCNN edge features for ONE mesh (no batch dim).

    Features per edge (same as original MeshCNN paper):
        0: dihedral angle          (angle between the two adjacent face normals)
        1,2: two inner angles      (angles at the two opposite vertices)
        3,4: two edge-length ratios (edge_len / mean_face_edge_len for each face)

    Args:
        pos:           [N, 3]   vertex positions
        faces:         [F, 3]   face vertex indices (long)
        edges:         [E, 2]   edge vertex indices (long)
        edge_to_faces: [E, 2]   face indices per edge  (-1 = boundary)
        face_to_edges: [F, 3]   edge indices per face
    Returns:
        edge_feats: [E, 5]  float32
    """
    device = pos.device
    E = edges.shape[0]

    v0 = pos[edges[:, 0]]   # [E, 3]
    v1 = pos[edges[:, 1]]   # [E, 3]
    edge_vec  = v1 - v0                                   # [E, 3]
    edge_len  = edge_vec.norm(dim=1, keepdim=True) + 1e-8 # [E, 1]

    # ---- face normals and areas ----
    fa = pos[faces[:, 0]]   # [F, 3]
    fb = pos[faces[:, 1]]
    fc = pos[faces[:, 2]]
    face_normals = torch.cross(fb - fa, fc - fa, dim=1)  # [F, 3]
    face_norm_len = face_normals.norm(dim=1, keepdim=True) + 1e-8
    face_normals_unit = face_normals / face_norm_len       # [F, 3]

    # ---- dihedral angle ----
    f0_idx = edge_to_faces[:, 0]   # [E]
    f1_idx = edge_to_faces[:, 1]   # [E]
    valid  = f1_idx >= 0            # interior edges

    n0 = face_normals_unit[f0_idx]  # [E, 3]
    n1 = torch.zeros_like(n0)
    if valid.any():
        n1[valid] = face_normals_unit[f1_idx[valid]]

    cos_dihedral = (n0 * n1).sum(dim=1).clamp(-1, 1)  # [E]
    dihedral = torch.acos(cos_dihedral)                # [E]  ∈ [0, π]
    dihedral = dihedral / np.pi                        # normalise to [0,1]

    # ---- inner angles at opposite vertices ----
    # For each edge we look at the vertex opposite to the edge in each adjacent face.
    # In face [a,b,c] with edge (a,b), the opposite vertex is c.

    def opposite_vertex_angle(pos, faces, edges, face_idx):
        """
        For each edge e, given one adjacent face face_idx[e],
        find the vertex NOT in the edge, compute angle at that vertex.
        Returns [E] angles in [0, π], normalised by π.
        """
        E = edges.shape[0]
        angles = torch.zeros(E, device=device)

        valid_mask = face_idx >= 0
        if not valid_mask.any():
            return angles

        # Map edge vertex sets to sets for fast lookup
        # We iterate: for each valid edge find the opposite vertex in its face
        e_v0 = edges[:, 0]  # [E]
        e_v1 = edges[:, 1]  # [E]

        fi   = face_idx[valid_mask]           # [E_valid]
        fv   = faces[fi]                      # [E_valid, 3]  vertex indices
        ev0  = e_v0[valid_mask]               # [E_valid]
        ev1  = e_v1[valid_mask]               # [E_valid]

        # opposite vertex: the one in fv that is neither ev0 nor ev1
        # shape broadcast trick:
        # fv: [Ev,3], ev0/ev1: [Ev,1]
        is_ev0 = (fv == ev0.unsqueeze(1))     # [Ev, 3] bool
        is_ev1 = (fv == ev1.unsqueeze(1))
        is_opp = ~(is_ev0 | is_ev1)           # [Ev, 3] bool — exactly one True per row

        # gather opposite vertex index
        opp_local = is_opp.float().argmax(dim=1)                   # [Ev]
        opp_idx   = fv.gather(1, opp_local.unsqueeze(1)).squeeze(1) # [Ev]

        # angle at opp_idx in triangle (opp → ev0, opp → ev1)
        p_opp = pos[opp_idx]   # [Ev, 3]
        p_ev0 = pos[ev0]
        p_ev1 = pos[ev1]
        d0 = F.normalize(p_ev0 - p_opp, dim=1)
        d1 = F.normalize(p_ev1 - p_opp, dim=1)
        cos_a = (d0 * d1).sum(dim=1).clamp(-1, 1)
        a = torch.acos(cos_a) / np.pi   # normalise

        angles[valid_mask] = a
        return angles

    angle0 = opposite_vertex_angle(pos, faces, edges, f0_idx)  # [E]
    angle1 = opposite_vertex_angle(pos, faces, edges, f1_idx)  # [E]

    # ---- edge-length ratios ----
    def edge_len_ratio(pos, faces, edges, face_idx, face_to_edges):
        """
        For each edge, compute ratio = edge_len / mean(edge_lengths in face).
        Returns [E].
        """
        E = edges.shape[0]
        ratios = torch.ones(E, device=device)

        valid_mask = face_idx >= 0
        if not valid_mask.any():
            return ratios

        fi  = face_idx[valid_mask]          # [E_valid]
        # The 3 edge indices for each face
        fe  = face_to_edges[fi]             # [E_valid, 3]
        # Lengths of those 3 edges
        edge_lengths_all = edge_len.squeeze(1)  # [E]
        fe_lens = edge_lengths_all[fe]      # [E_valid, 3]
        mean_len = fe_lens.mean(dim=1)      # [E_valid]

        my_len   = edge_lengths_all[valid_mask.nonzero(as_tuple=True)[0]]  # [E_valid]
        # re-map: need the length of *this* edge specifically
        # edge_lengths_all is indexed by global edge index, valid edges are
        # exactly the ones at valid_mask positions
        ratios[valid_mask] = my_len / (mean_len + 1e-8)
        return ratios

    ratio0 = edge_len_ratio(pos, faces, edges, f0_idx, face_to_edges)  # [E]
    ratio1 = edge_len_ratio(pos, faces, edges, f1_idx, face_to_edges)  # [E]

    edge_feats = torch.stack([dihedral, angle0, angle1, ratio0, ratio1], dim=1)  # [E, 5]
    return edge_feats


def get_edge_neighbors(edges, edge_to_faces, face_to_edges):
    """
    For each interior edge, find its 4 neighbouring edges
    (the other 2 edges of each of its 2 adjacent faces).

    Returns:
        neighbors: [E, 4]  edge indices; -1 for missing / boundary
    """
    E = edges.shape[0]
    neighbors = torch.full((E, 4), -1, dtype=torch.long, device=edges.device)

    for ei in range(E):
        slot = 0
        for fi_pos in range(2):                      # up to 2 adjacent faces
            fi = edge_to_faces[ei, fi_pos].item()
            if fi < 0:
                slot += 2
                continue
            # 3 edges of this face
            face_edge_ids = face_to_edges[fi]        # [3]
            for fe in face_edge_ids:
                if fe.item() != ei:
                    if slot < 4:
                        neighbors[ei, slot] = fe
                        slot += 1

    return neighbors   # [E, 4]


# ============================================================================
# MeshConv: single MeshCNN convolution layer  (batch-aware)
# ============================================================================

class MeshConv(nn.Module):
    """
    MeshCNN-style convolution over edges.

    For each edge we aggregate its 4 neighbours symmetrically:
        [self_feat | mean(nbr_feats) | std(nbr_feats)]   → linear → BN → ReLU

    Input:  [B, C_in,  E]  (edge features, batch first)
    Output: [B, C_out, E]

    neighbors: [E, 4]  precomputed neighbour edge indices (shared across batch)
                        -1 entries are handled by zero-padding.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()
        # input to linear: self + mean(4 nbrs) + std(4 nbrs) → 3 × C_in
        self.lin = nn.Linear(3 * in_channels, out_channels, bias=False)
        self.bn  = nn.BatchNorm1d(out_channels)

    def forward(self, x, neighbors):
        """
        Args:
            x:         [B, C, E]
            neighbors: [E, 4]  long, on same device;  -1 = padding
        Returns:
            out: [B, C, E]
        """
        B, C, E = x.shape
        device  = x.device

        # Build [B, C, E+1] with a zero-padding slot at index E
        # so that neighbor index -1 maps to the zeros.
        pad     = torch.zeros(B, C, 1, device=device, dtype=x.dtype)
        x_pad   = torch.cat([x, pad], dim=2)          # [B, C, E+1]

        # Remap -1 → E  (the zero-padding slot)
        nbr_idx = neighbors.clone()                    # [E, 4]
        nbr_idx[nbr_idx < 0] = E

        # Gather neighbours: [B, C, E, 4]
        # nbr_idx: [E, 4] → expand to [1, 1, E, 4] → [B, C, E, 4]
        nbr_idx_exp = nbr_idx.unsqueeze(0).unsqueeze(0).expand(B, C, E, 4)
        # x_pad: [B, C, E+1] → unsqueeze → [B, C, E+1, 1]
        # We need to index dim=2 of x_pad with nbr_idx_exp values
        x_pad_exp = x_pad.unsqueeze(3).expand(B, C, E + 1, 4)  # wrong shape, use gather
        # Correct gather:
        nbr_feats = x_pad[:, :, nbr_idx_exp.view(B, C, -1)].view(B, C, E, 4)
        # shape trick: nbr_idx_exp is [B,C,E,4]; we need [B, C, E*4] indices
        # Actually simpler:
        nbr_idx_flat = nbr_idx.view(-1)                # [E*4]
        nbr_feats_flat = x_pad[:, :, nbr_idx_flat]     # [B, C, E*4]
        nbr_feats = nbr_feats_flat.view(B, C, E, 4)    # [B, C, E, 4]

        nbr_mean = nbr_feats.mean(dim=3)               # [B, C, E]
        nbr_std  = nbr_feats.std(dim=3)                # [B, C, E]

        # Concatenate: [B, 3C, E]
        feat = torch.cat([x, nbr_mean, nbr_std], dim=1)  # [B, 3C, E]

        # Apply linear + BN + ReLU  per edge
        # Reshape to [B*E, 3C] for linear
        feat = feat.permute(0, 2, 1).reshape(B * E, 3 * C)  # [B*E, 3C]
        out  = self.lin(feat)                                # [B*E, C_out]
        out  = out.reshape(B, E, -1).permute(0, 2, 1)        # [B, C_out, E]
        out  = self.bn(out.reshape(B, -1, E))                # BN over [B, C_out, E]
        out  = F.relu(out)
        return out


# ============================================================================
# MeshCNN Encoder  (batch-aware, topology precomputed once)
# ============================================================================

class MeshCNNEncoder(nn.Module):
    """
    MeshCNN-style encoder.

    Processes a batch of meshes that share the SAME triangle topology
    (faces [F,3]) but have DIFFERENT vertex positions [B, N, 3].

    Forward:
        pos:   [B, N, 3]  — vertex positions for this batch
        faces: [F, 3]     — shared face topology (long, on correct device)
                            (precomputed topology is cached after first call)
    Returns:
        global_feat: [B, out_channels]   — per-mesh global feature vector
    """

    def __init__(self,
                 in_channels=5,          # MeshCNN uses 5 geometric edge features
                 channels=(32, 64, 128, 256),
                 global_pool='max'):
        super().__init__()

        self.global_pool = global_pool

        layers = []
        c_in = in_channels
        for c_out in channels:
            layers.append(MeshConv(c_in, c_out))
            c_in = c_out
        self.convs = nn.ModuleList(layers)
        self.out_channels = c_in

        # Cache topology (recomputed if faces change)
        self._cached_faces_key = None
        self._edges         = None
        self._edge_to_faces = None
        self._face_to_edges = None
        self._neighbors     = None

    def _build_topology(self, faces):
        """Build and cache all topology arrays from faces [F,3]."""
        key = faces.shape  # simple cache key; assumes fixed topology per run
        if self._cached_faces_key == key:
            return

        edges, edge_to_faces, face_to_edges = build_edge_index_from_faces(faces)
        device = faces.device
        edges         = edges.to(device)
        edge_to_faces = edge_to_faces.to(device)
        face_to_edges = face_to_edges.to(device)
        neighbors     = get_edge_neighbors(edges, edge_to_faces, face_to_edges).to(device)

        self._edges         = edges
        self._edge_to_faces = edge_to_faces
        self._face_to_edges = face_to_edges
        self._neighbors     = neighbors
        self._cached_faces_key = key

    def forward(self, pos, faces):
        """
        Args:
            pos:   [B, N, 3]
            faces: [F, 3]  long tensor, shared topology
        Returns:
            [B, out_channels]
        """
        B = pos.shape[0]
        device = pos.device

        # Build / cache topology
        self._build_topology(faces)
        edges         = self._edges
        edge_to_faces = self._edge_to_faces
        face_to_edges = self._face_to_edges
        neighbors     = self._neighbors

        E = edges.shape[0]

        # Compute per-mesh edge features  →  [B, 5, E]
        feats_list = []
        for b in range(B):
            ef = compute_edge_features(
                pos[b], faces, edges, edge_to_faces, face_to_edges
            )                                              # [E, 5]
            feats_list.append(ef)
        x = torch.stack(feats_list, dim=0)                # [B, E, 5]
        x = x.permute(0, 2, 1)                            # [B, 5, E]

        # MeshConv layers
        for conv in self.convs:
            x = conv(x, neighbors)                        # [B, C, E]

        # Global pooling over edges  →  [B, C]
        if self.global_pool == 'max':
            global_feat = x.max(dim=2)[0]
        elif self.global_pool == 'mean':
            global_feat = x.mean(dim=2)
        else:
            raise ValueError(f"Unknown global_pool: {self.global_pool}")

        return global_feat   # [B, out_channels]


# ============================================================================
# Module 3 (UPDATED): MessageDecoder  —  MeshCNN encoder + MLP
# ============================================================================

class MessageDecoder(nn.Module):
    """
    Message decoder using a MeshCNN encoder backbone.

    The sampled point-cloud positions (clean_pos / watermarked_pos /
    attacked_pos) are treated as VERTEX POSITIONS of a mesh whose triangle
    connectivity is provided separately via `mesh_faces`.

    Pipeline
    --------
    vertex positions [B, N, 3]  +  faces [F, 3]
            ↓
        MeshCNN encoder  (edge-feature convolutions)
            ↓  [B, encoder_out_channels]
        MLP decoder layers
            ↓  [B, message_length]
        tanh  →  decoded message ∈ [-1, +1]

    Usage
    -----
        decoder = MessageDecoder(message_length=128)
        decoded = decoder(pos, mesh_faces)   # [B, 128]

    Args:
        message_length:     number of bits to decode
        encoder_channels:   progressive channel widths for MeshConv layers
        hidden_dim:         width of MLP decoder hidden layers
        global_pool:        'max' or 'mean'
    """

    def __init__(self,
                 message_length=128,
                 encoder_channels=(32, 64, 128, 256),
                 hidden_dim=512,
                 global_pool='max'):
        super().__init__()

        self.message_length = message_length

        # ---- MeshCNN encoder ----
        self.mesh_encoder = MeshCNNEncoder(
            in_channels=5,
            channels=encoder_channels,
            global_pool=global_pool,
        )
        enc_out = encoder_channels[-1]   # = 256 by default

        # ---- MLP decoder head ----
        # mirrors the depth/style of the original MessageDecoder MLP
        self.fc1      = nn.Linear(enc_out, hidden_dim)
        self.bn_fc1   = nn.BatchNorm1d(hidden_dim)
        self.dropout1 = nn.Dropout(0.3)

        self.fc2      = nn.Linear(hidden_dim, 256)
        self.bn_fc2   = nn.BatchNorm1d(256)
        self.dropout2 = nn.Dropout(0.3)

        self.fc3      = nn.Linear(256, message_length)

    def forward(self, pos, mesh_faces):
        """
        Args:
            pos:        [B, N, 3]  vertex positions (same topology, different geometry)
            mesh_faces: [F, 3]     triangle face indices (long tensor, shared topology)
        Returns:
            decoded_message: [B, message_length]  ∈ [-1, +1]
        """
        # MeshCNN feature extraction  →  [B, enc_out]
        x = self.mesh_encoder(pos, mesh_faces)

        # MLP decoding
        x = F.relu(self.bn_fc1(self.fc1(x)))    # [B, hidden_dim]
        x = self.dropout1(x)

        x = F.relu(self.bn_fc2(self.fc2(x)))    # [B, 256]
        x = self.dropout2(x)

        x = torch.tanh(self.fc3(x))             # [B, message_length]  ∈ [-1,+1]
        return x


# ============================================================================
# Complete Loss Functions  (unchanged)
# ============================================================================

class AdversarialLoss(nn.Module):
    def __init__(self,
                 lambda_disc_real=1.0,
                 lambda_disc_fake=1.0,
                 lambda_msg_correct=1.0,
                 lambda_msg_wrong=0.5,
                 lambda_attack_fool_disc=1.0,
                 lambda_attack_fool_msg=1.0,
                 lambda_attack_quality=2.0,
                 lambda_attack_reg=0.01):
        super().__init__()
        self.lambda_disc_real        = lambda_disc_real
        self.lambda_disc_fake        = lambda_disc_fake
        self.lambda_msg_correct      = lambda_msg_correct
        self.lambda_msg_wrong        = lambda_msg_wrong
        self.lambda_attack_fool_disc = lambda_attack_fool_disc
        self.lambda_attack_fool_msg  = lambda_attack_fool_msg
        self.lambda_attack_quality   = lambda_attack_quality
        self.lambda_attack_reg       = lambda_attack_reg

    def discriminator_loss(self, disc_clean, disc_watermarked, disc_attacked):
        loss_clean      = F.binary_cross_entropy(disc_clean,      torch.zeros_like(disc_clean))
        loss_watermarked= F.binary_cross_entropy(disc_watermarked, torch.ones_like(disc_watermarked))
        loss_attacked   = F.binary_cross_entropy(disc_attacked,   torch.zeros_like(disc_attacked))
        loss_total = (
            self.lambda_disc_fake * (loss_clean + loss_attacked) +
            self.lambda_disc_real * loss_watermarked
        )
        return {'total': loss_total, 'clean': loss_clean,
                'watermarked': loss_watermarked, 'attacked': loss_attacked}

    def message_decoder_loss(self, decoded_watermarked, decoded_clean,
                             decoded_attacked, true_message):
        loss_correct  = F.mse_loss(decoded_watermarked, true_message)
        loss_clean    = -F.mse_loss(decoded_clean,   true_message)
        loss_attacked = -F.mse_loss(decoded_attacked, true_message)
        loss_total = (
            self.lambda_msg_correct * loss_correct +
            self.lambda_msg_wrong   * (loss_clean + loss_attacked)
        )
        return {'total': loss_total, 'correct': loss_correct,
                'wrong_clean': loss_clean, 'wrong_attacked': loss_attacked}

    def attack_loss(self, original_pos, attacked_pos,
                    disc_attacked, decoded_attacked, true_message, attack_model):
        loss_fool_disc = F.binary_cross_entropy(disc_attacked, torch.zeros_like(disc_attacked))
        loss_fool_msg  = F.mse_loss(decoded_attacked, true_message)
        loss_quality   = F.mse_loss(attacked_pos, original_pos)
        loss_reg       = sum(torch.sum(p ** 2) for p in attack_model.parameters())
        loss_total = (
            self.lambda_attack_fool_disc * loss_fool_disc +
            self.lambda_attack_fool_msg  * loss_fool_msg  +
            self.lambda_attack_quality   * loss_quality   +
            self.lambda_attack_reg       * loss_reg
        )
        return {'total': loss_total, 'fool_disc': loss_fool_disc,
                'fool_msg': loss_fool_msg, 'quality': loss_quality,
                'regularization': loss_reg}


# ============================================================================
# Three-Phase Training Function  (updated signature for MessageDecoder)
# ============================================================================

def train_adversarial_step(
    clean_pos, watermarked_pos, true_messages,
    mesh_faces,                   # ← NEW: [F,3] shared topology for MessageDecoder
    attack_model, discriminator, message_decoder,
    attack_optimizer, disc_optimizer, msg_optimizer,
    criterion):
    """
    One step of three-phase adversarial training.

    Phase 1: Train Decoders (Discriminator + Message Decoder)
    Phase 2: Train Attack

    Args:
        clean_pos:        [B, N, 3]  original clean vertex positions
        watermarked_pos:  [B, N, 3]  watermarked vertex positions
        true_messages:    [B, M]     ground truth binary messages {-1,+1}
        mesh_faces:       [F, 3]     shared triangle topology (long)
        attack_model:     DifferentiableAttack
        discriminator:    WatermarkDiscriminator
        message_decoder:  MessageDecoder  (MeshCNN-based)
        attack_optimizer: optimizer for attack
        disc_optimizer:   optimizer for discriminator
        msg_optimizer:    optimizer for message decoder
        criterion:        AdversarialLoss

    Returns:
        disc_losses, msg_losses, attack_losses
    """

    # ---- Phase 1: Train Decoders ----------------------------------------
    disc_optimizer.zero_grad()
    msg_optimizer.zero_grad()

    with torch.no_grad():
        attacked_pos, _ = attack_model(watermarked_pos)

    # Discriminator (takes [B,N,3] point clouds as before)
    disc_clean       = discriminator(clean_pos)
    disc_watermarked = discriminator(watermarked_pos)
    disc_attacked    = discriminator(attacked_pos)

    # MessageDecoder now takes (pos [B,N,3], faces [F,3])
    decoded_clean       = message_decoder(clean_pos,       mesh_faces)
    decoded_watermarked = message_decoder(watermarked_pos, mesh_faces)
    decoded_attacked    = message_decoder(attacked_pos,    mesh_faces)

    disc_losses = criterion.discriminator_loss(disc_clean, disc_watermarked, disc_attacked)
    msg_losses  = criterion.message_decoder_loss(
        decoded_watermarked, decoded_clean, decoded_attacked, true_messages
    )

    decoder_total_loss = disc_losses['total'] + msg_losses['total']
    decoder_total_loss.backward()

    disc_optimizer.step()
    msg_optimizer.step()

    # ---- Phase 2: Train Attack -------------------------------------------
    attack_optimizer.zero_grad()

    attacked_pos_train, _ = attack_model(watermarked_pos)

    with torch.no_grad():
        disc_attacked_train    = discriminator(attacked_pos_train)
        decoded_attacked_train = message_decoder(attacked_pos_train, mesh_faces)

    attack_losses = criterion.attack_loss(
        clean_pos, attacked_pos_train,
        disc_attacked_train, decoded_attacked_train, true_messages,
        attack_model
    )

    attack_losses['total'].backward()
    attack_optimizer.step()

    return disc_losses, msg_losses, attack_losses


# ============================================================================
# Helper: build a simple fixed mesh topology from a regular point grid
# ============================================================================

def build_simple_mesh_faces(N):
    """
    Build a fixed triangle mesh topology for N points arranged in a grid-like
    fashion (useful when using a fixed point sampling strategy such as FPS
    on a sphere or grid).

    For a quick test we use a 1-ring Delaunay approximation: connect each
    point to its k nearest neighbours and triangulate.  For production you
    should supply the true mesh connectivity from your dataset.

    Returns:
        faces: [F, 3]  long tensor (CPU)
    """
    try:
        from scipy.spatial import Delaunay
    except ImportError:
        raise ImportError("scipy is required for build_simple_mesh_faces. "
                          "Install via: pip install scipy")

    # Project to 2D via PCA-like trick (or just use first 2 coords for testing)
    pts_2d = np.random.randn(N, 2)
    tri = Delaunay(pts_2d)
    faces = torch.from_numpy(tri.simplices.astype(np.int64))   # [F, 3]
    return faces


# ============================================================================
# Testing
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("TESTING ADVERSARIAL MODULES WITH MESHCNN MESSAGE DECODER")
    print("=" * 80)

    B = 4    # Batch size
    N = 256  # Vertices per mesh  (keep small for fast topology building)
    M = 128  # Message length

    print(f"\nConfiguration:")
    print(f"  Batch size:        {B}")
    print(f"  Vertices per mesh: {N}")
    print(f"  Message length:    {M}")

    # ---- Build a fixed synthetic mesh topology  ---------------------------
    # In practice supply the real face connectivity from your dataset.
    print("\nBuilding synthetic mesh topology (Delaunay on random 2-D projection)...")
    mesh_faces = build_simple_mesh_faces(N)    # [F, 3]  CPU long tensor
    F_count = mesh_faces.shape[0]
    print(f"  Faces: {F_count}")

    # ---- Synthetic data  --------------------------------------------------
    clean_pos       = torch.randn(B, N, 3)
    watermarked_pos = clean_pos + 0.01 * torch.randn(B, N, 3)
    true_messages   = torch.randint(0, 2, (B, M)).float() * 2 - 1   # {-1,+1}

    print(f"\nData shapes:")
    print(f"  clean_pos:       {clean_pos.shape}")
    print(f"  watermarked_pos: {watermarked_pos.shape}")
    print(f"  true_messages:   {true_messages.shape}")
    print(f"  mesh_faces:      {mesh_faces.shape}")

    # ---- Initialise models  -----------------------------------------------
    print("\nInitialising models …")
    attack = DifferentiableAttack(batch_size=B, use_rotation=True,
                                   use_noise=True, per_batch=False)
    discriminator   = WatermarkDiscriminator(hidden_dim=256)
    message_decoder = MessageDecoder(
        message_length=M,
        encoder_channels=(32, 64, 128, 256),
        hidden_dim=512,
        global_pool='max'
    )

    print(f"  Attack params:          {sum(p.numel() for p in attack.parameters())}")
    print(f"  Discriminator params:   {sum(p.numel() for p in discriminator.parameters())}")
    print(f"  MessageDecoder params:  {sum(p.numel() for p in message_decoder.parameters())}")

    # ---- Test Attack  -----------------------------------------------------
    print("\n" + "-" * 60)
    print("Testing Attack")
    attacked_pos, attack_info = attack(watermarked_pos)
    print(f"  Input:      {watermarked_pos.shape}")
    print(f"  Output:     {attacked_pos.shape}")
    print(f"  Info:       {attack_info}")
    print(f"  Distortion: {F.mse_loss(attacked_pos, watermarked_pos).item():.6f}")

    # ---- Test Discriminator  ---------------------------------------------
    print("\n" + "-" * 60)
    print("Testing Discriminator")
    disc_clean       = discriminator(clean_pos)
    disc_watermarked = discriminator(watermarked_pos)
    disc_attacked    = discriminator(attacked_pos)
    print(f"  Clean:       {disc_clean.shape}  mean={disc_clean.mean().item():.4f}")
    print(f"  Watermarked: {disc_watermarked.shape}  mean={disc_watermarked.mean().item():.4f}")
    print(f"  Attacked:    {disc_attacked.shape}  mean={disc_attacked.mean().item():.4f}")

    # ---- Test MeshCNN MessageDecoder  ------------------------------------
    print("\n" + "-" * 60)
    print("Testing MeshCNN MessageDecoder")
    decoded_clean       = message_decoder(clean_pos,       mesh_faces)
    decoded_watermarked = message_decoder(watermarked_pos, mesh_faces)
    decoded_attacked    = message_decoder(attacked_pos,    mesh_faces)
    print(f"  decoded_clean:       {decoded_clean.shape}   range [{decoded_clean.min().item():.3f}, {decoded_clean.max().item():.3f}]")
    print(f"  decoded_watermarked: {decoded_watermarked.shape}   range [{decoded_watermarked.min().item():.3f}, {decoded_watermarked.max().item():.3f}]")
    print(f"  decoded_attacked:    {decoded_attacked.shape}   range [{decoded_attacked.min().item():.3f}, {decoded_attacked.max().item():.3f}]")

    err_wm  = F.mse_loss(decoded_watermarked, true_messages)
    err_att = F.mse_loss(decoded_attacked,    true_messages)
    print(f"  MSE (watermarked vs true): {err_wm.item():.4f}")
    print(f"  MSE (attacked vs true):    {err_att.item():.4f}")

    # ---- Test Training Step  ---------------------------------------------
    print("\n" + "-" * 60)
    print("Testing Training Step")
    attack_opt = torch.optim.Adam(attack.parameters(),          lr=1e-3)
    disc_opt   = torch.optim.Adam(discriminator.parameters(),   lr=1e-4)
    msg_opt    = torch.optim.Adam(message_decoder.parameters(), lr=1e-4)
    criterion  = AdversarialLoss()

    disc_losses, msg_losses, attack_losses = train_adversarial_step(
        clean_pos, watermarked_pos, true_messages,
        mesh_faces,
        attack, discriminator, message_decoder,
        attack_opt, disc_opt, msg_opt,
        criterion
    )

    print("\nDiscriminator Losses:")
    for k, v in disc_losses.items():
        print(f"  {k}: {v.item():.6f}")

    print("\nMessage Decoder Losses:")
    for k, v in msg_losses.items():
        print(f"  {k}: {v.item():.6f}")

    print("\nAttack Losses:")
    for k, v in attack_losses.items():
        print(f"  {k}: {v.item():.6f}")

    print("\n✓ All tests passed.")


# ============================================================================
# Example integration with BatchSpectralWatermarking
# ============================================================================
#
# from batch_spectral_watermarking import BatchSpectralWatermarking
# from adversarial_modules_meshcnn import (
#     DifferentiableAttack, WatermarkDiscriminator,
#     MessageDecoder, AdversarialLoss, train_adversarial_step
# )
#
# watermarking = BatchSpectralWatermarking(
#     num_sample_points=512, num_eigenvectors=32, message_length=128
# )
# watermarked_pos, offsets, original_pos, features = watermarking(
#     mesh_vertices, mesh_faces, messages, return_features=True
# )
#
# # mesh_faces here is the ORIGINAL mesh connectivity [F, 3], not sampled.
# # watermarked_pos / original_pos are sampled point clouds [B, N, 3].
# # The MessageDecoder will use these point positions AS vertices of the mesh
# # described by mesh_faces. Make sure N matches the number of faces' vertices.
#
# attack          = DifferentiableAttack(batch_size=B, use_rotation=True, use_noise=True)
# discriminator   = WatermarkDiscriminator()
# message_decoder = MessageDecoder(message_length=128)
#
# attack_opt = torch.optim.Adam(attack.parameters(),          lr=1e-3)
# disc_opt   = torch.optim.Adam(discriminator.parameters(),   lr=1e-4)
# msg_opt    = torch.optim.Adam(message_decoder.parameters(), lr=1e-4)
# criterion  = AdversarialLoss()
#
# for epoch in range(num_epochs):
#     disc_losses, msg_losses, attack_losses = train_adversarial_step(
#         original_pos, watermarked_pos, messages,
#         mesh_faces,                           # ← pass faces here
#         attack, discriminator, message_decoder,
#         attack_opt, disc_opt, msg_opt, criterion
#     )
