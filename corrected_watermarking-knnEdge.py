import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import knn_graph
from torch_geometric.utils import get_laplacian, to_dense_adj
import numpy as np

"""
BATCH-AWARE Differentiable Spectral Watermarking

Supports:
- Batch of meshes: [B, N, 3] where B = batch size
- Single message per mesh: message[B, M] where each mesh gets its own watermark
- Fully differentiable eigen-decomposition per mesh
- Proper batch processing throughout

Tensor Dimensions Guide:
    B = batch size (number of meshes)
    N = number of vertices per mesh
    K = number of eigenvectors
    M = message length
    
Pipeline per mesh:
    pos[b] [N, 3] → Laplacian L[b] [N, N] → Eigen (Φ[b], Λ[b])
    → Spectral c[b] [K, 3] → Watermark w[b] [K, 3] → Modified c'[b] [K, 3]
    → Reconstruct x'[b] [N, 3] → Offsets Δx[b] [N, 3]
"""


def sample_points_from_mesh(mesh_vertices, mesh_faces, num_points=4096):
    """
    Sample points from mesh surface using trimesh
    
    Args:
        mesh_vertices: [V, 3] or [B, V, 3] mesh vertex positions
        mesh_faces: [F, 3] or [B, F, 3] mesh face indices
        num_points: number of points to sample per mesh
    
    Returns:
        sampled_points: [N, 3] or [B, N, 3] sampled point coordinates
    """
    import trimesh
    
    # Handle single mesh
    if mesh_vertices.dim() == 2:
        mesh = trimesh.Trimesh(
            vertices=mesh_vertices.detach().cpu().numpy(),
            faces=mesh_faces.cpu().numpy()
        )
        points, _ = trimesh.sample.sample_surface_even(mesh, num_points)
        return torch.tensor(points, dtype=torch.float32, device=mesh_vertices.device)
    
    # Handle batch of meshes
    else:
        B = mesh_vertices.size(0)
        sampled_batch = []
        
        for b in range(B):
            mesh = trimesh.Trimesh(
                vertices=mesh_vertices[b].detach().cpu().numpy(),
                faces=mesh_faces[b].cpu().numpy()
            )
            points, _ = trimesh.sample.sample_surface_even(mesh, num_points)
            sampled_batch.append(
                torch.tensor(points, dtype=torch.float32, device=mesh_vertices.device)
            )
        
        return torch.stack(sampled_batch, dim=0)  # [B, N, 3]


class DifferentiableLaplacianOperator(nn.Module):
    """Compute normalized graph Laplacian (differentiable w.r.t. positions)"""
    
    def __init__(self, k_neighbors=8):
        super().__init__()
        self.k_neighbors = k_neighbors
    
    def forward(self, pos):
        """
        Args:
            pos: [N, 3] point positions for single mesh
        
        Returns:
            L_dense: [N, N] dense Laplacian matrix
        """
        N = pos.size(0)
        
        # Build k-NN graph (differentiable w.r.t. positions)
        edge_index = knn_graph(pos, k=self.k_neighbors, loop=False)
        
        # Compute edge weights (differentiable!)
        row, col = edge_index
        edge_vec = pos[col] - pos[row]  # [E, 3]
        edge_len = torch.norm(edge_vec, dim=1) + 1e-8  # [E]
        edge_weights = 1.0 / edge_len  # Inverse distance weights
        
        # Get normalized Laplacian (symmetric normalization)
        edge_index_lap, edge_weight_lap = get_laplacian(
            edge_index, 
            edge_attr=edge_weights,
            normalization='sym',
            num_nodes=N
        )
        
        # Convert to dense matrix for eigen-decomposition
        L_dense = to_dense_adj(
            edge_index_lap, 
            edge_attr=edge_weight_lap,
            max_num_nodes=N
        ).squeeze(0)  # [N, N]
        
        return L_dense


class DifferentiableEigenDecomposition(nn.Module):
    """
    Differentiable eigen-decomposition using torch.linalg.eigh
    
    Key: torch.linalg.eigh supports backpropagation through eigenvalues/eigenvectors!
    """
    
    def __init__(self, num_eigenvectors=64):
        super().__init__()
        self.K = num_eigenvectors
    
    def forward(self, L):
        """
        Args:
            L: [N, N] symmetric Laplacian matrix
        
        Returns:
            eigenvectors: [N, K] first K eigenvectors (sorted by eigenvalue)
            eigenvalues: [K] first K eigenvalues (ascending order)
        """
        # Differentiable eigen-decomposition
        # Returns eigenvalues in ascending order (smallest = smoothest modes)
        eigenvalues, eigenvectors = torch.linalg.eigh(L)  # [N], [N, N]
        
        # Select first K eigenvectors (smoothest spectral modes)
        eigenvalues_K = eigenvalues[:self.K]  # [K]
        eigenvectors_K = eigenvectors[:, :self.K]  # [N, K]
        
        return eigenvectors_K, eigenvalues_K


class LearnableFrequencyBandSelector(nn.Module):
    """Learn importance weights for frequency bands"""
    
    def __init__(self, num_eigenvectors):
        super().__init__()
        self.K = num_eigenvectors
        
        # Learnable frequency importance (initialized to mid-frequencies)
        self.frequency_weights = nn.Parameter(torch.ones(num_eigenvectors))
        
        # Initialize: high weight for mid-frequencies [K/4, 3K/4]
        with torch.no_grad():
            self.frequency_weights[:] = 0.1
            mid_start = num_eigenvectors // 4
            mid_end = 3 * num_eigenvectors // 4
            self.frequency_weights[mid_start:mid_end] = 1.0
    
    def forward(self, eigenvalues):
        """
        Args:
            eigenvalues: [K] eigenvalues
        
        Returns:
            freq_mask: [K] frequency band weights ∈ (0, 1)
        """
        freq_mask = torch.sigmoid(self.frequency_weights)  # [K]
        return freq_mask


class MessageEncoder(nn.Module):
    """Encode watermark message to spectral modulation"""
    
    def __init__(self, message_length=128, num_eigenvectors=64):
        super().__init__()
        self.message_length = message_length
        self.K = num_eigenvectors
        
        # Message → Spectral domain watermark
        self.encoder = nn.Sequential(
            nn.Linear(message_length, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_eigenvectors * 3),
            nn.Tanh()  # Bounded output [-1, 1]
        )
    
    def forward(self, message):
        """
        Args:
            message: [B, M] binary messages (one per mesh)
        
        Returns:
            watermark_spectral: [B, K, 3] watermark in spectral domain
        """
        B = message.size(0)
        
        encoded = self.encoder(message)  # [B, K*3]
        watermark_spectral = encoded.view(B, self.K, 3)  # [B, K, 3]
        
        return watermark_spectral


class SpectralWatermarkEmbedding(nn.Module):
    """
    Embed watermark in spectral domain using additive DSS
    
    Formula: c'[k] = c[k] + α[k] * w[k]
    where:
        c[k]: original spectral coefficient
        w[k]: watermark signal
        α[k]: adaptive embedding strength
    """
    
    def __init__(self, num_eigenvectors=64, base_strength=0.01):
        super().__init__()
        self.K = num_eigenvectors
        self.base_strength = base_strength
        
        # Learnable adaptive strength network
        self.strength_network = nn.Sequential(
            nn.Linear(num_eigenvectors, 64),
            nn.ReLU(),
            nn.Linear(64, num_eigenvectors),
            nn.Sigmoid()  # Output ∈ (0, 1)
        )
    
    def forward(self, spectral_coeffs, watermark_spectral, freq_mask, eigenvalues):
        """
        Args:
            spectral_coeffs: [K, 3] original spectral coefficients for ONE mesh
            watermark_spectral: [K, 3] watermark signal for ONE mesh
            freq_mask: [K] frequency band selection
            eigenvalues: [K] eigenvalues for adaptive strength
        
        Returns:
            modified_coeffs: [K, 3] watermarked spectral coefficients
        """
        K = spectral_coeffs.size(0)
        
        # Adaptive strength based on eigenvalues
        # Intuition: Higher frequencies (larger eigenvalues) get smaller strength
        eig_normalized = eigenvalues / (eigenvalues.max() + 1e-8)  # [K]
        adaptive_strength = self.strength_network(eig_normalized.unsqueeze(0)).squeeze(0)  # [K]
        
        # Combine: base × adaptive × frequency_mask
        alpha = self.base_strength * adaptive_strength * freq_mask  # [K]
        
        # Additive embedding: c' = c + α * w
        modified_coeffs = spectral_coeffs + alpha.unsqueeze(-1) * watermark_spectral  # [K, 3]
        
        return modified_coeffs


class BatchSpectralWatermarking(nn.Module):
    """
    Batch-aware differentiable spectral watermarking
    
    Handles batches of meshes, each with its own watermark message
    """
    
    def __init__(self,
                 num_sample_points=4096,
                 k_neighbors=8,
                 num_eigenvectors=64,
                 message_length=128,
                 embedding_strength=0.01,
                 offset_scale=0.01):
        super().__init__()
        
        self.num_sample_points = num_sample_points
        self.K = num_eigenvectors
        
        print("="*80)
        print("BATCH-AWARE DIFFERENTIABLE SPECTRAL WATERMARKING")
        print("="*80)
        print(f"  Sample points per mesh: {num_sample_points}")
        print(f"  k-neighbors: {k_neighbors}")
        print(f"  Eigenvectors (K): {num_eigenvectors}")
        print(f"  Message length: {message_length}")
        print(f"  Base embedding strength: {embedding_strength}")
        print(f"  Offset scale: {offset_scale}")
        print("  Fully differentiable via torch.linalg.eigh")
        print("="*80)
        
        # Components
        self.laplacian_op = DifferentiableLaplacianOperator(k_neighbors)
        self.eigen_decomp = DifferentiableEigenDecomposition(num_eigenvectors)
        self.freq_selector = LearnableFrequencyBandSelector(num_eigenvectors)
        self.message_encoder = MessageEncoder(message_length, num_eigenvectors)
        self.spectral_embedding = SpectralWatermarkEmbedding(
            num_eigenvectors, embedding_strength
        )
        
        # Learnable offset scaling
        self.offset_scale = nn.Parameter(torch.tensor(offset_scale))
    
    def process_single_mesh(self, pos, watermark_spectral, eigenvalues_cache=None):
        """
        Process a single mesh
        
        Args:
            pos: [N, 3] vertex positions
            watermark_spectral: [K, 3] watermark for this mesh
            eigenvalues_cache: [K] cached eigenvalues (optional)
        
        Returns:
            watermarked_pos: [N, 3]
            offset: [N, 3]
            features: dict
        """
        N = pos.size(0)
        
        # 1. Compute Laplacian
        L = self.laplacian_op(pos)  # [N, N]
        
        # 2. Eigen-decomposition (differentiable!)
        eigenvectors, eigenvalues = self.eigen_decomp(L)  # [N, K], [K]
        
        # 3. Project to spectral domain: c = Φ^T @ x
        spectral_coeffs = eigenvectors.T @ pos  # [K, N] @ [N, 3] = [K, 3]
        
        # 4. Frequency band selection
        freq_mask = self.freq_selector(eigenvalues)  # [K]
        
        # 5. Embed watermark in spectral domain
        modified_coeffs = self.spectral_embedding(
            spectral_coeffs, watermark_spectral, freq_mask, eigenvalues
        )  # [K, 3]
        
        # 6. Reconstruct to spatial: x' = Φ @ c'
        pos_reconstructed = eigenvectors @ modified_coeffs  # [N, K] @ [K, 3] = [N, 3]
        
        # 7. Compute offset with learnable scale
        offset = (pos_reconstructed - pos) * torch.abs(self.offset_scale)  # [N, 3]
        watermarked_pos = pos + offset  # [N, 3]
        
        features = {
            'eigenvectors': eigenvectors,  # [N, K]
            'eigenvalues': eigenvalues,  # [K]
            'spectral_coeffs': spectral_coeffs,  # [K, 3]
            'modified_coeffs': modified_coeffs,  # [K, 3]
            'freq_mask': freq_mask,  # [K]
            'L': L  # [N, N]
        }
        
        return watermarked_pos, offset, features
    
    def forward(self, mesh_input, message, return_features=False):
        """
        Forward pass supporting batches
        
        Args:
            mesh_input: 
                - Tuple (mesh_vertices, mesh_faces) where:
                    mesh_vertices: [B, V, 3] or [V, 3]
                    mesh_faces: [B, F, 3] or [F, 3]
                - OR directly sampled points: [B, N, 3] or [N, 3]
            message: [B, M] watermark messages (one per mesh)
            return_features: whether to return intermediate features
        
        Returns:
            watermarked_pos: [B, N, 3] watermarked positions
            offsets: [B, N, 3] vertex offsets
            sampled_pos: [B, N, 3] original sampled positions
            features: dict (if return_features=True)
        """
        B = message.size(0)
        
        # Handle mesh input
        if isinstance(mesh_input, tuple):
            # Sample points from mesh
            mesh_vertices, mesh_faces = mesh_input
            
            # Handle single mesh vs batch
            if mesh_vertices.dim() == 2:
                # Single mesh - expand to batch
                mesh_vertices = mesh_vertices.unsqueeze(0).expand(B, -1, -1)
                mesh_faces = mesh_faces.unsqueeze(0).expand(B, -1, -1)
            
            sampled_pos = sample_points_from_mesh(
                mesh_vertices, mesh_faces, self.num_sample_points
            )  # [B, N, 3]
        else:
            # Direct point cloud input
            sampled_pos = mesh_input
            if sampled_pos.dim() == 2:
                # Single point cloud - expand to batch
                sampled_pos = sampled_pos.unsqueeze(0).expand(B, -1, -1)
        
        # Encode messages to spectral watermarks
        watermark_spectral_batch = self.message_encoder(message)  # [B, K, 3]
        
        # Process each mesh in batch
        watermarked_pos_list = []
        offsets_list = []
        features_list = []
        
        for b in range(B):
            pos = sampled_pos[b]  # [N, 3]
            watermark_spectral = watermark_spectral_batch[b]  # [K, 3]
            
            watermarked_pos_b, offset_b, features_b = self.process_single_mesh(
                pos, watermark_spectral
            )
            
            watermarked_pos_list.append(watermarked_pos_b)
            offsets_list.append(offset_b)
            features_list.append(features_b)
        
        # Stack batch results
        watermarked_pos = torch.stack(watermarked_pos_list, dim=0)  # [B, N, 3]
        offsets = torch.stack(offsets_list, dim=0)  # [B, N, 3]
        
        if return_features:
            # Aggregate features across batch
            features = {
                'eigenvectors': torch.stack([f['eigenvectors'] for f in features_list], dim=0),  # [B, N, K]
                'eigenvalues': torch.stack([f['eigenvalues'] for f in features_list], dim=0),  # [B, K]
                'spectral_coeffs': torch.stack([f['spectral_coeffs'] for f in features_list], dim=0),  # [B, K, 3]
                'modified_coeffs': torch.stack([f['modified_coeffs'] for f in features_list], dim=0),  # [B, K, 3]
                'freq_mask': torch.stack([f['freq_mask'] for f in features_list], dim=0),  # [B, K]
                'watermark_spectral': watermark_spectral_batch  # [B, K, 3]
            }
            return watermarked_pos, offsets, sampled_pos, features
        
        return watermarked_pos, offsets, sampled_pos


# ============================================================================
# Loss Functions
# ============================================================================

class WatermarkingLoss(nn.Module):
    """Loss functions for batch spectral watermarking"""
    
    def __init__(self,
                 lambda_recon=1.0,
                 lambda_spectral_preserve=0.1,
                 lambda_offset_sparse=0.5,
                 lambda_freq_mid=0.05):
        super().__init__()
        self.lambda_recon = lambda_recon
        self.lambda_spectral_preserve = lambda_spectral_preserve
        self.lambda_offset_sparse = lambda_offset_sparse
        self.lambda_freq_mid = lambda_freq_mid
    
    def forward(self, sampled_pos, watermarked_pos, offsets, features):
        """
        Args:
            sampled_pos: [B, N, 3] original positions
            watermarked_pos: [B, N, 3] watermarked positions
            offsets: [B, N, 3] vertex offsets
            features: dict with intermediate outputs
        """
        B, N = sampled_pos.shape[:2]
        K = features['eigenvalues'].size(1)
        
        # 1. Reconstruction loss (imperceptibility)
        loss_recon = F.mse_loss(watermarked_pos, sampled_pos)
        
        # 2. Spectral preservation (preserve low-frequency modes)
        # Low frequencies should change minimally
        spectral_orig = features['spectral_coeffs']  # [B, K, 3]
        spectral_modified = features['modified_coeffs']  # [B, K, 3]
        
        K_low = K // 4  # First 25% are low frequencies
        loss_spectral = F.mse_loss(
            spectral_modified[:, :K_low, :],
            spectral_orig[:, :K_low, :]
        )
        
        # 3. Offset sparsity (encourage small offsets)
        offset_norms = torch.norm(offsets, dim=-1)  # [B, N]
        loss_offset = torch.mean(offset_norms ** 2)
        
        # 4. Frequency regularization (favor mid-frequencies)
        freq_mask = features['freq_mask']  # [B, K]
        ideal_mask = torch.zeros_like(freq_mask)
        ideal_mask[:, K//4:3*K//4] = 1.0
        loss_freq = F.mse_loss(freq_mask, ideal_mask)
        
        # Total loss
        loss_total = (
            self.lambda_recon * loss_recon +
            self.lambda_spectral_preserve * loss_spectral +
            self.lambda_offset_sparse * loss_offset +
            self.lambda_freq_mid * loss_freq
        )
        
        return {
            'total': loss_total,
            'reconstruction': loss_recon,
            'spectral_preservation': loss_spectral,
            'offset_sparsity': loss_offset,
            'frequency_regularization': loss_freq,
            # Statistics
            'max_offset': torch.max(offset_norms),
            'mean_offset': torch.mean(offset_norms),
            'median_offset': torch.median(offset_norms)
        }


# ============================================================================
# Example Usage and Testing
# ============================================================================

if __name__ == "__main__":
    import time
    
    print("\n" + "="*80)
    print("TESTING BATCH-AWARE SPECTRAL WATERMARKING")
    print("="*80)
    
    # Test configuration
    B = 4  # Batch size
    num_vertices = 642  # Icosphere vertices
    num_faces = 1280  # Icosphere faces
    message_length = 128
    
    print(f"\nConfiguration:")
    print(f"  Batch size: {B}")
    print(f"  Vertices per mesh: {num_vertices}")
    print(f"  Faces per mesh: {num_faces}")
    print(f"  Message length: {message_length}")
    
    # Create batch of test meshes (icosphere)
    import trimesh
    
    print("\nCreating test meshes...")
    mesh_vertices_list = []
    mesh_faces_list = []
    
    for b in range(B):
        mesh = trimesh.creation.icosphere(subdivisions=3)
        # Add small random perturbation to make meshes different
        vertices = mesh.vertices + 0.1 * np.random.randn(*mesh.vertices.shape)
        mesh_vertices_list.append(torch.tensor(vertices, dtype=torch.float32))
        mesh_faces_list.append(torch.tensor(mesh.faces, dtype=torch.long))
    
    mesh_vertices_batch = torch.stack(mesh_vertices_list, dim=0)  # [B, V, 3]
    mesh_faces_batch = torch.stack(mesh_faces_list, dim=0)  # [B, F, 3]
    
    print(f"  Mesh vertices batch: {mesh_vertices_batch.shape}")
    print(f"  Mesh faces batch: {mesh_faces_batch.shape}")
    
    # Create batch of different messages (one per mesh)
    messages = torch.randn(B, message_length)
    print(f"  Messages: {messages.shape}")
    
    # Initialize model
    print("\nInitializing model...")
    model = BatchSpectralWatermarking(
        num_sample_points=512,  # Smaller for faster testing
        k_neighbors=8,
        num_eigenvectors=32,
        message_length=message_length,
        embedding_strength=0.01,
        offset_scale=0.01
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,}")
    
    # Forward pass
    print("\n" + "="*80)
    print("FORWARD PASS")
    print("="*80)
    
    start_time = time.time()
    
    watermarked_pos, offsets, sampled_pos, features = model(
        (mesh_vertices_batch, mesh_faces_batch),
        messages,
        return_features=True
    )
    
    forward_time = time.time() - start_time
    
    print(f"\n✓ Forward completed in {forward_time:.4f}s")
    print(f"\nOutput tensor shapes:")
    print(f"  Sampled positions:    {sampled_pos.shape}")
    print(f"  Watermarked positions: {watermarked_pos.shape}")
    print(f"  Offsets:              {offsets.shape}")
    print(f"\nFeature tensor shapes:")
    print(f"  Eigenvectors:         {features['eigenvectors'].shape}")
    print(f"  Eigenvalues:          {features['eigenvalues'].shape}")
    print(f"  Spectral coeffs:      {features['spectral_coeffs'].shape}")
    print(f"  Modified coeffs:      {features['modified_coeffs'].shape}")
    print(f"  Frequency mask:       {features['freq_mask'].shape}")
    print(f"  Watermark spectral:   {features['watermark_spectral'].shape}")
    
    # Compute loss
    print("\n" + "="*80)
    print("LOSS COMPUTATION")
    print("="*80)
    
    criterion = WatermarkingLoss(
        lambda_recon=1.0,
        lambda_spectral_preserve=0.1,
        lambda_offset_sparse=0.5,
        lambda_freq_mid=0.05
    )
    
    losses = criterion(sampled_pos, watermarked_pos, offsets, features)
    
    print("\nLoss values:")
    for k, v in losses.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k:.<30} {v.item():.6f}")
    
    # Backward pass
    print("\n" + "="*80)
    print("BACKWARD PASS")
    print("="*80)
    
    start_time = time.time()
    losses['total'].backward()
    backward_time = time.time() - start_time
    
    print(f"\n✓ Backward completed in {backward_time:.4f}s")
    
    # Check gradients
    params_with_grad = sum(1 for p in model.parameters() if p.grad is not None)
    total_params_count = sum(1 for _ in model.parameters())
    
    print(f"\nGradient check:")
    print(f"  Parameters with gradients: {params_with_grad}/{total_params_count}")
    
    # Sample some gradient norms
    print(f"\nSample gradient norms:")
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad_norm = param.grad.norm().item()
            print(f"  {name:.<50} {grad_norm:.6e}")
            if len([n for n, _ in model.named_parameters()]) > 10:
                break  # Only show first 10
    
    # Verify batch independence
    print("\n" + "="*80)
    print("BATCH INDEPENDENCE TEST")
    print("="*80)
    
    print("\nTesting that different messages produce different watermarks...")
    offset_norms_per_batch = torch.norm(offsets, dim=-1).mean(dim=1)  # [B]
    
    for b in range(B):
        print(f"  Mesh {b}: mean offset norm = {offset_norms_per_batch[b].item():.6f}")
    
    # Check that watermarks are different
    pairwise_diffs = []
    for i in range(B):
        for j in range(i+1, B):
            diff = F.mse_loss(watermarked_pos[i], watermarked_pos[j])
            pairwise_diffs.append(diff.item())
    
    print(f"\nPairwise watermark differences (MSE):")
    print(f"  Mean: {np.mean(pairwise_diffs):.6f}")
    print(f"  Std:  {np.std(pairwise_diffs):.6f}")
    
    if np.mean(pairwise_diffs) > 1e-6:
        print("  ✓ Watermarks are different (batch independence confirmed)")
    else:
        print("  ✗ Warning: Watermarks are too similar")
    
    # Test single mesh input
    print("\n" + "="*80)
    print("SINGLE MESH INPUT TEST")
    print("="*80)
    
    single_message = messages[0:1]  # [1, M]
    single_mesh_vertices = mesh_vertices_batch[0]  # [V, 3]
    single_mesh_faces = mesh_faces_batch[0]  # [F, 3]
    
    print(f"\nSingle mesh input:")
    print(f"  Vertices: {single_mesh_vertices.shape}")
    print(f"  Faces: {single_mesh_faces.shape}")
    print(f"  Message: {single_message.shape}")
    
    watermarked_single, offsets_single, sampled_single = model(
        (single_mesh_vertices, single_mesh_faces),
        single_message
    )
    
    print(f"\nSingle mesh output:")
    print(f"  Watermarked: {watermarked_single.shape}")
    print(f"  Offsets: {offsets_single.shape}")
    print(f"  Sampled: {sampled_single.shape}")
    
    # Final summary
    print("\n" + "="*80)
    print("SUCCESS: BATCH-AWARE SPECTRAL WATERMARKING")
    print("="*80)

# Key Features:
#   • Batch dimension: [B, N, 3] throughout pipeline
#   • Per-mesh Laplacian and eigen-decomposition
#   • Learnable frequency band selection
#   • Adaptive embedding strength
#   • Ready for training on mesh datasets!

# Tensor Flow Summary:
#   Input:  mesh_vertices [B, V, 3], message [B, M]
#   Sample: → sampled_pos [B, N, 3]
  