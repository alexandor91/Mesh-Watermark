import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, knn_graph, global_mean_pool, global_max_pool
from torch_geometric.utils import get_laplacian, to_dense_adj
from torch_scatter import scatter_mean, scatter_add
import numpy as np
from scipy.sparse.linalg import eigsh
from scipy import sparse as sp

"""
Integrated Spectral Mesh Watermarking with Three Eigenvector Calculation Methods

Pipeline:
1. Input: Mesh → Downsample to 4096 points from mesh faces
2-3. Laplacian-Beltrami + Spectral Decomposition (THREE OPTIONS):
     Option A: Sparse eigendecomposition (scipy.sparse.linalg.eigsh) - EXACT
     Option B: Learnable GCN approximation - FAST, DIFFERENTIABLE
     Option C: Dense full eigendecomposition - BASELINE (slow)
4. Message Encoding: CLIP/Text Encoder → Binary {-1,+1}
5. DSS Embedding: Map message to mid-spectral frequencies
6. Decoder: Modified spectral features → vertex offsets (with threshold)
7. Discriminator: Real vs Watermarked classification
8. Losses: Reconstruction + Spectral + Adversarial
"""


def sample_points_from_mesh(mesh_vertices, mesh_faces, num_points=4096):
    """
    Uniformly sample points from mesh surface
    
    Args:
        mesh_vertices: [V, 3] mesh vertex positions
        mesh_faces: [F, 3] mesh face indices
        num_points: number of points to sample
    Returns:
        sampled_points: [num_points, 3] sampled point coordinates
        sampled_indices: [num_points] indices of nearest vertices
    """
    import trimesh
    
    # Create trimesh object
    mesh = trimesh.Trimesh(
        vertices=mesh_vertices.cpu().numpy(),
        faces=mesh_faces.cpu().numpy()
    )
    
    # Sample points from surface
    points, face_indices = trimesh.sample.sample_surface_even(mesh, num_points)
    
    # Get nearest vertex indices for each sampled point
    # This helps maintain correspondence with original mesh
    from scipy.spatial import cKDTree
    tree = cKDTree(mesh_vertices.cpu().numpy())
    _, sampled_indices = tree.query(points)
    
    sampled_points = torch.tensor(points, dtype=torch.float32, device=mesh_vertices.device)
    sampled_indices = torch.tensor(sampled_indices, dtype=torch.long, device=mesh_vertices.device)
    
    return sampled_points, sampled_indices


class LaplacianBeltramiOperator(nn.Module):
    """
    Compute normalized Laplacian-Beltrami operator from point cloud
    L = D^(-1/2) * (D - A) * D^(-1/2)
    """
    def __init__(self, k_neighbors=8):
        super().__init__()
        self.k_neighbors = k_neighbors
    
    def forward(self, pos, edge_index=None, num_nodes=None):
        """
        Args:
            pos: [N, 3] point positions
            edge_index: [2, E] optional pre-computed edges
            num_nodes: number of points
        Returns:
            edge_index: [2, E] Laplacian edges
            edge_weight: [E] Laplacian edge weights
        """
        if num_nodes is None:
            num_nodes = pos.size(0)
        
        # If no edges provided, construct kNN graph
        if edge_index is None:
            edge_index = knn_graph(pos, k=self.k_neighbors, batch=None, loop=False)
        
        # Compute normalized Laplacian
        edge_idx, edge_wt = get_laplacian(
            edge_index, 
            normalization='sym',  # Symmetric normalization
            num_nodes=num_nodes
        )
        
        return edge_idx, edge_wt


# ============================================================================
# OPTION A: Sparse Eigendecomposition (scipy.sparse.linalg.eigsh)
# ============================================================================

class SparseEigendecomposition(nn.Module):
    """
    Option A: Use scipy sparse eigendecomposition
    Pros: Exact, fast for k << N, industry standard
    Cons: Not differentiable, requires scipy
    """
    def __init__(self, num_eigenpairs=64):
        super().__init__()
        self.num_eigenpairs = num_eigenpairs
    
    def forward(self, pos, edge_index, edge_weight, batch):
        """
        Args:
            pos: [N, 3] point positions
            edge_index: [2, E] Laplacian edges
            edge_weight: [E] Laplacian edge weights
            batch: [N] batch assignment
        Returns:
            eigenvectors: [N, K] exact eigenvectors Φ
            eigenvalues: [B, K] exact eigenvalues Λ
        """
        device = pos.device
        N = pos.size(0)
        K = min(self.num_eigenpairs, N - 2)
        
        # Convert to scipy sparse matrix
        indices = edge_index.cpu().numpy()
        values = edge_weight.cpu().numpy()
        
        lap_sparse = sp.coo_matrix(
            (values, (indices[0], indices[1])),
            shape=(N, N)
        ).tocsr()
        
        # Compute k smallest eigenvalues/vectors
        try:
            eigenvalues_np, eigenvectors_np = eigsh(
                lap_sparse,
                k=K,
                which='SM',  # Smallest magnitude
                return_eigenvectors=True,
                tol=1e-6,
                maxiter=1000
            )
        except Exception as e:
            print(f"Warning: Sparse eigen failed: {e}, using zeros")
            eigenvalues_np = np.zeros(K)
            eigenvectors_np = np.zeros((N, K))
        
        # Convert back to torch
        eigenvectors = torch.tensor(eigenvectors_np, dtype=torch.float32, device=device)
        eigenvalues = torch.tensor(eigenvalues_np, dtype=torch.float32, device=device)
        
        # Handle batching (for single batch, just unsqueeze)
        unique_batches = torch.unique(batch)
        B = len(unique_batches)
        eigenvalues = eigenvalues.unsqueeze(0).expand(B, -1)  # [B, K]
        
        return eigenvectors, eigenvalues


# ============================================================================
# OPTION B: Learnable GCN Approximation
# ============================================================================

class LearnableSpectralDecomposition(nn.Module):
    """
    Option B: Learn eigenvectors and eigenvalues via GCN
    Pros: Differentiable, fast inference, end-to-end trainable
    Cons: Approximate, requires training
    """
    def __init__(self, input_dim, hidden_dims, num_eigenpairs):
        super().__init__()
        self.num_eigenpairs = num_eigenpairs
        
        # Multi-layer GCN for spectral feature extraction
        self.gcn_layers = nn.ModuleList()
        dims = [input_dim] + hidden_dims
        for i in range(len(dims) - 1):
            self.gcn_layers.append(GCNConv(dims[i], dims[i+1]))
        
        self.bn_layers = nn.ModuleList([
            nn.BatchNorm1d(d) for d in hidden_dims
        ])
        
        # Eigenvector prediction
        self.eigenvector_head = nn.Sequential(
            nn.Linear(dims[-1], dims[-1]),
            nn.ReLU(),
            nn.Linear(dims[-1], num_eigenpairs)
        )
        
        # Eigenvalue prediction
        self.eigenvalue_head = nn.Sequential(
            nn.Linear(dims[-1] * 2, dims[-1]),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(dims[-1], dims[-1] // 2),
            nn.ReLU(),
            nn.Linear(dims[-1] // 2, num_eigenpairs),
            nn.Softplus()
        )
        
    def forward(self, x, edge_index, batch):
        """
        Args:
            x: [N, input_dim] vertex features
            edge_index: [2, E] Laplacian edges
            batch: [N] batch assignment
        Returns:
            eigenvectors: [N, K] learned spectral basis Φ
            eigenvalues: [B, K] learned frequencies Λ
        """
        # Extract features through GCN layers
        h = x
        for i, (gcn, bn) in enumerate(zip(self.gcn_layers, self.bn_layers)):
            h = gcn(h, edge_index)
            h = bn(h)
            h = F.relu(h)
            if i < len(self.gcn_layers) - 1:
                h = F.dropout(h, p=0.1, training=self.training)
        
        # Predict eigenvectors
        eigenvectors = self.eigenvector_head(h)  # [N, K]
        
        # Orthogonalize
        eigenvectors = self.gram_schmidt_batch(eigenvectors, batch)
        
        # Predict eigenvalues
        h_mean = global_mean_pool(h, batch)
        h_max = global_max_pool(h, batch)
        h_global = torch.cat([h_mean, h_max], dim=-1)
        
        eigenvalues = self.eigenvalue_head(h_global)  # [B, K]
        eigenvalues, _ = torch.sort(eigenvalues, dim=-1)
        
        return eigenvectors, eigenvalues
    
    def gram_schmidt_batch(self, vectors, batch):
        """Approximate Gram-Schmidt per batch"""
        return F.normalize(vectors, p=2, dim=0)


# ============================================================================
# OPTION C: Dense Full Eigendecomposition
# ============================================================================

class DenseEigendecomposition(nn.Module):
    """
    Option C: Dense full eigendecomposition (baseline)
    Pros: Exact, simple implementation
    Cons: Slow O(N³), not practical for N > 2000
    """
    def __init__(self, num_eigenpairs=64):
        super().__init__()
        self.num_eigenpairs = num_eigenpairs
    
    def forward(self, pos, edge_index, edge_weight, batch):
        """
        Args:
            pos: [N, 3] point positions
            edge_index: [2, E] Laplacian edges
            edge_weight: [E] Laplacian edge weights
            batch: [N] batch assignment
        Returns:
            eigenvectors: [N, K] exact eigenvectors Φ
            eigenvalues: [B, K] exact eigenvalues Λ
        """
        device = pos.device
        N = pos.size(0)
        K = min(self.num_eigenpairs, N)
        
        # Convert to dense matrix
        lap_dense = to_dense_adj(
            edge_index,
            edge_attr=edge_weight,
            max_num_nodes=N
        )[0].cpu().numpy()
        
        # Full eigendecomposition
        eigenvalues_np, eigenvectors_np = np.linalg.eigh(lap_dense)
        
        # Take first K
        eigenvalues_np = eigenvalues_np[:K]
        eigenvectors_np = eigenvectors_np[:, :K]
        
        # Convert to torch
        eigenvectors = torch.tensor(eigenvectors_np, dtype=torch.float32, device=device)
        eigenvalues = torch.tensor(eigenvalues_np, dtype=torch.float32, device=device)
        
        # Handle batching
        unique_batches = torch.unique(batch)
        B = len(unique_batches)
        eigenvalues = eigenvalues.unsqueeze(0).expand(B, -1)
        
        return eigenvectors, eigenvalues


# ============================================================================
# Rest of the pipeline (unchanged from original)
# ============================================================================

class MessageEncoder(nn.Module):
    """Encode message to binary sequence"""
    def __init__(self, encoder_dim=512, message_length=128, use_clip=False):
        super().__init__()
        self.message_length = message_length
        self.use_clip = use_clip
        
        if use_clip:
            try:
                import clip
                self.clip_model, _ = clip.load("ViT-B/32", device="cpu")
                for param in self.clip_model.parameters():
                    param.requires_grad = False
                encoder_dim = 512
            except:
                print("CLIP not available, using custom encoder")
                self.use_clip = False
        
        self.to_binary = nn.Sequential(
            nn.Linear(encoder_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, message_length),
            nn.Tanh()
        )
    
    def forward(self, message_input):
        if self.use_clip and isinstance(message_input, str):
            import clip
            text_tokens = clip.tokenize([message_input])
            with torch.no_grad():
                text_features = self.clip_model.encode_text(text_tokens)
            embedding = text_features.float()
        else:
            embedding = message_input
        
        binary_message = self.to_binary(embedding)
        return binary_message


class DSSSpectralEmbedding(nn.Module):
    """Discrete Spread Spectrum embedding"""
    def __init__(self, spectral_dim, message_length, embedding_strength=0.05):
        super().__init__()
        self.spectral_dim = spectral_dim
        self.message_length = message_length
        self.base_strength = embedding_strength
        
        self.pn_generator = nn.Sequential(
            nn.Linear(message_length, 128),
            nn.Tanh(),
            nn.Linear(128, spectral_dim),
            nn.Tanh()
        )
        
        self.message_mapper = nn.Sequential(
            nn.Linear(message_length, 64),
            nn.ReLU(),
            nn.Linear(64, spectral_dim)
        )
        
        self.strength_net = nn.Sequential(
            nn.Linear(spectral_dim, 64),
            nn.ReLU(),
            nn.Linear(64, spectral_dim),
            nn.Sigmoid()
        )
        
        self.freq_weights = nn.Parameter(torch.ones(spectral_dim))
    
    def get_mid_spectral_mask(self, K, device):
        mask = torch.zeros(K, device=device)
        start_idx = K // 4
        end_idx = 3 * K // 4
        mask[start_idx:end_idx] = 1.0
        return mask
    
    def forward(self, eigenvectors, eigenvalues, binary_message):
        N, K = eigenvectors.shape
        B, M = binary_message.shape
        device = eigenvectors.device
        
        pn_sequence = self.pn_generator(binary_message)
        message_spectral = self.message_mapper(binary_message)
        watermark_spectral = message_spectral * pn_sequence
        
        mid_mask = self.get_mid_spectral_mask(K, device)
        freq_weights = torch.sigmoid(self.freq_weights) * mid_mask
        
        eigenvector_energy = torch.mean(eigenvectors ** 2, dim=0)
        adaptive_strength = self.strength_net(eigenvector_energy.unsqueeze(0))
        alpha = self.base_strength * adaptive_strength
        
        watermark_expanded = watermark_spectral.unsqueeze(1)
        alpha_expanded = alpha.unsqueeze(1)
        freq_weights_expanded = freq_weights.unsqueeze(0).unsqueeze(0)
        eigenvectors_expanded = eigenvectors.unsqueeze(0)
        
        modulation = 1.0 + alpha_expanded * watermark_expanded * freq_weights_expanded
        modified_eigenvectors = eigenvectors_expanded * modulation
        
        return modified_eigenvectors[0]


class SpectralToSpatialDecoder(nn.Module):
    """Decode spectral features to vertex offsets"""
    def __init__(self, spectral_dim, hidden_dim, offset_threshold=0.001):
        super().__init__()
        self.offset_threshold = nn.Parameter(torch.tensor(offset_threshold))
        
        self.decoder = nn.Sequential(
            nn.Linear(spectral_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 3)
        )
        
        self.offset_scale = nn.Parameter(torch.tensor(0.01))
    
    def forward(self, modified_eigenvectors):
        offsets_raw = self.decoder(modified_eigenvectors)
        offsets = torch.tanh(offsets_raw) * torch.abs(self.offset_scale)
        
        offset_magnitude = torch.norm(offsets, dim=-1, keepdim=True)
        threshold_mask = (offset_magnitude > torch.abs(self.offset_threshold)).float()
        offsets = offsets * threshold_mask
        
        return offsets


# Discriminator removed - using regularization losses instead


# ============================================================================
# Main Watermarking System with Three Options
# ============================================================================

class SpectralMeshWatermarkingSystem(nn.Module):
    """
    Complete watermarking system with THREE eigenvector calculation options
    """
    def __init__(self,
                 eigen_method='sparse',  # 'sparse', 'learnable', or 'dense'
                 num_sample_points=4096,
                 k_neighbors=8,
                 input_dim=3,
                 gcn_hidden_dims=[64, 128, 256],
                 num_eigenpairs=64,
                 message_length=128,
                 encoder_dim=512,
                 embedding_strength=0.05,
                 decoder_hidden_dim=128,
                 offset_threshold=0.001,
                 use_clip=False):
        super().__init__()
        
        self.eigen_method = eigen_method
        self.num_sample_points = num_sample_points
        
        # Laplacian-Beltrami operator
        self.laplacian_op = LaplacianBeltramiOperator(k_neighbors=k_neighbors)
        
        # Initialize appropriate eigendecomposition method
        if eigen_method == 'sparse':
            print("Using OPTION A: Sparse Eigendecomposition (scipy)")
            self.spectral_decomp = SparseEigendecomposition(num_eigenpairs)
        elif eigen_method == 'learnable':
            print("Using OPTION B: Learnable GCN Approximation")
            self.spectral_decomp = LearnableSpectralDecomposition(
                input_dim, gcn_hidden_dims, num_eigenpairs
            )
        elif eigen_method == 'dense':
            print("Using OPTION C: Dense Full Eigendecomposition")
            self.spectral_decomp = DenseEigendecomposition(num_eigenpairs)
        else:
            raise ValueError(f"Unknown eigen_method: {eigen_method}")
        
        # Message encoder
        self.message_encoder = MessageEncoder(
            encoder_dim, message_length, use_clip
        )
        
        # DSS spectral embedding
        self.dss_embedding = DSSSpectralEmbedding(
            num_eigenpairs, message_length, embedding_strength
        )
        
        # Spectral to spatial decoder
        self.decoder = SpectralToSpatialDecoder(
            num_eigenpairs, decoder_hidden_dim, offset_threshold
        )
    
    def forward(self, mesh_vertices, mesh_faces, message_input, 
                batch=None, return_spectral=False):
        """
        Args:
            mesh_vertices: [V, 3] mesh vertex positions
            mesh_faces: [F, 3] mesh face indices
            message_input: text or embedding [B, encoder_dim]
            batch: [N] batch assignment
            return_spectral: whether to return spectral features
        Returns:
            watermarked_pos: [N, 3] watermarked point positions
            offsets: [N, 3] vertex offsets
            sampled_pos: [N, 3] original sampled positions
            (optional) spectral_data: dict with eigenvectors, eigenvalues
        """
        # Step 1: Downsample mesh to fixed number of points
        sampled_pos, sampled_indices = sample_points_from_mesh(
            mesh_vertices, mesh_faces, self.num_sample_points
        )
        
        num_nodes = sampled_pos.size(0)
        
        if batch is None:
            batch = torch.zeros(num_nodes, dtype=torch.long, device=sampled_pos.device)
        
        # Step 2: Compute Laplacian-Beltrami operator (kNN graph + Laplacian)
        lap_edge_index, lap_edge_weight = self.laplacian_op(
            sampled_pos, num_nodes=num_nodes
        )
        
        # Step 3: Spectral decomposition (THREE OPTIONS)
        if self.eigen_method == 'sparse':
            # Option A: Sparse eigendecomposition
            eigenvectors, eigenvalues = self.spectral_decomp(
                sampled_pos, lap_edge_index, lap_edge_weight, batch
            )
        elif self.eigen_method == 'learnable':
            # Option B: Learnable GCN approximation
            eigenvectors, eigenvalues = self.spectral_decomp(
                sampled_pos, lap_edge_index, batch
            )
        elif self.eigen_method == 'dense':
            # Option C: Dense eigendecomposition
            eigenvectors, eigenvalues = self.spectral_decomp(
                sampled_pos, lap_edge_index, lap_edge_weight, batch
            )
        
        # Step 4: Encode message to binary sequence
        binary_message = self.message_encoder(message_input)
        
        # Step 5: DSS embedding into mid-spectral frequencies
        modified_eigenvectors = self.dss_embedding(
            eigenvectors, eigenvalues, binary_message
        )
        
        # Step 6: Decode to vertex offsets (with threshold)
        offsets = self.decoder(modified_eigenvectors)
        
        # Step 7: Apply offsets
        watermarked_pos = sampled_pos + offsets
        
        if return_spectral:
            spectral_data = {
                'eigenvectors': eigenvectors,
                'eigenvalues': eigenvalues,
                'modified_eigenvectors': modified_eigenvectors,
                'binary_message': binary_message,
                'lap_edge_index': lap_edge_index,
                'sampled_indices': sampled_indices
            }
            return watermarked_pos, offsets, sampled_pos, spectral_data
        
        return watermarked_pos, offsets, sampled_pos


# Loss functions
class WatermarkingLoss(nn.Module):
    """
    Combined loss for watermarking WITHOUT discriminator
    Uses regularization constraints on offset magnitudes
    """
    def __init__(self, 
                 lambda_recon=1.0,
                 lambda_spectral=0.1,
                 lambda_offset_individual=0.5,
                 lambda_offset_total=0.1,
                 offset_individual_threshold=1e-6,
                 offset_total_threshold=1e-3):
        super().__init__()
        self.lambda_recon = lambda_recon
        self.lambda_spectral = lambda_spectral
        self.lambda_offset_individual = lambda_offset_individual
        self.lambda_offset_total = lambda_offset_total
        self.offset_individual_threshold = offset_individual_threshold
        self.offset_total_threshold = offset_total_threshold
    
    def reconstruction_loss(self, original_pos, watermarked_pos):
        """L2 distance between original and watermarked points"""
        return F.mse_loss(watermarked_pos, original_pos)
    
    def spectral_loss(self, eigenvalues):
        """Encourage proper eigenvalue distribution (sorted, positive)"""
        sorted_eigenvalues, _ = torch.sort(eigenvalues, dim=-1)
        order_loss = F.mse_loss(eigenvalues, sorted_eigenvalues)
        
        variance = torch.var(eigenvalues, dim=-1).mean()
        diversity_loss = 1.0 / (variance + 1e-6)
        
        return order_loss + 0.1 * diversity_loss
    
    def offset_individual_constraint_loss(self, offsets):
        """
        Constraint: ||offset_i|| < threshold for each point i
        Penalize individual offsets that exceed threshold
        """
        offset_norms = torch.norm(offsets, dim=-1)  # [N]
        
        # Penalize offsets exceeding individual threshold
        violations = F.relu(offset_norms - self.offset_individual_threshold)
        loss = torch.mean(violations ** 2)
        
        return loss
    
    def offset_total_constraint_loss(self, offsets):
        """
        Constraint: sum(||offset_i||) < threshold
        Penalize total magnitude of all offsets
        """
        offset_norms = torch.norm(offsets, dim=-1)  # [N]
        total_offset = torch.sum(offset_norms)
        
        # Penalize if total exceeds threshold
        violation = F.relu(total_offset - self.offset_total_threshold)
        loss = violation ** 2
        
        return loss
    
    def forward(self, original_pos, watermarked_pos, offsets, eigenvalues):
        """
        Compute total loss
        
        Args:
            original_pos: [N, 3] original sampled points
            watermarked_pos: [N, 3] watermarked points
            offsets: [N, 3] vertex offsets
            eigenvalues: [B, K] predicted eigenvalues
        Returns:
            dict of losses
        """
        loss_recon = self.reconstruction_loss(original_pos, watermarked_pos)
        loss_spectral = self.spectral_loss(eigenvalues)
        loss_offset_individual = self.offset_individual_constraint_loss(offsets)
        loss_offset_total = self.offset_total_constraint_loss(offsets)
        
        # Total loss
        loss_total = (
            self.lambda_recon * loss_recon +
            self.lambda_spectral * loss_spectral +
            self.lambda_offset_individual * loss_offset_individual +
            self.lambda_offset_total * loss_offset_total
        )
        
        # Compute statistics for monitoring
        offset_norms = torch.norm(offsets, dim=-1)
        max_offset = torch.max(offset_norms)
        mean_offset = torch.mean(offset_norms)
        total_offset = torch.sum(offset_norms)
        
        return {
            'total': loss_total,
            'reconstruction': loss_recon,
            'spectral': loss_spectral,
            'offset_individual': loss_offset_individual,
            'offset_total': loss_offset_total,
            # Statistics (not used in backprop)
            'max_offset_norm': max_offset,
            'mean_offset_norm': mean_offset,
            'total_offset_norm': total_offset
        }


# ============================================================================
# Example Usage with Three Options
# ============================================================================

if __name__ == "__main__":
    import time
    
    print("="*80)
    print("SPECTRAL MESH WATERMARKING WITH THREE EIGENVECTOR METHODS")
    print("="*80)
    
    # Create synthetic mesh
    import trimesh
    mesh = trimesh.creation.icosphere(subdivisions=3)
    mesh_vertices = torch.tensor(mesh.vertices, dtype=torch.float32)
    mesh_faces = torch.tensor(mesh.faces, dtype=torch.long)
    
    print(f"\nInput mesh: {mesh_vertices.shape[0]} vertices, {mesh_faces.shape[0]} faces")
    
    # Message
    message = torch.randn(1, 512)
    
    # Test all three methods
    methods = ['sparse', 'learnable', 'dense']
    
    for method in methods:
        print(f"\n{'='*80}")
        print(f"Testing Method: {method.upper()}")
        print(f"{'='*80}")
        
        # Initialize system
        system = SpectralMeshWatermarkingSystem(
            eigen_method=method,
            num_sample_points=4096,
            k_neighbors=8,
            gcn_hidden_dims=[64, 128, 256],
            num_eigenpairs=64,
            message_length=128,
            encoder_dim=512,
            embedding_strength=0.05,
            decoder_hidden_dim=128,
            offset_threshold=0.001,
            use_clip=False
        )
        
        # Forward pass with timing
        start_time = time.time()
        
        watermarked_pos, offsets, sampled_pos, spectral_data = system(
            mesh_vertices, mesh_faces, message, return_spectral=True
        )
        
        elapsed = time.time() - start_time
        
        # Results
        print(f"\nResults:")
        print(f"  Time: {elapsed:.4f} seconds")
        print(f"  Sampled points: {sampled_pos.shape}")
        print(f"  Watermarked points: {watermarked_pos.shape}")
        print(f"  Offsets: {offsets.shape}")
        print(f"  Non-zero offsets: {(torch.norm(offsets, dim=-1) > 0).sum().item()}/{offsets.size(0)}")
        print(f"  Eigenvectors: {spectral_data['eigenvectors'].shape}")
        print(f"  Eigenvalues: {spectral_data['eigenvalues'].shape}")
        print(f"  First 5 eigenvalues: {spectral_data['eigenvalues'][0, :5].cpu().numpy()}")
        print(f"  Average offset magnitude: {torch.