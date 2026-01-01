import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.utils import get_laplacian
from torch_scatter import scatter_mean
import math

"""
Mesh Watermarking via Spectral Domain Embedding

Mathematical Framework:
1. Laplacian-Beltrami Operator: L = D^(-1/2) * (D - A) * D^(-1/2)
   where D is degree matrix, A is adjacency matrix
   
2. Spectral Decomposition: L = Φ Λ Φ^T
   where Φ = [φ_0, φ_1, ..., φ_n] are eigenvectors (spectral basis)
         Λ = diag(λ_0, λ_1, ..., λ_n) are eigenvalues (frequencies)
   
3. Mid-Spectral Selection: Select eigenvectors φ_k where k ∈ [n/4, 3n/4]
   - Low frequencies (k < n/4): global shape (avoid to preserve geometry)
   - Mid frequencies (n/4 ≤ k ≤ 3n/4): local details (embed watermark here)
   - High frequencies (k > 3n/4): noise sensitive (avoid for robustness)

4. Discrete Spread Spectrum (DSS) Watermarking:
   For watermark message w = [w_1, w_2, ..., w_m] ∈ {-1, +1}^m
   
   Spreading: w_spread = w ⊗ PN
   where PN is pseudo-random noise sequence for spreading
   
   Embedding: Φ'_mid = Φ_mid + α * w_spread * Φ_mid
   where α is embedding strength
   
   Modified vertices: V' = Φ' * Λ * Φ'^T
"""

class SpectralDecomposition(nn.Module):
    """
    Learnable spectral decomposition module
    Approximates eigendecomposition via GCN + learning
    """
    def __init__(self, input_dim, hidden_dims, num_eigenpairs):
        super().__init__()
        self.num_eigenpairs = num_eigenpairs
        
        # GCN to extract spectral features
        self.gcn_layers = nn.ModuleList()
        dims = [input_dim] + hidden_dims
        for i in range(len(dims) - 1):
            self.gcn_layers.append(GCNConv(dims[i], dims[i+1]))
        
        # Predict eigenvectors (spectral basis)
        self.eigenvector_predictor = nn.Linear(dims[-1], num_eigenpairs)
        
        # Predict eigenvalues (frequencies)
        self.eigenvalue_mlp = nn.Sequential(
            nn.Linear(dims[-1], dims[-1] // 2),
            nn.ReLU(),
            nn.Linear(dims[-1] // 2, num_eigenpairs),
            nn.Softplus()  # Ensure positive eigenvalues
        )
    
    def forward(self, x, edge_index, batch):
        """
        Args:
            x: node features [N, input_dim]
            edge_index: edges [2, E]
            batch: batch assignment [N]
        Returns:
            eigenvectors: [N, num_eigenpairs] (spectral basis Φ)
            eigenvalues: [B, num_eigenpairs] (frequencies Λ)
        """
        # Extract features via GCN
        h = x
        for gcn in self.gcn_layers:
            h = F.relu(gcn(h, edge_index))
        
        # Predict eigenvectors (per-vertex spectral coordinates)
        eigenvectors = self.eigenvector_predictor(h)  # [N, K]
        
        # Orthogonalize eigenvectors (Gram-Schmidt approximation)
        eigenvectors = self.orthogonalize(eigenvectors)
        
        # Predict eigenvalues (global per batch)
        h_global = scatter_mean(h, batch, dim=0)  # [B, hidden_dim]
        eigenvalues = self.eigenvalue_mlp(h_global)  # [B, K]
        
        return eigenvectors, eigenvalues
    
    def orthogonalize(self, vectors):
        """Approximate orthogonalization via normalization"""
        # Simple L2 normalization per column
        return F.normalize(vectors, p=2, dim=0)

class WatermarkEncoder(nn.Module):
    """
    Encodes binary watermark message to spectral domain
    """
    def __init__(self, message_length, spectral_dim, pn_length=128):
        super().__init__()
        self.message_length = message_length
        self.spectral_dim = spectral_dim
        self.pn_length = pn_length
        
        # Learnable PN sequence generator
        self.pn_generator = nn.Linear(message_length, spectral_dim * pn_length)
        
        # Message to spectral encoding
        self.message_encoder = nn.Sequential(
            nn.Linear(message_length, 64),
            nn.Tanh(),
            nn.Linear(64, spectral_dim)
        )
    
    def generate_pn_sequence(self, watermark):
        """
        Generate pseudo-random noise sequence for spreading
        Args:
            watermark: [B, message_length]
        Returns:
            pn: [B, spectral_dim]
        """
        batch_size = watermark.size(0)
        pn_raw = self.pn_generator(watermark)  # [B, spectral_dim * pn_length]
        pn = pn_raw.view(batch_size, self.spectral_dim, self.pn_length)
        pn = torch.mean(pn, dim=2)  # Average pooling [B, spectral_dim]
        pn = torch.tanh(pn)  # Normalize to [-1, 1]
        return pn
    
    def forward(self, watermark):
        """
        Args:
            watermark: binary message [B, message_length] in {0, 1} or {-1, 1}
        Returns:
            watermark_spectral: [B, spectral_dim]
        """
        # Convert {0,1} to {-1,+1} if needed
        watermark_bipolar = 2 * watermark - 1  # {0,1} -> {-1,+1}
        
        # Generate PN spreading sequence
        pn_sequence = self.generate_pn_sequence(watermark_bipolar)
        
        # Encode message to spectral domain
        message_encoded = self.message_encoder(watermark_bipolar)
        
        # Spread spectrum: element-wise multiplication
        watermark_spectral = message_encoded * pn_sequence
        
        return watermark_spectral

class DSSWatermarkEmbedding(nn.Module):
    """
    Discrete Spread Spectrum (DSS) watermark embedding into mid-spectral frequencies
    
    Mathematical formulation:
    1. Select mid-spectral range: k ∈ [K/4, 3K/4]
    2. Embedding: Φ'_mid[i] = Φ_mid[i] * (1 + α * w_i)
       where α is adaptive strength, w_i is spread watermark
    3. Preserve low and high frequencies for robustness
    """
    def __init__(self, spectral_dim, embedding_strength=0.1):
        super().__init__()
        self.spectral_dim = spectral_dim
        self.base_strength = embedding_strength
        
        # Learnable embedding strength modulation
        self.strength_modulator = nn.Sequential(
            nn.Linear(spectral_dim, 64),
            nn.ReLU(),
            nn.Linear(64, spectral_dim),
            nn.Sigmoid()  # [0, 1]
        )
        
        # Frequency band selector (learnable soft selection)
        self.frequency_weights = nn.Parameter(torch.ones(spectral_dim))
    
    def get_mid_spectral_mask(self, num_freqs):
        """
        Create mask for mid-spectral frequencies
        Mid-band: [num_freqs/4, 3*num_freqs/4]
        """
        mask = torch.zeros(num_freqs)
        start_idx = num_freqs // 4
        end_idx = 3 * num_freqs // 4
        mask[start_idx:end_idx] = 1.0
        return mask
    
    def forward(self, eigenvectors, watermark_spectral):
        """
        Embed watermark into mid-spectral components
        
        Args:
            eigenvectors: [N, K] spectral basis
            watermark_spectral: [B, K] spread spectrum watermark
        Returns:
            modified_eigenvectors: [N, K] watermarked spectral basis
        """
        N, K = eigenvectors.shape
        B = watermark_spectral.size(0)
        
        # Create mid-spectral mask (focus on middle frequencies)
        mid_mask = self.get_mid_spectral_mask(K).to(eigenvectors.device)
        
        # Apply learnable frequency weights
        freq_weights = torch.sigmoid(self.frequency_weights) * mid_mask
        
        # Compute adaptive embedding strength
        # Based on eigenvector magnitude (stronger in stable regions)
        eigenvector_energy = torch.mean(eigenvectors ** 2, dim=0)  # [K]
        strength_input = eigenvector_energy.unsqueeze(0).expand(B, -1)
        adaptive_strength = self.strength_modulator(strength_input)  # [B, K]
        
        # Combine base and adaptive strength
        alpha = self.base_strength * adaptive_strength  # [B, K]
        
        # Expand watermark to all vertices
        watermark_expanded = watermark_spectral.unsqueeze(1).expand(B, N, K)  # [B, N, K]
        alpha_expanded = alpha.unsqueeze(1).expand(B, N, K)  # [B, N, K]
        
        # DSS Embedding: Φ'[n,k] = Φ[n,k] * (1 + α[k] * w[k] * freq_weights[k])
        # Only embed in mid-spectral range
        eigenvectors_expanded = eigenvectors.unsqueeze(0).expand(B, N, K)  # [B, N, K]
        
        freq_weights_expanded = freq_weights.view(1, 1, K).expand(B, N, K)
        
        modulation = 1.0 + alpha_expanded * watermark_expanded * freq_weights_expanded
        modified_eigenvectors = eigenvectors_expanded * modulation
        
        # Return batch-wise (take first batch for single mesh)
        return modified_eigenvectors[0]  # [N, K]

class SpectralVertexDecoder(nn.Module):
    """
    Decode modified spectral features to vertex offsets
    Inverse spectral transform approximation
    """
    def __init__(self, spectral_dim, hidden_dim):
        super().__init__()
        
        # Spectral to spatial domain decoder
        self.decoder = nn.Sequential(
            nn.Linear(spectral_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 3)  # 3D offset
        )
        
        # Offset magnitude regularizer
        self.offset_scale = nn.Parameter(torch.tensor(0.01))
    
    def forward(self, modified_eigenvectors):
        """
        Args:
            modified_eigenvectors: [N, K] watermarked spectral coordinates
        Returns:
            offsets: [N, 3] vertex displacement vectors
        """
        offsets_raw = self.decoder(modified_eigenvectors)
        
        # Scale offsets to reasonable magnitude
        offsets = torch.tanh(offsets_raw) * torch.abs(self.offset_scale)
        
        return offsets

class SpectralMeshWatermarking(nn.Module):
    """
    Complete spectral mesh watermarking system with DSS embedding
    """
    def __init__(self,
                 input_dim=3,
                 gcn_hidden_dims=[64, 128, 256],
                 num_eigenpairs=64,
                 message_length=128,
                 embedding_strength=0.05,
                 decoder_hidden_dim=128):
        super().__init__()
        
        # Spectral decomposition module
        self.spectral_decomp = SpectralDecomposition(
            input_dim, 
            gcn_hidden_dims, 
            num_eigenpairs
        )
        
        # Watermark encoder (binary to spectral)
        self.watermark_encoder = WatermarkEncoder(
            message_length, 
            num_eigenpairs
        )
        
        # DSS embedding module
        self.dss_embedding = DSSWatermarkEmbedding(
            num_eigenpairs,
            embedding_strength
        )
        
        # Spectral to vertex offset decoder
        self.vertex_decoder = SpectralVertexDecoder(
            num_eigenpairs,
            decoder_hidden_dim
        )
    
    def forward(self, pos, edge_index, watermark, batch=None):
        """
        Args:
            pos: vertex positions [N, 3]
            edge_index: mesh edges [2, E]
            watermark: binary message [B, message_length]
            batch: batch assignment [N]
        Returns:
            watermarked_pos: [N, 3] watermarked mesh vertices
            eigenvectors: [N, K] spectral basis (for analysis)
            eigenvalues: [B, K] spectral frequencies
        """
        num_nodes = pos.size(0)
        
        if batch is None:
            batch = torch.zeros(num_nodes, dtype=torch.long, device=pos.device)
        
        # 1. Spectral decomposition: Extract eigenvectors and eigenvalues
        eigenvectors, eigenvalues = self.spectral_decomp(pos, edge_index, batch)
        # eigenvectors: [N, K] - spectral basis Φ
        # eigenvalues: [B, K] - frequencies Λ
        
        # 2. Encode watermark to spectral domain with spreading
        watermark_spectral = self.watermark_encoder(watermark)
        # watermark_spectral: [B, K] - spread spectrum watermark
        
        # 3. DSS embedding into mid-spectral frequencies
        modified_eigenvectors = self.dss_embedding(eigenvectors, watermark_spectral)
        # modified_eigenvectors: [N, K] - Φ' with embedded watermark
        
        # 4. Decode modified spectral features to vertex offsets
        offsets = self.vertex_decoder(modified_eigenvectors)
        # offsets: [N, 3] - spatial domain perturbations
        
        # 5. Apply offsets to original mesh
        watermarked_pos = pos + offsets
        
        return watermarked_pos, eigenvectors, eigenvalues, offsets

# Example usage
if __name__ == "__main__":
    # Initialize model
    model = SpectralMeshWatermarking(
        input_dim=3,
        gcn_hidden_dims=[64, 128, 256],
        num_eigenpairs=64,
        message_length=128,
        embedding_strength=0.05,
        decoder_hidden_dim=128
    )
    
    # Example mesh
    num_vertices = 500
    num_edges = 1500
    
    pos = torch.randn(num_vertices, 3)  # Original mesh vertices
    edge_index = torch.randint(0, num_vertices, (2, num_edges))  # Mesh topology
    
    # Binary watermark message (copyright info)
    watermark = torch.randint(0, 2, (1, 128)).float()  # Binary message
    
    # Forward pass: Embed watermark
    watermarked_pos, eigenvectors, eigenvalues, offsets = model(
        pos, edge_index, watermark
    )
    
    print(f"Original mesh: {pos.shape}")
    print(f"Watermarked mesh: {watermarked_pos.shape}")
    print(f"Eigenvectors (Spectral Basis Φ): {eigenvectors.shape}")
    print(f"Eigenvalues (Frequencies Λ): {eigenvalues.shape}")
    print(f"Vertex offsets: {offsets.shape}")
    print(f"Average offset magnitude: {torch.norm(offsets, dim=1).mean().item():.6f}")
    print(f"\nFirst 5 eigenvalues: {eigenvalues[0, :5]}")
    print(f"Mid-spectral eigenvalues [16-48]: {eigenvalues[0, 16:20]}")
