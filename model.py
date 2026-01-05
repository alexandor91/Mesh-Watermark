import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool, global_max_pool
from torch_geometric.utils import get_laplacian, to_dense_adj
from torch_scatter import scatter_mean, scatter_add
import numpy as np

"""
Refined Spectral Mesh Watermarking with Adversarial Training

Pipeline:
1. Input: Mesh with evenly sampled points on faces
2. Laplacian-Beltrami: L = D^(-1/2)(D-A)D^(-1/2) computed from mesh
3. Learnable Spectral Decomposition: GCN + Pooling + MLP → Φ, Λ
4. Message Encoding: CLIP/Text Encoder → Binary {-1,+1}
5. DSS Embedding: Map message to mid-spectral frequencies
6. Decoder: Modified spectral features → vertex offsets (with threshold)
7. Discriminator: Real vs Watermarked classification
8. Losses: Reconstruction + Spectral + Adversarial
"""


class LaplacianBeltramiOperator(nn.Module):
    """
    Compute normalized Laplacian-Beltrami operator from mesh
    L = D^(-1/2) * (D - A) * D^(-1/2)
    """
    def __init__(self):
        super().__init__()
    
    def forward(self, edge_index, edge_weight=None, num_nodes=None):
        """
        Args:
            edge_index: [2, E] mesh edge connectivity
            edge_weight: [E] optional edge weights
            num_nodes: number of vertices
        Returns:
            laplacian_matrix: [N, N] sparse Laplacian
            edge_index: [2, E] Laplacian edges
            edge_weight: [E] Laplacian edge weights
        """
        # Compute normalized Laplacian
        edge_idx, edge_wt = get_laplacian(
            edge_index, 
            edge_weight, 
            normalization='sym',  # Symmetric normalization
            num_nodes=num_nodes
        )
        
        return edge_idx, edge_wt


class LearnableSpectralDecomposition(nn.Module):
    """
    Learn eigenvectors and eigenvalues via GCN + Pooling + MLP
    Much faster than computing actual eigendecomposition
    """
    def __init__(self, input_dim, hidden_dims, num_eigenpairs, use_spectral_conv=True):
        super().__init__()
        self.num_eigenpairs = num_eigenpairs
        self.use_spectral_conv = use_spectral_conv
        
        # Multi-layer GCN for spectral feature extraction
        self.gcn_layers = nn.ModuleList()
        dims = [input_dim] + hidden_dims
        for i in range(len(dims) - 1):
            self.gcn_layers.append(GCNConv(dims[i], dims[i+1]))
        
        self.bn_layers = nn.ModuleList([
            nn.BatchNorm1d(d) for d in hidden_dims
        ])
        
        # Eigenvector prediction (per-vertex spectral coordinates)
        self.eigenvector_head = nn.Sequential(
            nn.Linear(dims[-1], dims[-1]),
            nn.ReLU(),
            nn.Linear(dims[-1], num_eigenpairs)
        )
        
        # Eigenvalue prediction (global spectral frequencies)
        # Use both mean and max pooling for better global representation
        self.eigenvalue_head = nn.Sequential(
            nn.Linear(dims[-1] * 2, dims[-1]),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(dims[-1], dims[-1] // 2),
            nn.ReLU(),
            nn.Linear(dims[-1] // 2, num_eigenpairs),
            nn.Softplus()  # Ensure positive eigenvalues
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
            node_features: [N, hidden_dim] intermediate features
        """
        # Extract features through GCN layers
        h = x
        for i, (gcn, bn) in enumerate(zip(self.gcn_layers, self.bn_layers)):
            h = gcn(h, edge_index)
            h = bn(h)
            h = F.relu(h)
            if i < len(self.gcn_layers) - 1:
                h = F.dropout(h, p=0.1, training=self.training)
        
        # Predict eigenvectors (per-vertex spectral coordinates)
        eigenvectors = self.eigenvector_head(h)  # [N, K]
        
        # Orthogonalize eigenvectors using Gram-Schmidt
        eigenvectors = self.gram_schmidt(eigenvectors, batch)
        
        # Predict eigenvalues (global frequencies per batch)
        h_mean = global_mean_pool(h, batch)  # [B, hidden_dim]
        h_max = global_max_pool(h, batch)    # [B, hidden_dim]
        h_global = torch.cat([h_mean, h_max], dim=-1)  # [B, hidden_dim*2]
        
        eigenvalues = self.eigenvalue_head(h_global)  # [B, K]
        
        # Sort eigenvalues in ascending order (low to high frequency)
        eigenvalues, sort_idx = torch.sort(eigenvalues, dim=-1)
        
        return eigenvectors, eigenvalues, h
    
    def gram_schmidt(self, vectors, batch):
        """
        Approximate Gram-Schmidt orthogonalization per batch
        """
        # Simple per-column L2 normalization as approximation
        # Full Gram-Schmidt is expensive for large meshes
        return F.normalize(vectors, p=2, dim=0)


class MessageEncoder(nn.Module):
    """
    Encode message (text/image) to binary sequence using pretrained encoder
    Supports CLIP or custom encoders
    """
    def __init__(self, encoder_dim=512, message_length=128, use_clip=False):
        super().__init__()
        self.message_length = message_length
        self.use_clip = use_clip
        
        if use_clip:
            # Use CLIP text encoder (frozen)
            try:
                import clip
                self.clip_model, _ = clip.load("ViT-B/32", device="cpu")
                for param in self.clip_model.parameters():
                    param.requires_grad = False
                encoder_dim = 512
            except:
                print("CLIP not available, using custom encoder")
                self.use_clip = False
        
        # Map encoder output to binary sequence
        self.to_binary = nn.Sequential(
            nn.Linear(encoder_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, message_length),
            nn.Tanh()  # Output in [-1, 1]
        )
    
    def forward(self, message_input):
        """
        Args:
            message_input: text string or embedding [B, encoder_dim]
        Returns:
            binary_message: [B, message_length] in [-1, 1]
        """
        if self.use_clip and isinstance(message_input, str):
            # Encode text with CLIP
            import clip
            text_tokens = clip.tokenize([message_input])
            with torch.no_grad():
                text_features = self.clip_model.encode_text(text_tokens)
            embedding = text_features.float()
        else:
            # Assume message_input is already an embedding
            embedding = message_input
        
        # Map to binary sequence
        binary_message = self.to_binary(embedding)
        
        return binary_message


class DSSSpectralEmbedding(nn.Module):
    """
    Discrete Spread Spectrum embedding into mid-spectral frequencies
    """
    def __init__(self, spectral_dim, message_length, embedding_strength=0.05):
        super().__init__()
        self.spectral_dim = spectral_dim
        self.message_length = message_length
        self.base_strength = embedding_strength
        
        # Learnable PN sequence generator (spread spectrum)
        self.pn_generator = nn.Sequential(
            nn.Linear(message_length, 128),
            nn.Tanh(),
            nn.Linear(128, spectral_dim),
            nn.Tanh()
        )
        
        # Message to spectral domain mapper
        self.message_mapper = nn.Sequential(
            nn.Linear(message_length, 64),
            nn.ReLU(),
            nn.Linear(64, spectral_dim)
        )
        
        # Adaptive strength modulator
        self.strength_net = nn.Sequential(
            nn.Linear(spectral_dim, 64),
            nn.ReLU(),
            nn.Linear(64, spectral_dim),
            nn.Sigmoid()
        )
        
        # Learnable frequency band weights (emphasize mid-frequencies)
        self.freq_weights = nn.Parameter(torch.ones(spectral_dim))
    
    def get_mid_spectral_mask(self, K, device):
        """Create mask for mid-spectral band [K/4, 3K/4]"""
        mask = torch.zeros(K, device=device)
        start_idx = K // 4
        end_idx = 3 * K // 4
        mask[start_idx:end_idx] = 1.0
        return mask
    
    def forward(self, eigenvectors, eigenvalues, binary_message):
        """
        Args:
            eigenvectors: [N, K] spectral basis Φ
            eigenvalues: [B, K] frequencies Λ
            binary_message: [B, M] binary sequence in [-1, 1]
        Returns:
            modified_eigenvectors: [N, K] Φ' with embedded watermark
        """
        N, K = eigenvectors.shape
        B, M = binary_message.shape
        device = eigenvectors.device
        
        # Generate PN spreading sequence
        pn_sequence = self.pn_generator(binary_message)  # [B, K]
        
        # Map message to spectral domain
        message_spectral = self.message_mapper(binary_message)  # [B, K]
        
        # Spread spectrum: message * PN
        watermark_spectral = message_spectral * pn_sequence  # [B, K]
        
        # Create mid-spectral mask
        mid_mask = self.get_mid_spectral_mask(K, device)  # [K]
        freq_weights = torch.sigmoid(self.freq_weights) * mid_mask  # [K]
        
        # Adaptive embedding strength based on eigenvector energy
        eigenvector_energy = torch.mean(eigenvectors ** 2, dim=0)  # [K]
        adaptive_strength = self.strength_net(eigenvector_energy.unsqueeze(0))  # [1, K]
        alpha = self.base_strength * adaptive_strength  # [1, K]
        
        # Expand dimensions for broadcasting
        watermark_expanded = watermark_spectral.unsqueeze(1)  # [B, 1, K]
        alpha_expanded = alpha.unsqueeze(1)  # [1, 1, K]
        freq_weights_expanded = freq_weights.unsqueeze(0).unsqueeze(0)  # [1, 1, K]
        eigenvectors_expanded = eigenvectors.unsqueeze(0)  # [1, N, K]
        
        # DSS embedding: Φ'[n,k] = Φ[n,k] * (1 + α * w[k] * freq_weights[k])
        modulation = 1.0 + alpha_expanded * watermark_expanded * freq_weights_expanded
        modified_eigenvectors = eigenvectors_expanded * modulation  # [B, N, K]
        
        # Return first batch (assuming single mesh per forward pass)
        return modified_eigenvectors[0]  # [N, K]


class SpectralToSpatialDecoder(nn.Module):
    """
    Decode modified spectral features to vertex offsets
    With learnable threshold for sparse offsets
    """
    def __init__(self, spectral_dim, hidden_dim, offset_threshold=0.001):
        super().__init__()
        self.offset_threshold = nn.Parameter(torch.tensor(offset_threshold))
        
        # Decoder network
        self.decoder = nn.Sequential(
            nn.Linear(spectral_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 3)  # 3D offset
        )
        
        # Learnable offset scale
        self.offset_scale = nn.Parameter(torch.tensor(0.01))
    
    def forward(self, modified_eigenvectors):
        """
        Args:
            modified_eigenvectors: [N, K] watermarked spectral features
        Returns:
            offsets: [N, 3] vertex offsets (sparse, thresholded)
        """
        # Decode to offsets
        offsets_raw = self.decoder(modified_eigenvectors)  # [N, 3]
        
        # Apply tanh and scale
        offsets = torch.tanh(offsets_raw) * torch.abs(self.offset_scale)  # [N, 3]
        
        # Apply threshold: set small offsets to zero
        offset_magnitude = torch.norm(offsets, dim=-1, keepdim=True)  # [N, 1]
        threshold_mask = (offset_magnitude > torch.abs(self.offset_threshold)).float()
        offsets = offsets * threshold_mask  # Zero out small offsets
        
        return offsets


class WatermarkDiscriminator(nn.Module):
    """
    Discriminator to classify real vs watermarked meshes
    Binary classification on vertex offsets
    """
    def __init__(self, input_dim=3, hidden_dims=[64, 128, 256]):
        super().__init__()
        
        # GCN layers for processing mesh
        self.gcn_layers = nn.ModuleList()
        dims = [input_dim] + hidden_dims
        for i in range(len(dims) - 1):
            self.gcn_layers.append(GCNConv(dims[i], dims[i+1]))
        
        # Global pooling + classification head
        self.classifier = nn.Sequential(
            nn.Linear(dims[-1] * 2, dims[-1]),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(dims[-1], 64),
            nn.ReLU(),
            nn.Linear(64, 1),  # Binary: real (0) or watermarked (1)
        )
    
    def forward(self, pos, edge_index, batch):
        """
        Args:
            pos: [N, 3] vertex positions
            edge_index: [2, E] edge connectivity
            batch: [N] batch assignment
        Returns:
            logits: [B, 1] real/fake classification logits
        """
        h = pos
        for gcn in self.gcn_layers:
            h = F.relu(gcn(h, edge_index))
        
        # Global pooling
        h_mean = global_mean_pool(h, batch)
        h_max = global_max_pool(h, batch)
        h_global = torch.cat([h_mean, h_max], dim=-1)
        
        # Classification
        logits = self.classifier(h_global)
        
        return logits


class SpectralMeshWatermarkingSystem(nn.Module):
    """
    Complete watermarking system with adversarial training
    """
    def __init__(self,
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
        
        # Laplacian-Beltrami operator
        self.laplacian_op = LaplacianBeltramiOperator()
        
        # Learnable spectral decomposition
        self.spectral_decomp = LearnableSpectralDecomposition(
            input_dim, gcn_hidden_dims, num_eigenpairs
        )
        
        # Message encoder (CLIP or custom)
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
        
        # Discriminator (separate from main network)
        self.discriminator = WatermarkDiscriminator(
            input_dim, gcn_hidden_dims
        )
    
    def forward(self, pos, edge_index, message_input, batch=None, return_spectral=False):
        """
        Args:
            pos: [N, 3] vertex positions (sampled from mesh faces)
            edge_index: [2, E] mesh edge connectivity
            message_input: text or embedding [B, encoder_dim]
            batch: [N] batch assignment
            return_spectral: whether to return spectral features
        Returns:
            watermarked_pos: [N, 3] watermarked vertices
            offsets: [N, 3] vertex offsets
            (optional) spectral_data: dict with eigenvectors, eigenvalues
        """
        num_nodes = pos.size(0)
        
        if batch is None:
            batch = torch.zeros(num_nodes, dtype=torch.long, device=pos.device)
        
        # 1. Compute Laplacian-Beltrami
        lap_edge_index, lap_edge_weight = self.laplacian_op(
            edge_index, num_nodes=num_nodes
        )
        
        # 2. Learnable spectral decomposition
        eigenvectors, eigenvalues, node_features = self.spectral_decomp(
            pos, lap_edge_index, batch
        )
        
        # 3. Encode message to binary sequence
        binary_message = self.message_encoder(message_input)  # [B, M]
        
        # 4. DSS embedding into mid-spectral frequencies
        modified_eigenvectors = self.dss_embedding(
            eigenvectors, eigenvalues, binary_message
        )
        
        # 5. Decode to vertex offsets (with threshold)
        offsets = self.decoder(modified_eigenvectors)
        
        # 6. Apply offsets
        watermarked_pos = pos + offsets
        
        if return_spectral:
            spectral_data = {
                'eigenvectors': eigenvectors,
                'eigenvalues': eigenvalues,
                'modified_eigenvectors': modified_eigenvectors,
                'node_features': node_features,
                'binary_message': binary_message
            }
            return watermarked_pos, offsets, spectral_data
        
        return watermarked_pos, offsets
    
    def discriminate(self, pos, edge_index, batch=None):
        """
        Classify if mesh is watermarked
        """
        if batch is None:
            batch = torch.zeros(pos.size(0), dtype=torch.long, device=pos.device)
        
        logits = self.discriminator(pos, edge_index, batch)
        return logits


# Loss functions
class WatermarkingLoss(nn.Module):
    """
    Combined loss for watermarking system
    """
    def __init__(self, 
                 lambda_recon=1.0,
                 lambda_spectral=0.1,
                 lambda_adv=0.01,
                 lambda_sparse=0.001):
        super().__init__()
        self.lambda_recon = lambda_recon
        self.lambda_spectral = lambda_spectral
        self.lambda_adv = lambda_adv
        self.lambda_sparse = lambda_sparse
    
    def reconstruction_loss(self, original_pos, watermarked_pos):
        """L2 distance between original and watermarked mesh"""
        return F.mse_loss(watermarked_pos, original_pos)
    
    def spectral_loss(self, eigenvalues):
        """Encourage proper eigenvalue distribution (sorted, positive)"""
        # Eigenvalues should be in ascending order
        sorted_eigenvalues, _ = torch.sort(eigenvalues, dim=-1)
        order_loss = F.mse_loss(eigenvalues, sorted_eigenvalues)
        
        # Encourage diversity (not all the same)
        variance = torch.var(eigenvalues, dim=-1).mean()
        diversity_loss = 1.0 / (variance + 1e-6)
        
        return order_loss + 0.1 * diversity_loss
    
    def adversarial_loss(self, discriminator_real, discriminator_fake):
        """GAN-style adversarial loss"""
        # Generator loss: fool discriminator
        gen_loss = F.binary_cross_entropy_with_logits(
            discriminator_fake, torch.ones_like(discriminator_fake)
        )
        
        # Discriminator loss: classify correctly
        disc_loss_real = F.binary_cross_entropy_with_logits(
            discriminator_real, torch.zeros_like(discriminator_real)
        )
        disc_loss_fake = F.binary_cross_entropy_with_logits(
            discriminator_fake, torch.ones_like(discriminator_fake)
        )
        disc_loss = (disc_loss_real + disc_loss_fake) / 2
        
        return gen_loss, disc_loss
    
    def sparsity_loss(self, offsets):
        """Encourage sparse offsets (most should be zero)"""
        offset_magnitude = torch.norm(offsets, dim=-1)
        return torch.mean(offset_magnitude)
    
    def forward(self, original_pos, watermarked_pos, offsets, 
                eigenvalues, disc_real, disc_fake):
        """
        Compute total loss
        """
        loss_recon = self.reconstruction_loss(original_pos, watermarked_pos)
        loss_spectral = self.spectral_loss(eigenvalues)
        loss_gen, loss_disc = self.adversarial_loss(disc_real, disc_fake)
        loss_sparse = self.sparsity_loss(offsets)
        
        # Total generator loss
        loss_total = (
            self.lambda_recon * loss_recon +
            self.lambda_spectral * loss_spectral +
            self.lambda_adv * loss_gen +
            self.lambda_sparse * loss_sparse
        )
        
        return {
            'total': loss_total,
            'reconstruction': loss_recon,
            'spectral': loss_spectral,
            'adversarial_gen': loss_gen,
            'adversarial_disc': loss_disc,
            'sparsity': loss_sparse
        }


# Example usage
if __name__ == "__main__":
    # Initialize system
    system = SpectralMeshWatermarkingSystem(
        input_dim=3,
        gcn_hidden_dims=[64, 128, 256],
        num_eigenpairs=64,
        message_length=128,
        encoder_dim=512,
        embedding_strength=0.05,
        decoder_hidden_dim=128,
        offset_threshold=0.001,
        use_clip=False
    )
    
    # Example data
    N = 500  # vertices
    E = 1500  # edges
    pos = torch.randn(N, 3)
    edge_index = torch.randint(0, N, (2, E))
    
    # Message (embedding)
    message = torch.randn(1, 512)
    
    # Forward pass
    watermarked_pos, offsets, spectral_data = system(
        pos, edge_index, message, return_spectral=True
    )
    
    # Discriminator
    disc_real = system.discriminate(pos, edge_index)
    disc_fake = system.discriminate(watermarked_pos.detach(), edge_index)
    
    # Compute losses
    criterion = WatermarkingLoss()
    losses = criterion(
        pos, watermarked_pos, offsets,
        spectral_data['eigenvalues'],
        disc_real, disc_fake
    )
    
    print("System output shapes:")
    print(f"  Original: {pos.shape}")
    print(f"  Watermarked: {watermarked_pos.shape}")
    print(f"  Offsets: {offsets.shape}")
    print(f"  Non-zero offsets: {(torch.norm(offsets, dim=-1) > 0).sum().item()}/{N}")
    print(f"  Eigenvectors: {spectral_data['eigenvectors'].shape}")
    print(f"  Eigenvalues: {spectral_data['eigenvalues'].shape}")
    print(f"  Binary message: {spectral_data['binary_message'].shape}")
    
    print("\nLosses:")
    for k, v in losses.items():
        print(f"  {k}: {v.item():.6f}")
