import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.utils import get_laplacian
from torch_scatter import scatter_mean

class LaplacianBeltramiOperator(nn.Module):
    """Compute Laplacian-Beltrami operator for mesh"""
    def __init__(self):
        super().__init__()
    
    def forward(self, pos, edge_index, num_nodes):
        """
        Args:
            pos: vertex positions [N, 3]
            edge_index: edges [2, E]
            num_nodes: number of vertices
        Returns:
            L: Laplacian matrix [N, N] as sparse tensor
        """
        edge_idx, edge_weight = get_laplacian(edge_index, normalization='sym', num_nodes=num_nodes)
        
        # Create sparse Laplacian matrix
        L = torch.sparse_coo_tensor(edge_idx, edge_weight, (num_nodes, num_nodes))
        return L

class SpectralGCN(nn.Module):
    """GCN layers for spectral feature extraction"""
    def __init__(self, in_dim, hidden_dims, out_dim):
        super().__init__()
        self.convs = nn.ModuleList()
        
        dims = [in_dim] + hidden_dims
        for i in range(len(dims) - 1):
            self.convs.append(GCNConv(dims[i], dims[i+1]))
        
        self.final_conv = GCNConv(dims[-1], out_dim)
    
    def forward(self, x, edge_index):
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
        x = self.final_conv(x, edge_index)
        return x

class EigenvaluePredictor(nn.Module):
    """Predict eigenvalues from global pooled features"""
    def __init__(self, in_dim, hidden_dim, num_eigenvalues):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_eigenvalues)
        )
    
    def forward(self, x, batch):
        # Global mean pooling
        x_global = scatter_mean(x, batch, dim=0)
        eigenvalues = self.mlp(x_global)
        return eigenvalues

class LHKMessageEmbedding(nn.Module):
    """Laplace Heat Kernel (LHK) based message embedding"""
    def __init__(self, binary_dim, spectral_dim, time_steps=10):
        super().__init__()
        self.time_steps = time_steps
        self.binary_encoder = nn.Linear(binary_dim, spectral_dim)
        self.spectral_mixer = nn.Sequential(
            nn.Linear(spectral_dim * 2, spectral_dim),
            nn.ReLU(),
            nn.Linear(spectral_dim, spectral_dim)
        )
    
    def compute_lhk(self, eigenvalues, t):
        """Compute Laplace Heat Kernel: exp(-t * lambda)"""
        return torch.exp(-t * eigenvalues)
    
    def forward(self, binary_embedding, spectral_features, eigenvalues):
        """
        Args:
            binary_embedding: [B, binary_dim]
            spectral_features: [N, spectral_dim]
            eigenvalues: [B, num_eigenvalues]
        Returns:
            merged_features: [N, spectral_dim]
        """
        # Encode binary embedding to spectral dimension
        binary_encoded = self.binary_encoder(binary_embedding)  # [B, spectral_dim]
        
        # Apply LHK weighting across time steps
        lhk_weights = []
        for t in torch.linspace(0.1, 1.0, self.time_steps):
            lhk = self.compute_lhk(eigenvalues, t)  # [B, num_eigenvalues]
            lhk_weights.append(lhk.mean(dim=1, keepdim=True))  # [B, 1]
        
        lhk_weights = torch.cat(lhk_weights, dim=1)  # [B, time_steps]
        lhk_weights = F.softmax(lhk_weights, dim=1).mean(dim=1, keepdim=True)  # [B, 1]
        
        # Weight binary encoding by LHK
        weighted_binary = binary_encoded * lhk_weights  # [B, spectral_dim]
        
        # Broadcast to all vertices (assuming single batch for simplicity)
        weighted_binary_expanded = weighted_binary.repeat(spectral_features.size(0), 1)
        
        # Merge with spectral features
        merged = torch.cat([spectral_features, weighted_binary_expanded], dim=1)
        merged_features = self.spectral_mixer(merged)
        
        return merged_features

class VertexOffsetPredictor(nn.Module):
    """Predict vertex offsets from merged features"""
    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3)  # 3D offset
        )
    
    def forward(self, x):
        return self.mlp(x)

class MeshSpectralDeformationNet(nn.Module):
    """Complete network for mesh deformation with spectral analysis"""
    def __init__(self, 
                 input_dim=3,
                 gcn_hidden_dims=[64, 128, 256],
                 spectral_dim=256,
                 binary_dim=128,
                 num_eigenvalues=10,
                 offset_hidden_dim=128):
        super().__init__()
        
        # Laplacian operator
        self.laplacian = LaplacianBeltramiOperator()
        
        # Spectral GCN
        self.spectral_gcn = SpectralGCN(input_dim, gcn_hidden_dims, spectral_dim)
        
        # Eigenvalue predictor
        self.eigenvalue_predictor = EigenvaluePredictor(
            spectral_dim, 
            spectral_dim // 2, 
            num_eigenvalues
        )
        
        # LHK message embedding
        self.lhk_embedding = LHKMessageEmbedding(binary_dim, spectral_dim)
        
        # Vertex offset predictor
        self.offset_predictor = VertexOffsetPredictor(spectral_dim, offset_hidden_dim)
    
    def forward(self, pos, edge_index, binary_embedding, batch=None):
        """
        Args:
            pos: vertex positions [N, 3]
            edge_index: mesh edges [2, E]
            binary_embedding: binary input vector [B, binary_dim]
            batch: batch assignment [N] (optional, default to single graph)
        Returns:
            deformed_pos: deformed vertex positions [N, 3]
            eigenvalues: predicted eigenvalues [B, num_eigenvalues]
        """
        num_nodes = pos.size(0)
        
        if batch is None:
            batch = torch.zeros(num_nodes, dtype=torch.long, device=pos.device)
        
        # Compute Laplacian-Beltrami operator
        L = self.laplacian(pos, edge_index, num_nodes)
        
        # Extract spectral features via GCN
        spectral_features = self.spectral_gcn(pos, edge_index)  # [N, spectral_dim]
        
        # Predict eigenvalues from global pooling
        eigenvalues = self.eigenvalue_predictor(spectral_features, batch)  # [B, num_eigenvalues]
        
        # Merge binary embedding with spectral features using LHK
        merged_features = self.lhk_embedding(
            binary_embedding, 
            spectral_features, 
            eigenvalues
        )  # [N, spectral_dim]
        
        # Predict vertex offsets
        offsets = self.offset_predictor(merged_features)  # [N, 3]
        
        # Apply offsets to original positions
        deformed_pos = pos + offsets
        
        return deformed_pos, eigenvalues

# Example usage
if __name__ == "__main__":
    # Create model
    model = MeshSpectralDeformationNet(
        input_dim=3,
        gcn_hidden_dims=[64, 128, 256],
        spectral_dim=256,
        binary_dim=128,
        num_eigenvalues=10
    )
    
    # Example input
    num_vertices = 100
    num_edges = 300
    
    pos = torch.randn(num_vertices, 3)  # Vertex positions
    edge_index = torch.randint(0, num_vertices, (2, num_edges))  # Mesh edges
    binary_embedding = torch.randn(1, 128)  # Binary message embedding
    
    # Forward pass
    deformed_pos, eigenvalues = model(pos, edge_index, binary_embedding)
    
    print(f"Original positions: {pos.shape}")
    print(f"Deformed positions: {deformed_pos.shape}")
    print(f"Predicted eigenvalues: {eigenvalues.shape}")
    print(f"Eigenvalues: {eigenvalues[0][:5].detach()}")  # First 5 eigenvalues
