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
    
    # Step 4: Try to decode message
    message_decoder = MessageDecoder(message_length=128)
    decoded_msg = message_decoder(attacked_pos)  # [B, 128] ∈ [-1,+1]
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
        
        # Attack components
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
                self.noise_std = nn.Parameter(torch.full((batch_size,), -4.0))  # log(std)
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
        """
        Apply learnable rotation
        
        Args:
            pos: [B, N, 3]
        Returns:
            rotated: [B, N, 3]
        """
        B, N, _ = pos.shape
        
        # Get rotation angles (clamped)
        angles = torch.tanh(self.rotation_params) * np.pi / 4  # Max ±45 degrees
        
        if angles.dim() == 1:
            # Shared rotation
            roll, pitch, yaw = angles
            
            # Build rotation matrix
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
            
            R = Rz @ Ry @ Rx  # [3, 3]
            rotated = pos @ R.T  # [B, N, 3] @ [3, 3] = [B, N, 3]
        
        else:
            # Per-batch rotation
            roll = angles[:, 0]
            pitch = angles[:, 1]
            yaw = angles[:, 2]
            
            zeros = torch.zeros_like(roll)
            ones = torch.ones_like(roll)
            
            # Build batch rotation matrices [B, 3, 3]
            Rx = torch.stack([
                torch.stack([ones, zeros, zeros], dim=1),
                torch.stack([zeros, torch.cos(roll), -torch.sin(roll)], dim=1),
                torch.stack([zeros, torch.sin(roll), torch.cos(roll)], dim=1)
            ], dim=1)
            
            Ry = torch.stack([
                torch.stack([torch.cos(pitch), zeros, torch.sin(pitch)], dim=1),
                torch.stack([zeros, ones, zeros], dim=1),
                torch.stack([-torch.sin(pitch), zeros, torch.cos(pitch)], dim=1)
            ], dim=1)
            
            Rz = torch.stack([
                torch.stack([torch.cos(yaw), -torch.sin(yaw), zeros], dim=1),
                torch.stack([torch.sin(yaw), torch.cos(yaw), zeros], dim=1),
                torch.stack([zeros, zeros, ones], dim=1)
            ], dim=1)
            
            R = torch.bmm(torch.bmm(Rz, Ry), Rx)  # [B, 3, 3]
            rotated = torch.bmm(pos, R.transpose(1, 2))  # [B, N, 3]
        
        return rotated
    
    def apply_translation(self, pos):
        """Apply learnable translation"""
        trans = torch.tanh(self.translation_params) * 0.1  # Max ±0.1
        if self.per_batch:
            return pos + trans.unsqueeze(1)  # [B, N, 3] + [B, 1, 3]
        else:
            return pos + trans  # [B, N, 3] + [3]
    
    def apply_noise(self, pos):
        """Apply learnable Gaussian noise"""
        B = pos.size(0)
        std = torch.clamp(torch.exp(self.noise_std), max=0.05)  # Max std=0.05
        
        if self.per_batch:
            noise = torch.randn_like(pos) * std.view(B, 1, 1)
        else:
            noise = torch.randn_like(pos) * std
        
        return pos + noise
    
    def forward(self, watermarked_pos):
        """
        Apply learned attack to watermarked mesh
        
        Args:
            watermarked_pos: [B, N, 3] watermarked mesh positions
        
        Returns:
            attacked_pos: [B, N, 3] attacked mesh positions
            attack_info: dict with attack parameters
        """
        attacked_pos = watermarked_pos
        attack_info = {}
        
        # Apply attacks in sequence
        if self.use_rotation:
            attacked_pos = self.apply_rotation(attacked_pos)
            attack_info['rotation_applied'] = True
        
        if self.use_translation:
            attacked_pos = self.apply_translation(attacked_pos)
            attack_info['translation_applied'] = True
        
        if self.use_noise:
            attacked_pos = self.apply_noise(attacked_pos)
            std = torch.exp(self.noise_std).mean().item()
            attack_info['noise_std'] = std
        
        return attacked_pos, attack_info


# ============================================================================
# Module 2: Watermark Discriminator
# ============================================================================

class WatermarkDiscriminator(nn.Module):
    """
    Binary discriminator: Does this mesh contain a watermark?
    
    Input: Mesh [B, N, 3]
    Output: Probability [B] ∈ [0, 1]
        1.0 = "Yes, watermark detected"
        0.0 = "No, no watermark"
    
    Architecture: PointNet-style feature extraction + MLP classifier
    """
    
    def __init__(self, input_dim=3, hidden_dim=256):
        super().__init__()
        
        # PointNet-style feature extractor
        self.conv1 = nn.Conv1d(input_dim, 64, 1)
        self.bn1 = nn.BatchNorm1d(64)
        
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.bn2 = nn.BatchNorm1d(128)
        
        self.conv3 = nn.Conv1d(128, 256, 1)
        self.bn3 = nn.BatchNorm1d(256)
        
        self.conv4 = nn.Conv1d(256, hidden_dim, 1)
        self.bn4 = nn.BatchNorm1d(hidden_dim)
        
        # Classification head
        self.fc1 = nn.Linear(hidden_dim, 128)
        self.bn_fc1 = nn.BatchNorm1d(128)
        self.dropout1 = nn.Dropout(0.3)
        
        self.fc2 = nn.Linear(128, 64)
        self.bn_fc2 = nn.BatchNorm1d(64)
        self.dropout2 = nn.Dropout(0.3)
        
        self.fc3 = nn.Linear(64, 1)
    
    def forward(self, pos):
        """
        Args:
            pos: [B, N, 3] mesh vertex positions
        
        Returns:
            watermark_prob: [B] watermark detection probability
        """
        B, N, _ = pos.shape
        
        # Transpose for Conv1d: [B, N, 3] → [B, 3, N]
        x = pos.transpose(1, 2)  # [B, 3, N]
        
        # Feature extraction
        x = F.relu(self.bn1(self.conv1(x)))  # [B, 64, N]
        x = F.relu(self.bn2(self.conv2(x)))  # [B, 128, N]
        x = F.relu(self.bn3(self.conv3(x)))  # [B, 256, N]
        x = F.relu(self.bn4(self.conv4(x)))  # [B, hidden_dim, N]
        
        # Global max pooling
        x = torch.max(x, dim=2)[0]  # [B, hidden_dim]
        
        # Classification
        x = F.relu(self.bn_fc1(self.fc1(x)))
        x = self.dropout1(x)
        
        x = F.relu(self.bn_fc2(self.fc2(x)))
        x = self.dropout2(x)
        
        x = torch.sigmoid(self.fc3(x))  # [B, 1]
        
        return x.squeeze(-1)  # [B]


# ============================================================================
# Module 3: Message Decoder
# ============================================================================

class MessageDecoder(nn.Module):
    """
    Message decoder: Extract embedded binary message from mesh
    
    Input: Mesh [B, N, 3]
    Output: Binary message [B, M] ∈ {-1, +1}
    
    Architecture: PointNet-style feature extraction + MLP decoder
    """
    
    def __init__(self, input_dim=3, hidden_dim=512, message_length=128):
        super().__init__()
        
        self.message_length = message_length
        
        # PointNet-style feature extractor (deeper for message extraction)
        self.conv1 = nn.Conv1d(input_dim, 64, 1)
        self.bn1 = nn.BatchNorm1d(64)
        
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.bn2 = nn.BatchNorm1d(128)
        
        self.conv3 = nn.Conv1d(128, 256, 1)
        self.bn3 = nn.BatchNorm1d(256)
        
        self.conv4 = nn.Conv1d(256, 512, 1)
        self.bn4 = nn.BatchNorm1d(512)
        
        self.conv5 = nn.Conv1d(512, hidden_dim, 1)
        self.bn5 = nn.BatchNorm1d(hidden_dim)
        
        # Message decoding head
        self.fc1 = nn.Linear(hidden_dim, 512)
        self.bn_fc1 = nn.BatchNorm1d(512)
        self.dropout1 = nn.Dropout(0.3)
        
        self.fc2 = nn.Linear(512, 256)
        self.bn_fc2 = nn.BatchNorm1d(256)
        self.dropout2 = nn.Dropout(0.3)
        
        self.fc3 = nn.Linear(256, message_length)
    
    def forward(self, pos):
        """
        Args:
            pos: [B, N, 3] mesh vertex positions
        
        Returns:
            decoded_message: [B, M] decoded binary message ∈ [-1, +1]
        """
        B, N, _ = pos.shape
        
        # Transpose for Conv1d: [B, N, 3] → [B, 3, N]
        x = pos.transpose(1, 2)  # [B, 3, N]
        
        # Feature extraction
        x = F.relu(self.bn1(self.conv1(x)))  # [B, 64, N]
        x = F.relu(self.bn2(self.conv2(x)))  # [B, 128, N]
        x = F.relu(self.bn3(self.conv3(x)))  # [B, 256, N]
        x = F.relu(self.bn4(self.conv4(x)))  # [B, 512, N]
        x = F.relu(self.bn5(self.conv5(x)))  # [B, hidden_dim, N]
        
        # Global max pooling
        x = torch.max(x, dim=2)[0]  # [B, hidden_dim]
        
        # Message decoding
        x = F.relu(self.bn_fc1(self.fc1(x)))
        x = self.dropout1(x)
        
        x = F.relu(self.bn_fc2(self.fc2(x)))
        x = self.dropout2(x)
        
        x = torch.tanh(self.fc3(x))  # [B, M] ∈ [-1, +1]
        
        return x


# ============================================================================
# Complete Loss Functions
# ============================================================================

class AdversarialLoss(nn.Module):
    """
    Complete adversarial loss for the three-component system
    
    Components:
    1. Discriminator: Detect watermark presence
    2. Message Decoder: Extract embedded message
    3. Attack: Remove watermark while preserving quality
    """
    
    def __init__(self,
                 # Discriminator weights
                 lambda_disc_real=1.0,
                 lambda_disc_fake=1.0,
                 # Message decoder weights
                 lambda_msg_correct=1.0,
                 lambda_msg_wrong=0.5,
                 # Attack weights
                 lambda_attack_fool_disc=1.0,
                 lambda_attack_fool_msg=1.0,
                 lambda_attack_quality=2.0,
                 lambda_attack_reg=0.01):
        super().__init__()
        
        self.lambda_disc_real = lambda_disc_real
        self.lambda_disc_fake = lambda_disc_fake
        self.lambda_msg_correct = lambda_msg_correct
        self.lambda_msg_wrong = lambda_msg_wrong
        self.lambda_attack_fool_disc = lambda_attack_fool_disc
        self.lambda_attack_fool_msg = lambda_attack_fool_msg
        self.lambda_attack_quality = lambda_attack_quality
        self.lambda_attack_reg = lambda_attack_reg
    
    def discriminator_loss(self, disc_clean, disc_watermarked, disc_attacked):
        """
        Train discriminator to classify:
        - Clean → 0
        - Watermarked → 1
        - Attacked → 0 (watermark removed)
        
        Args:
            disc_clean: [B] predictions on clean meshes
            disc_watermarked: [B] predictions on watermarked meshes
            disc_attacked: [B] predictions on attacked meshes
        """
        loss_clean = F.binary_cross_entropy(
            disc_clean,
            torch.zeros_like(disc_clean)
        )
        
        loss_watermarked = F.binary_cross_entropy(
            disc_watermarked,
            torch.ones_like(disc_watermarked)
        )
        
        loss_attacked = F.binary_cross_entropy(
            disc_attacked,
            torch.zeros_like(disc_attacked)
        )
        
        loss_total = (
            self.lambda_disc_fake * (loss_clean + loss_attacked) +
            self.lambda_disc_real * loss_watermarked
        )
        
        return {
            'total': loss_total,
            'clean': loss_clean,
            'watermarked': loss_watermarked,
            'attacked': loss_attacked
        }
    
    def message_decoder_loss(self, decoded_watermarked, decoded_clean, 
                            decoded_attacked, true_message):
        """
        Train message decoder to:
        - Decode correct message from watermarked
        - Fail on clean (random message)
        - Fail on attacked (corrupted message)
        
        Args:
            decoded_watermarked: [B, M] decoded from watermarked
            decoded_clean: [B, M] decoded from clean
            decoded_attacked: [B, M] decoded from attacked
            true_message: [B, M] ground truth message
        """
        # Correct decoding from watermarked
        loss_correct = F.mse_loss(decoded_watermarked, true_message)
        
        # Should NOT decode true message from clean/attacked
        # Maximize distance (negative loss)
        loss_clean = -F.mse_loss(decoded_clean, true_message)
        loss_attacked = -F.mse_loss(decoded_attacked, true_message)
        
        loss_total = (
            self.lambda_msg_correct * loss_correct +
            self.lambda_msg_wrong * (loss_clean + loss_attacked)
        )
        
        return {
            'total': loss_total,
            'correct': loss_correct,
            'wrong_clean': loss_clean,
            'wrong_attacked': loss_attacked
        }
    
    def attack_loss(self, original_pos, attacked_pos, 
                   disc_attacked, decoded_attacked, true_message,
                   attack_model):
        """
        Train attack to:
        1. Fool discriminator (make it output 0)
        2. Corrupt message (maximize distance from true message)
        3. Preserve mesh quality
        4. Regularize attack parameters
        
        Args:
            original_pos: [B, N, 3] original clean mesh
            attacked_pos: [B, N, 3] attacked mesh
            disc_attacked: [B] discriminator output
            decoded_attacked: [B, M] decoded message
            true_message: [B, M] true message
            attack_model: DifferentiableAttack instance
        """
        # Fool discriminator: want output → 0
        loss_fool_disc = F.binary_cross_entropy(
            disc_attacked,
            torch.zeros_like(disc_attacked)
        )
        
        # Corrupt message: maximize distance
        loss_fool_msg = F.mse_loss(decoded_attacked, true_message)
        
        # Preserve quality: minimize distortion
        loss_quality = F.mse_loss(attacked_pos, original_pos)
        
        # Regularize attack parameters
        loss_reg = sum(torch.sum(p ** 2) for p in attack_model.parameters())
        
        loss_total = (
            self.lambda_attack_fool_disc * loss_fool_disc +
            self.lambda_attack_fool_msg * loss_fool_msg +
            self.lambda_attack_quality * loss_quality +
            self.lambda_attack_reg * loss_reg
        )
        
        return {
            'total': loss_total,
            'fool_disc': loss_fool_disc,
            'fool_msg': loss_fool_msg,
            'quality': loss_quality,
            'regularization': loss_reg
        }


# ============================================================================
# Three-Phase Training Function
# ============================================================================

def train_adversarial_step(
    # Input data
    clean_pos, watermarked_pos, true_messages,
    # Models
    attack_model, discriminator, message_decoder,
    # Optimizers
    attack_optimizer, disc_optimizer, msg_optimizer,
    # Loss
    criterion):
    """
    One step of three-phase adversarial training
    
    Phase 1: Train Decoders (Discriminator + Message Decoder)
    Phase 2: Train Attack
    Phase 3: Update based on results
    
    Args:
        clean_pos: [B, N, 3] original clean meshes
        watermarked_pos: [B, N, 3] watermarked meshes
        true_messages: [B, M] ground truth messages
        attack_model: DifferentiableAttack
        discriminator: WatermarkDiscriminator
        message_decoder: MessageDecoder
        attack_optimizer: optimizer for attack
        disc_optimizer: optimizer for discriminator
        msg_optimizer: optimizer for message decoder
        criterion: AdversarialLoss
    
    Returns:
        disc_losses, msg_losses, attack_losses
    """
    
    B = clean_pos.size(0)
    
    # ========================================================================
    # Phase 1: Train Decoders (fix attack)
    # ========================================================================
    
    disc_optimizer.zero_grad()
    msg_optimizer.zero_grad()
    
    # Generate attacked meshes (detach from attack gradients)
    with torch.no_grad():
        attacked_pos, _ = attack_model(watermarked_pos)
    
    # Forward through discriminator
    disc_clean = discriminator(clean_pos)
    disc_watermarked = discriminator(watermarked_pos)
    disc_attacked = discriminator(attacked_pos)
    
    # Forward through message decoder
    decoded_clean = message_decoder(clean_pos)
    decoded_watermarked = message_decoder(watermarked_pos)
    decoded_attacked = message_decoder(attacked_pos)
    
    # Compute decoder losses
    disc_losses = criterion.discriminator_loss(
        disc_clean, disc_watermarked, disc_attacked
    )
    
    msg_losses = criterion.message_decoder_loss(
        decoded_watermarked, decoded_clean, decoded_attacked, true_messages
    )
    
    # Backprop decoders
    decoder_total_loss = disc_losses['total'] + msg_losses['total']
    decoder_total_loss.backward()
    
    disc_optimizer.step()
    msg_optimizer.step()
    
    # ========================================================================
    # Phase 2: Train Attack (fix decoders)
    # ========================================================================
    
    attack_optimizer.zero_grad()
    
    # Generate attacked meshes (with gradients)
    attacked_pos_train, _ = attack_model(watermarked_pos)
    
    # Forward through decoders (detach decoder gradients)
    with torch.no_grad():
        disc_attacked_train = discriminator(attacked_pos_train)
        decoded_attacked_train = message_decoder(attacked_pos_train)
    
    # Compute attack loss
    attack_losses = criterion.attack_loss(
        clean_pos, attacked_pos_train,
        disc_attacked_train, decoded_attacked_train, true_messages,
        attack_model
    )
    
    # Backprop attack
    attack_losses['total'].backward()
    attack_optimizer.step()
    
    return disc_losses, msg_losses, attack_losses


# ============================================================================
# Testing
# ============================================================================

if __name__ == "__main__":
    print("="*80)
    print("TESTING ADVERSARIAL MODULES (STANDALONE)")
    print("="*80)
    
    # Test configuration
    B = 4  # Batch size
    N = 512  # Points per mesh
    M = 128  # Message length
    
    print(f"\nConfiguration:")
    print(f"  Batch size: {B}")
    print(f"  Points per mesh: {N}")
    print(f"  Message length: {M}")
    
    # Create test data
    clean_pos = torch.randn(B, N, 3)
    watermarked_pos = clean_pos + 0.01 * torch.randn(B, N, 3)
    true_messages = torch.randint(0, 2, (B, M)).float() * 2 - 1  # {-1, +1}
    
    print(f"\nTest data:")
    print(f"  Clean meshes: {clean_pos.shape}")
    print(f"  Watermarked meshes: {watermarked_pos.shape}")
    print(f"  True messages: {true_messages.shape}")
    
    # Initialize models
    print("\nInitializing models...")
    attack = DifferentiableAttack(
        batch_size=B,
        use_rotation=True,
        use_noise=True,
        per_batch=False
    )
    
    discriminator = WatermarkDiscriminator(hidden_dim=256)
    message_decoder = MessageDecoder(hidden_dim=512, message_length=M)
    
    print(f"  Attack params: {sum(p.numel() for p in attack.parameters())}")
    print(f"  Discriminator params: {sum(p.numel() for p in discriminator.parameters())}")
    print(f"  Message decoder params: {sum(p.numel() for p in message_decoder.parameters())}")
    
    # Test attack
    print("\n" + "-"*80)
    print("Testing Attack")
    print("-"*80)
    
    attacked_pos, attack_info = attack(watermarked_pos)
    print(f"  Input: {watermarked_pos.shape}")
    print(f"  Output: {attacked_pos.shape}")
    print(f"  Attack info: {attack_info}")
    print(f"  Distortion: {F.mse_loss(attacked_pos, watermarked_pos).item():.6f}")
    
    # Test discriminator
    print("\n" + "-"*80)
    print("Testing Discriminator")
    print("-"*80)
    
    disc_clean = discriminator(clean_pos)
    disc_watermarked = discriminator(watermarked_pos)
    disc_attacked = discriminator(attacked_pos)
    
    print(f"  Clean: {disc_clean.shape} → mean={disc_clean.mean().item():.4f}")
    print(f"  Watermarked: {disc_watermarked.shape} → mean={disc_watermarked.mean().item():.4f}")
    print(f"  Attacked: {disc_attacked.shape} → mean={disc_attacked.mean().item():.4f}")
    
    # Test message decoder
    print("\n" + "-"*80)
    print("Testing Message Decoder")
    print("-"*80)
    
    decoded_clean = message_decoder(clean_pos)
    decoded_watermarked = message_decoder(watermarked_pos)
    decoded_attacked = message_decoder(attacked_pos)
    
    print(f"  Clean: {decoded_clean.shape}")
    print(f"  Watermarked: {decoded_watermarked.shape}")
    print(f"  Attacked: {decoded_attacked.shape}")
    
    # Compute message errors
    error_watermarked = F.mse_loss(decoded_watermarked, true_messages)
    error_attacked = F.mse_loss(decoded_attacked, true_messages)
    
    print(f"  Error (watermarked): {error_watermarked.item():.4f}")
    print(f"  Error (attacked): {error_attacked.item():.4f}")
    
    # Test training step
    print("\n" + "-"*80)
    print("Testing Training Step")
    print("-"*80)
    
    attack_opt = torch.optim.Adam(attack.parameters(), lr=1e-3)
    disc_opt = torch.optim.Adam(discriminator.parameters(), lr=1e-4)
    msg_opt = torch.optim.Adam(message_decoder.parameters(), lr=1e-4)
    
    criterion = AdversarialLoss()
    
    disc_losses, msg_losses, attack_losses = train_adversarial_step(
        clean_pos, watermarked_pos, true_messages,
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

# Import your existing watermarking module
# from batch_spectral_watermarking import BatchSpectralWatermarking

# # Step 1: Generate watermarked meshes
# watermarking = BatchSpectralWatermarking(
#     num_sample_points=512,
#     num_eigenvectors=32,
#     message_length=128
# )

# watermarked_pos, offsets, original_pos, features = watermarking(
#     mesh_vertices, mesh_faces, messages, return_features=True
# )

# # Step 2: Initialize adversarial modules
# from adversarial_modules import (
#     DifferentiableAttack,
#     WatermarkDiscriminator,
#     MessageDecoder,
#     AdversarialLoss,
#     train_adversarial_step
# )

# attack = DifferentiableAttack(batch_size=B, use_rotation=True, use_noise=True)
# discriminator = WatermarkDiscriminator()
# message_decoder = MessageDecoder(message_length=128)

# # Step 3: Train adversarially
# attack_opt = torch.optim.Adam(attack.parameters(), lr=1e-3)
# disc_opt = torch.optim.Adam(discriminator.parameters(), lr=1e-4)
# msg_opt = torch.optim.Adam(message_decoder.parameters(), lr=1e-4)

# criterion = AdversarialLoss()

# for epoch in range(num_epochs):
#     disc_losses, msg_losses, attack_losses = train_adversarial_step(
#         original_pos, watermarked_pos, messages,
#         attack, discriminator, message_decoder,
#         attack_opt, disc_opt, msg_opt,
#         criterion
#     )