# src/feature_extraction/stgcn_video.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleSTGCN(nn.Module):
    """
    Simplified ST-GCN encoder.

    Expected input: x with shape (B, T, J, C)
      B = batch, T = time steps, J = joints (expected n_joints), C = coords (expected in_channels)

    The module:
      - optionally pads/truncates J and C to the configured sizes
      - permutes to (B, C, J, T)
      - applies 2D convs over (J, T)
      - adaptive-pools over time to produce per-joint features
      - fc -> embedding (L2-normalized)

    Output: tensor (B, embedding_dim)
    """

    def __init__(self, n_joints=33, in_channels=3, hidden=64, embedding_dim=128, dropout=0.3):
        super().__init__()
        self.n_joints = n_joints
        self.in_channels = in_channels

        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=(1,3), padding=(0,1)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, hidden, kernel_size=(1,3), padding=(0,1)),
            nn.BatchNorm2d(hidden),
            nn.ReLU(),
            # will adaptively pool to (n_joints, 1) regardless of input T
            nn.AdaptiveAvgPool2d((n_joints, 1)),
        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(hidden * n_joints, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, embedding_dim)
        )

    def forward(self, x):
        # validate shape
        if x is None:
            raise ValueError("Input is None")
        if x.dim() != 4:
            raise ValueError(f"Expected input of shape (B,T,J,C). Got {tuple(x.shape)}")

        # ensure float
        x = x.float()

        B, T, J, C = x.shape

        # handle joint dimension mismatch (pad or truncate)
        if J != self.n_joints:
            if J < self.n_joints:
                pad_j = torch.zeros((B, T, self.n_joints - J, C), device=x.device, dtype=x.dtype)
                x = torch.cat([x, pad_j], dim=2)
                J = self.n_joints
            else:
                x = x[:, :, :self.n_joints, :]
                J = self.n_joints

        # handle channel mismatch (pad/truncate coordinates)
        if C != self.in_channels:
            if C < self.in_channels:
                pad_c = torch.zeros((B, T, J, self.in_channels - C), device=x.device, dtype=x.dtype)
                x = torch.cat([x, pad_c], dim=3)
                C = self.in_channels
            else:
                x = x[:, :, :, :self.in_channels]
                C = self.in_channels

        # permute to (B, C, J, T) for Conv2d
        x = x.permute(0, 3, 2, 1).contiguous()

        feat = self.net(x)  # (B, hidden, J, 1)
        emb = self.fc(feat)  # (B, embedding_dim)

        # safe L2 normalization
        norm = emb.norm(p=2, dim=1, keepdim=True)
        norm = torch.where(norm == 0, torch.tensor(1.0, device=emb.device, dtype=emb.dtype), norm)
        emb = emb / norm

        return emb
