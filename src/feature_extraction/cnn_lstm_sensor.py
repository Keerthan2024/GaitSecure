import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNLSTMEncoder(nn.Module):
    """
    CNN-LSTM encoder for sensor gait data.
    Takes 3-channel sensor sequences and outputs fixed-size embeddings.
    """
    
    def __init__(self, in_channels=3, cnn_channels=64, lstm_hidden=128, embedding_dim=128):
        super(CNNLSTMEncoder, self).__init__()
        
        self.in_channels = in_channels
        self.cnn_channels = cnn_channels
        self.lstm_hidden = lstm_hidden
        self.embedding_dim = embedding_dim
        
        # CNN layers for feature extraction
        self.conv1 = nn.Conv1d(in_channels, cnn_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(cnn_channels, cnn_channels, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(cnn_channels, cnn_channels * 2, kernel_size=3, padding=1)
        
        self.bn1 = nn.BatchNorm1d(cnn_channels)
        self.bn2 = nn.BatchNorm1d(cnn_channels)
        self.bn3 = nn.BatchNorm1d(cnn_channels * 2)
        
        self.dropout = nn.Dropout(0.2)
        
        # LSTM layer for temporal modeling
        self.lstm = nn.LSTM(
            input_size=cnn_channels * 2,
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=True,
            dropout=0.2,
            bidirectional=False
        )
        
        # Final embedding layer
        self.embedding_layer = nn.Sequential(
            nn.Linear(lstm_hidden, lstm_hidden // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(lstm_hidden // 2, embedding_dim)
        )
        
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Tensor of shape (batch_size, seq_len, in_channels)
               Sensor sequence with channels typically [accel_x, accel_y, accel_z]
               
        Returns:
            embeddings: Tensor of shape (batch_size, embedding_dim)
        """
        batch_size, seq_len, _ = x.shape
        
        # CNN feature extraction
        # Input: (batch_size, seq_len, in_channels)
        # Conv1d expects: (batch_size, channels, seq_len)
        x = x.transpose(1, 2)  # (batch_size, in_channels, seq_len)
        
        # Apply CNN layers
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        # Back to (batch_size, seq_len, channels) for LSTM
        x = x.transpose(1, 2)  # (batch_size, seq_len, cnn_channels * 2)
        
        # LSTM processing
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Use the final hidden state for embedding
        # hidden shape: (num_layers, batch_size, hidden_size)
        # Take the last layer's hidden state
        final_hidden = hidden[-1]  # (batch_size, lstm_hidden)
        
        # Generate final embedding
        embedding = self.embedding_layer(final_hidden)
        
        # L2 normalize for better similarity comparison
        embedding = F.normalize(embedding, p=2, dim=1)
        
        return embedding


def test_encoder():
    """Test function to verify the encoder works correctly"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create encoder
    encoder = CNNLSTMEncoder(
        in_channels=3,
        cnn_channels=64,
        lstm_hidden=128,
        embedding_dim=128
    ).to(device)
    
    # Test with sample data
    batch_size = 4
    seq_len = 100
    in_channels = 3
    
    # Random sensor data (accelerometer x, y, z)
    x = torch.randn(batch_size, seq_len, in_channels).to(device)
    
    # Forward pass
    with torch.no_grad():
        embeddings = encoder(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {embeddings.shape}")
    print(f"Output norm (should be ~1.0): {torch.norm(embeddings, dim=1).mean().item():.4f}")
    
    # Test similarity computation
    similarity = torch.mm(embeddings, embeddings.t())
    print(f"Similarity matrix diagonal (should be ~1.0): {torch.diag(similarity).mean().item():.4f}")
    
    return encoder


if __name__ == "__main__":
    test_encoder()
