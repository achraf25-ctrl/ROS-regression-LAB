"""Anomaly detection on telemetry (Phase 4 - optional ML dependency)."""

from __future__ import annotations

try:
    import numpy as np
    import torch
    import torch.nn as nn
except ImportError:
    np = None
    torch = None
    nn = None

from dataclasses import dataclass
from pathlib import Path


@dataclass
class AnomalyResult:
    """Result of anomaly detection."""
    is_anomalous: bool
    reconstruction_error: float
    threshold: float
    anomaly_windows: list[tuple[int, int]]  # (start_idx, end_idx)
    topic_contributions: dict[str, float]  # per-topic contribution to anomaly


class LSTMAutoencoder(nn.Module):
    """LSTM Autoencoder for time-series anomaly detection."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        latent_dim: int = 16,
        num_layers: int = 2,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        # Encoder
        self.encoder_lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers,
            batch_first=True, bidirectional=True
        )
        self.encoder_fc = nn.Linear(hidden_dim * 2, latent_dim)

        # Decoder
        self.decoder_fc = nn.Linear(latent_dim, hidden_dim)
        self.decoder_lstm = nn.LSTM(
            hidden_dim, hidden_dim, num_layers,
            batch_first=True, bidirectional=True
        )
        self.decoder_out = nn.Linear(hidden_dim * 2, input_dim)

    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        batch_size, seq_len, _ = x.shape

        # Encode
        encoded, _ = self.encoder_lstm(x)
        encoded = encoded[:, -1, :]  # Last timestep
        latent = self.encoder_fc(encoded)

        # Decode
        decoded = self.decoder_fc(latent).unsqueeze(1).repeat(1, seq_len, 1)
        decoded, _ = self.decoder_lstm(decoded)
        output = self.decoder_out(decoded)

        return output, latent

    def reconstruction_error(self, x):
        """Compute per-timestep reconstruction error."""
        recon, _ = self.forward(x)
        # MSE per timestep
        error = torch.mean((recon - x) ** 2, dim=-1)  # (batch, seq_len)
        return error


class TemporalConvAutoencoder(nn.Module):
    """Temporal Convolutional Autoencoder."""

    def __init__(
        self,
        input_dim: int,
        channels: list[int] = [64, 32, 16],
        kernel_size: int = 5,
    ):
        super().__init__()
        self.input_dim = input_dim

        # Encoder
        encoder_layers = []
        in_ch = input_dim
        for out_ch in channels:
            encoder_layers.extend([
                nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size//2),
                nn.ReLU(),
                nn.BatchNorm1d(out_ch),
            ])
            in_ch = out_ch
        self.encoder = nn.Sequential(*encoder_layers)

        # Decoder
        decoder_layers = []
        for out_ch in reversed(channels[:-1]):
            decoder_layers.extend([
                nn.ConvTranspose1d(in_ch, out_ch, kernel_size, padding=kernel_size//2),
                nn.ReLU(),
                nn.BatchNorm1d(out_ch),
            ])
            in_ch = out_ch
        decoder_layers.append(nn.Conv1d(in_ch, input_dim, kernel_size, padding=kernel_size//2))
        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x):
        # x: (batch, seq_len, input_dim) -> (batch, input_dim, seq_len)
        x = x.transpose(1, 2)
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded.transpose(1, 2)  # Back to (batch, seq_len, input_dim)

    def reconstruction_error(self, x):
        recon = self.forward(x)
        error = torch.mean((recon - x) ** 2, dim=-1)
        return error


def prepare_telemetry_data(
    bag_paths: list[Path],
    topics: list[str],
    sequence_length: int = 100,
    stride: int = 50,
) -> tuple[np.ndarray, list[str]]:
    """
    Prepare telemetry data for training.

    Returns:
        (data_array, topic_names) where data_array is (n_sequences, seq_len, n_features)
    """
    if np is None:
        raise ImportError("numpy required")

    all_sequences = []
    topic_names = []

    for bag_path in bag_paths:
        # This would extract time series from bag
        # Placeholder implementation
        pass

    return np.array(all_sequences), topic_names


def train_autoencoder(
    model: nn.Module,
    train_data: np.ndarray,
    val_data: np.ndarray,
    epochs: int = 100,
    batch_size: int = 32,
    lr: float = 1e-3,
    device: str = "cpu",
) -> dict:
    """
    Train autoencoder on normal data only.

    Args:
        model: Pre-initialized autoencoder model (LSTMAutoencoder or TemporalConvAutoencoder)
        train_data: Training data (n_samples, seq_len, n_features)
        val_data: Validation data
        epochs: Number of epochs
        batch_size: Batch size
        lr: Learning rate
        device: Device to train on

    Returns:
        Training history dictionary
    """
    if torch is None:
        raise ImportError("PyTorch required")

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    train_tensor = torch.FloatTensor(train_data).to(device)
    val_tensor = torch.FloatTensor(val_data).to(device)

    history = {"train_loss": [], "val_loss": []}

    for epoch in range(epochs):
        model.train()
        permutation = torch.randperm(train_tensor.size(0))
        epoch_loss = 0.0

        for i in range(0, len(train_tensor), batch_size):
            indices = permutation[i:i+batch_size]
            batch = train_tensor[indices]

            optimizer.zero_grad()
            output = model(batch)
            # Handle models that return (output, latent) tuple
            if isinstance(output, tuple):
                recon = output[0]
            else:
                recon = output
            loss = criterion(recon, batch)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        # Validation
        model.eval()
        with torch.no_grad():
            val_output = model(val_tensor)
            if isinstance(val_output, tuple):
                val_recon = val_output[0]
            else:
                val_recon = val_output
            val_loss = criterion(val_recon, val_tensor).item()

        history["train_loss"].append(epoch_loss / max(1, len(train_tensor) // batch_size))
        history["val_loss"].append(val_loss)

    return history


def calibrate_threshold(
    model: nn.Module,
    normal_data: np.ndarray,
    target_fpr: float = 0.05,
    device: str = "cpu",
) -> float:
    """
    Calibrate anomaly threshold on held-out normal data.

    Args:
        model: Trained autoencoder
        normal_data: Normal (non-anomalous) data
        target_fpr: Target false positive rate

    Returns:
        Threshold value
    """
    if torch is None:
        raise ImportError("PyTorch required")

    model.eval()
    with torch.no_grad():
        data_tensor = torch.FloatTensor(normal_data).to(device)
        errors = model.reconstruction_error(data_tensor).cpu().numpy()

    # Use per-sequence max error
    max_errors = np.max(errors, axis=1)
    threshold = np.percentile(max_errors, (1 - target_fpr) * 100)

    return float(threshold)


def detect_anomalies(
    model: nn.Module,
    data: np.ndarray,
    threshold: float,
    device: str = "cpu",
) -> list[AnomalyResult]:
    """
    Detect anomalies in new data.

    Args:
        model: Trained autoencoder
        data: Input data (n_sequences, seq_len, n_features)
        threshold: Anomaly threshold
        device: Device to run on

    Returns:
        List of AnomalyResult per sequence
    """
    if torch is None:
        raise ImportError("PyTorch required")

    model.eval()
    results = []

    with torch.no_grad():
        data_tensor = torch.FloatTensor(data).to(device)
        errors = model.reconstruction_error(data_tensor).cpu().numpy()

    for seq_idx in range(data.shape[0]):
        seq_errors = errors[seq_idx]
        max_error = np.max(seq_errors)
        is_anomalous = bool(max_error > threshold)  # Ensure Python bool

        # Find anomalous windows
        anomaly_windows = []
        in_anomaly = False
        start = 0
        for i, err in enumerate(seq_errors):
            if err > threshold and not in_anomaly:
                in_anomaly = True
                start = i
            elif err <= threshold and in_anomaly:
                in_anomaly = False
                anomaly_windows.append((start, i))
        if in_anomaly:
            anomaly_windows.append((start, len(seq_errors)))

        results.append(AnomalyResult(
            is_anomalous=is_anomalous,
            reconstruction_error=float(max_error),
            threshold=threshold,
            anomaly_windows=anomaly_windows,
            topic_contributions={},  # Would need per-topic errors
        ))

    return results


def zscore_baseline(
    normal_data: np.ndarray,
    test_data: np.ndarray,
    threshold: float = 3.0,
) -> list[AnomalyResult]:
    """
    Baseline anomaly detection using z-score per feature.

    Args:
        normal_data: Normal data for computing statistics (n_samples, seq_len) or (n_samples, seq_len, n_features)
        test_data: Data to test (same shape as normal_data)
        threshold: Z-score threshold

    Returns:
        List of AnomalyResult
    """
    if np is None:
        raise ImportError("numpy required")

    # Handle both 2D (n_samples, seq_len) and 3D (n_samples, seq_len, n_features)
    if normal_data.ndim == 2:
        # Add feature dimension
        normal_data = normal_data[:, :, np.newaxis]
        test_data = test_data[:, :, np.newaxis]

    # Compute mean/std per feature per timestep across normal samples
    # normal_data: (n_normal, seq_len, n_features) -> mean: (seq_len, n_features)
    mean = np.mean(normal_data, axis=0)
    std = np.std(normal_data, axis=0) + 1e-8

    results = []
    for seq_idx in range(test_data.shape[0]):
        seq = test_data[seq_idx]  # (seq_len, n_features)
        z_scores = np.abs((seq - mean) / std)  # (seq_len, n_features)
        # Per-timestep max z-score across features
        per_timestep_max = np.max(z_scores, axis=1)  # (seq_len,)
        max_z = np.max(per_timestep_max)
        is_anomalous = max_z > threshold

        anomaly_windows = []
        in_anomaly = False
        start = 0
        for i, z in enumerate(per_timestep_max):
            if z > threshold and not in_anomaly:
                in_anomaly = True
                start = i
            elif z <= threshold and in_anomaly:
                in_anomaly = False
                anomaly_windows.append((start, i))
        if in_anomaly:
            anomaly_windows.append((start, len(per_timestep_max)))

        results.append(AnomalyResult(
            is_anomalous=is_anomalous,
            reconstruction_error=float(max_z),
            threshold=threshold,
            anomaly_windows=anomaly_windows,
            topic_contributions={},
        ))

    return results
