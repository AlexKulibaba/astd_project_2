"""
models_deep.py — Deep Learning forecasting models (N-BEATS, PatchTST, TFT).

Uses PyTorch directly for maximum compatibility.
Each model has a consistent interface:
    fit_predict(series, horizon, seasonal_period) -> np.array of length `horizon`
"""

import numpy as np
import warnings
import logging
import os

# Suppress verbose output
warnings.filterwarnings("ignore")
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def _create_windows(series, input_size, horizon):
    """Create sliding window (X, y) pairs for training."""
    X, y = [], []
    for i in range(len(series) - input_size - horizon + 1):
        X.append(series[i : i + input_size])
        y.append(series[i + input_size : i + input_size + horizon])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def _normalize(series):
    """Z-score normalisation; returns (normalised, mean, std)."""
    mu = np.mean(series)
    sigma = np.std(series) + 1e-8
    return (series - mu) / sigma, mu, sigma


def _train_model(model, X_train, y_train, epochs=300, lr=1e-3, batch_size=32,
                 patience=20, val_frac=0.15):
    """Generic PyTorch training loop with early stopping."""
    import copy

    # Split into train / validation (last val_frac of windows)
    n = len(X_train)
    n_val = max(1, int(n * val_frac))
    X_tr, X_val = X_train[:-n_val], X_train[-n_val:]
    y_tr, y_val = y_train[:-n_val], y_train[-n_val:]

    dataset = TensorDataset(
        torch.tensor(X_tr, dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.float32),
    )
    loader = DataLoader(dataset, batch_size=min(batch_size, len(X_tr)), shuffle=True)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.float32)

    best_val_loss = float('inf')
    best_state = None
    wait = 0

    model.train()
    for epoch in range(epochs):
        for xb, yb in loader:
            optimiser.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimiser.step()

        # Validation check
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val_t), y_val_t).item()
        model.train()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)


def _predict_model(model, last_window):
    """Get prediction from a trained model given the last input window."""
    model.eval()
    with torch.no_grad():
        x = torch.tensor(last_window, dtype=torch.float32).unsqueeze(0)
        pred = model(x).squeeze(0).numpy()
    return pred


# ---------------------------------------------------------------------------
# 1. N-BEATS
# ---------------------------------------------------------------------------
class _NBeatsBlock(nn.Module):
    """Single N-BEATS block with fully connected layers."""

    def __init__(self, input_size, horizon, hidden=512, n_layers=4):
        super().__init__()
        layers = [nn.Linear(input_size, hidden), nn.ReLU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden, hidden), nn.ReLU()]
        self.fc = nn.Sequential(*layers)
        self.backcast = nn.Linear(hidden, input_size)
        self.forecast = nn.Linear(hidden, horizon)

    def forward(self, x):
        h = self.fc(x)
        return self.backcast(h), self.forecast(h)


class _NBeats(nn.Module):
    """N-BEATS: stacked blocks with residual connections."""

    def __init__(self, input_size, horizon, n_blocks=30, hidden=512):
        super().__init__()
        self.blocks = nn.ModuleList(
            [_NBeatsBlock(input_size, horizon, hidden=hidden, n_layers=4) for _ in range(n_blocks)]
        )

    def forward(self, x):
        residual = x
        forecast = 0
        for block in self.blocks:
            bc, fc = block(residual)
            residual = residual - bc
            forecast = forecast + fc
        return forecast


def nbeats_forecast(series, horizon, seasonal_period, input_multiplier=None):
    """N-BEATS forecasting (single model)."""
    series = np.asarray(series, dtype=float)
    sp = max(1, seasonal_period)
    
    if input_multiplier is not None:
        input_size = horizon * input_multiplier
        if input_size > len(series) - horizon:
            input_size = len(series) - horizon
    else:
        input_size = min(max(2 * horizon, 2 * sp), len(series) - horizon)
        
    input_size = max(input_size, horizon)  # at least horizon

    norm_series, mu, sigma = _normalize(series)
    X, y = _create_windows(norm_series, input_size, horizon)

    if len(X) < 3:
        return np.full(horizon, series[-1])

    # Best setup for M1 based on paper: 30 blocks, width 512
    model = _NBeats(input_size, horizon, n_blocks=30, hidden=512)
    # Batch size 128 is better for M1 efficiency with larger models
    _train_model(model, X, y, epochs=300, lr=1e-3, batch_size=128, patience=20)

    last_window = norm_series[-input_size:]
    pred = _predict_model(model, last_window)
    return pred * sigma + mu


# ---------------------------------------------------------------------------
# 2. PatchTST
# ---------------------------------------------------------------------------
class _PatchTST(nn.Module):
    """
    Simplified PatchTST: splits input into patches, embeds them,
    and uses a Transformer encoder to produce the forecast.
    """

    def __init__(self, input_size, horizon, patch_len=8, d_model=32, n_heads=2, n_layers=2):
        super().__init__()
        self.patch_len = patch_len
        n_patches = input_size // patch_len
        self.n_patches = n_patches
        self.input_size = input_size

        self.patch_embed = nn.Linear(patch_len, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=0.1, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head = nn.Linear(n_patches * d_model, horizon)

    def forward(self, x):
        # x: (batch, input_size)
        # Truncate to fit patches evenly
        usable = self.n_patches * self.patch_len
        x = x[:, -usable:]
        # (batch, n_patches, patch_len)
        x = x.unfold(1, self.patch_len, self.patch_len)
        x = self.patch_embed(x) + self.pos_embed
        x = self.encoder(x)
        x = x.reshape(x.size(0), -1)
        return self.head(x)


def patchtst_forecast(series, horizon, seasonal_period):
    """PatchTST forecasting."""
    series = np.asarray(series, dtype=float)
    sp = max(1, seasonal_period)
    input_size = min(max(2 * horizon, 2 * sp), len(series) - horizon)
    input_size = max(input_size, horizon)

    # Make input_size divisible by patch_len
    patch_len = min(8, max(4, input_size // 4))
    input_size = (input_size // patch_len) * patch_len
    if input_size < patch_len:
        input_size = patch_len

    norm_series, mu, sigma = _normalize(series)
    X, y = _create_windows(norm_series, input_size, horizon)

    if len(X) < 3:
        return np.full(horizon, series[-1])

    model = _PatchTST(input_size, horizon, patch_len=patch_len, d_model=32, n_heads=2, n_layers=2)
    _train_model(model, X, y, epochs=200, lr=1e-3)

    last_window = norm_series[-input_size:]
    pred = _predict_model(model, last_window)
    return pred * sigma + mu


# ---------------------------------------------------------------------------
# 3. Temporal Fusion Transformer (TFT) — simplified
# ---------------------------------------------------------------------------
class _TFT(nn.Module):
    """
    Simplified TFT: uses gated residual networks and multi-head attention
    over the input sequence to produce the forecast.
    """

    def __init__(self, input_size, horizon, hidden=64, n_heads=2):
        super().__init__()
        self.input_proj = nn.Linear(1, hidden)
        self.pos_embed = nn.Parameter(torch.randn(1, input_size, hidden) * 0.02)

        # Gated residual network
        self.grn_fc1 = nn.Linear(hidden, hidden)
        self.grn_fc2 = nn.Linear(hidden, hidden)
        self.grn_gate = nn.Linear(hidden, hidden)
        self.grn_norm = nn.LayerNorm(hidden)

        # Multi-head attention
        self.attention = nn.MultiheadAttention(hidden, n_heads, dropout=0.1, batch_first=True)
        self.attn_norm = nn.LayerNorm(hidden)

        # Output
        self.head = nn.Sequential(
            nn.Linear(input_size * hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, horizon),
        )

    def forward(self, x):
        # x: (batch, input_size)
        x = x.unsqueeze(-1)  # (batch, input_size, 1)
        x = self.input_proj(x) + self.pos_embed

        # Gated residual network
        residual = x
        x = torch.relu(self.grn_fc1(x))
        x = self.grn_fc2(x)
        gate = torch.sigmoid(self.grn_gate(residual))
        x = self.grn_norm(gate * x + residual)

        # Self-attention
        attn_out, _ = self.attention(x, x, x)
        x = self.attn_norm(x + attn_out)

        # Flatten and project
        x = x.reshape(x.size(0), -1)
        return self.head(x)


def tft_forecast(series, horizon, seasonal_period):
    """TFT forecasting."""
    series = np.asarray(series, dtype=float)
    sp = max(1, seasonal_period)
    input_size = min(max(2 * horizon, 2 * sp), len(series) - horizon)
    input_size = max(input_size, horizon)

    norm_series, mu, sigma = _normalize(series)
    X, y = _create_windows(norm_series, input_size, horizon)

    if len(X) < 3:
        return np.full(horizon, series[-1])

    model = _TFT(input_size, horizon, hidden=48, n_heads=2)
    _train_model(model, X, y, epochs=200, lr=1e-3)

    last_window = norm_series[-input_size:]
    pred = _predict_model(model, last_window)
    return pred * sigma + mu


# ---------------------------------------------------------------------------
# N-BEATS Multi-Seed Ensemble
# ---------------------------------------------------------------------------
def nbeats_ensemble_forecast(series, horizon, seasonal_period):
    """
    Train N-BEATS with multiple input lengths (as per the paper) and average.
    The paper uses input lengths of 2H, 3H, 4H, 5H, 6H, 7H.
    """
    preds = []
    multipliers = [2, 3, 4, 5, 6, 7]
    valid_multipliers = [m for m in multipliers if m * horizon <= len(series) - horizon]
    
    # If series is too short, just fall back to whatever fits
    if not valid_multipliers:
        valid_multipliers = [min(multipliers)]
        
    for m in valid_multipliers:
        # Set seeds for reproducibility
        torch.manual_seed(m * 42 + 7)
        np.random.seed(m * 42 + 7)
        pred = nbeats_forecast(series, horizon, seasonal_period, input_multiplier=m)
        preds.append(pred)
        
    return np.mean(preds, axis=0)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
DEEP_MODELS = {
    "NBEATS": nbeats_forecast,
    "NBEATS_Ens": nbeats_ensemble_forecast,
    "PatchTST": patchtst_forecast,
    "TFT": tft_forecast,
}
# TODO: add more versions of nbeats and run eval
NBEATS_VERSIONS = {
    "NBEATS": nbeats_forecast,
    "NBEATS_Ens": nbeats_ensemble_forecast,
}


if __name__ == "__main__":
    # Quick test with synthetic seasonal data
    np.random.seed(42)
    torch.manual_seed(42)
    t = np.arange(100)
    test_series = 100 + 2 * t + 10 * np.sin(2 * np.pi * t / 12) + np.random.randn(100) * 3

    horizon = 12
    sp = 12

    print("Testing deep learning models on synthetic data:")
    print(f"  Series length: {len(test_series)}, horizon: {horizon}, sp: {sp}")
    print()

    for name, model_fn in DEEP_MODELS.items():
        try:
            pred = model_fn(test_series, horizon, sp)
            print(f"  {name:15s}: {pred[:5]}...")
        except Exception as e:
            import traceback
            print(f"  {name:15s}: FAILED — {e}")
            traceback.print_exc()
