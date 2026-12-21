"""Waveform autoencoders compatible with RNA_mod.pretain checkpoints."""
import math
from typing import Any, List, Sequence, Tuple

import torch
from torch import nn


class LinearAE(nn.Module):
    def __init__(self, input_len: int, latent_dim: int, dropout: float = 0.0, **_: Any):
        super().__init__()
        self.encoder = nn.Sequential(nn.Dropout(dropout), nn.Linear(input_len, latent_dim))
        self.decoder = nn.Linear(latent_dim, input_len)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        recon = self.decoder(z)
        return recon, z


class MLPAE(nn.Module):
    def __init__(
        self,
        input_len: int,
        latent_dim: int,
        hidden_dims: Sequence[int] = (256, 128),
        dropout: float = 0.1,
        **_: Any,
    ):
        super().__init__()
        enc_layers: List[nn.Module] = []
        prev = input_len
        for dim in hidden_dims:
            enc_layers.extend([nn.Linear(prev, dim), nn.GELU(), nn.Dropout(dropout)])
            prev = dim
        enc_layers.append(nn.Linear(prev, latent_dim))
        self.encoder = nn.Sequential(*enc_layers)

        dec_layers: List[nn.Module] = []
        prev = latent_dim
        for dim in reversed(hidden_dims):
            dec_layers.extend([nn.Linear(prev, dim), nn.GELU(), nn.Dropout(dropout)])
            prev = dim
        dec_layers.append(nn.Linear(prev, input_len))
        self.decoder = nn.Sequential(*dec_layers)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        recon = self.decoder(z)
        return recon, z


class ConvBlock1D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        dilation: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        padding = ((kernel_size - 1) // 2) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualBlock1D(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        padding = ((kernel_size - 1) // 2) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation),
            nn.BatchNorm1d(channels),
        )
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.net(x))


class ConvDecoder(nn.Module):
    def __init__(
        self,
        input_len: int,
        latent_dim: int,
        channels: int,
        kernel_size: int,
        dropout: float,
        num_blocks: int = 2,
    ):
        super().__init__()
        self.input_len = input_len
        self.channels = channels
        self.project = nn.Sequential(
            nn.Linear(latent_dim, channels * input_len),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        blocks = [
            ConvBlock1D(channels, channels, kernel_size=kernel_size, dropout=dropout)
            for _ in range(num_blocks)
        ]
        self.net = nn.Sequential(*blocks, nn.Conv1d(channels, 1, kernel_size=1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.project(z).view(z.size(0), self.channels, self.input_len)
        out = self.net(h).squeeze(1)
        return out


class Conv1DAE(nn.Module):
    def __init__(
        self,
        input_len: int,
        latent_dim: int,
        channels: Sequence[int] = (32, 64, 128),
        kernel_size: int = 7,
        dropout: float = 0.1,
        **_: Any,
    ):
        super().__init__()
        layers: List[nn.Module] = []
        prev = 1
        for ch in channels:
            layers.append(ConvBlock1D(prev, ch, kernel_size=kernel_size, dropout=dropout))
            prev = ch
        self.encoder_net = nn.Sequential(*layers)
        self.to_latent = nn.Linear(channels[-1] * 2, latent_dim)
        self.decoder = ConvDecoder(input_len, latent_dim, channels[-1], kernel_size, dropout)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder_net(x.unsqueeze(1))
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)
        return self.to_latent(pooled)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        recon = self.decoder(z)
        return recon, z


class ResidualConv1DAE(nn.Module):
    def __init__(
        self,
        input_len: int,
        latent_dim: int,
        channels: int = 64,
        num_blocks: int = 3,
        kernel_size: int = 3,
        dropout: float = 0.1,
        **_: Any,
    ):
        super().__init__()
        self.stem = ConvBlock1D(1, channels, kernel_size=kernel_size, dropout=dropout)
        self.blocks = nn.Sequential(
            *[
                ResidualBlock1D(channels, kernel_size=kernel_size, dilation=1, dropout=dropout)
                for _ in range(num_blocks)
            ]
        )
        self.to_latent = nn.Linear(channels * 2, latent_dim)
        self.decoder = ConvDecoder(input_len, latent_dim, channels, kernel_size, dropout)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.blocks(self.stem(x.unsqueeze(1)))
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)
        z = self.to_latent(pooled)
        recon = self.decoder(z)
        return recon, z


class DilatedConv1DAE(nn.Module):
    def __init__(
        self,
        input_len: int,
        latent_dim: int,
        channels: int = 64,
        dilations: Sequence[int] = (1, 2, 4, 8),
        kernel_size: int = 3,
        dropout: float = 0.1,
        **_: Any,
    ):
        super().__init__()
        self.stem = ConvBlock1D(1, channels, kernel_size=kernel_size, dropout=dropout)
        self.blocks = nn.Sequential(
            *[
                ConvBlock1D(channels, channels, kernel_size=kernel_size, dilation=d, dropout=dropout)
                for d in dilations
            ]
        )
        self.to_latent = nn.Linear(channels * 2, latent_dim)
        self.decoder = ConvDecoder(input_len, latent_dim, channels, kernel_size, dropout)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.blocks(self.stem(x.unsqueeze(1)))
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)
        z = self.to_latent(pooled)
        recon = self.decoder(z)
        return recon, z


class DilatedResidualConv1DAE(nn.Module):
    def __init__(
        self,
        input_len: int,
        latent_dim: int,
        channels: int = 64,
        dilations: Sequence[int] = (1, 2, 4, 8, 16),
        kernel_size: int = 3,
        dropout: float = 0.1,
        **_: Any,
    ):
        super().__init__()
        self.stem = ConvBlock1D(1, channels, kernel_size=kernel_size, dropout=dropout)
        self.blocks = nn.Sequential(
            *[
                ResidualBlock1D(channels, kernel_size=kernel_size, dilation=d, dropout=dropout)
                for d in dilations
            ]
        )
        self.to_latent = nn.Linear(channels * 2, latent_dim)
        self.decoder = ConvDecoder(input_len, latent_dim, channels, kernel_size, dropout)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.blocks(self.stem(x.unsqueeze(1)))
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)
        z = self.to_latent(pooled)
        recon = self.decoder(z)
        return recon, z


class LSTMAE(nn.Module):
    def __init__(
        self,
        input_len: int,
        latent_dim: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
        bidirectional: bool = False,
        **_: Any,
    ):
        super().__init__()
        self.input_len = input_len
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.encoder = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=lstm_dropout,
            batch_first=True,
            bidirectional=bidirectional,
        )
        enc_dim = hidden_size * (2 if bidirectional else 1)
        self.to_latent = nn.Sequential(nn.Dropout(dropout), nn.Linear(enc_dim, latent_dim))
        self.latent_to_seq = nn.Sequential(
            nn.Linear(latent_dim, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.decoder = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.out = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        seq = x.unsqueeze(-1)
        out, _ = self.encoder(seq)
        pooled = out[:, -1, :]
        z = self.to_latent(pooled)
        dec_in = self.latent_to_seq(z).unsqueeze(1).repeat(1, self.input_len, 1)
        dec_out, _ = self.decoder(dec_in)
        recon = self.out(dec_out).squeeze(-1)
        return recon, z


class BiLSTMAE(LSTMAE):
    def __init__(self, *args: Any, **kwargs: Any):
        kwargs["bidirectional"] = True
        super().__init__(*args, **kwargs)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class TransformerAE(nn.Module):
    def __init__(
        self,
        input_len: int,
        latent_dim: int,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        **_: Any,
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        self.input_len = input_len
        self.input_proj = nn.Linear(1, d_model)
        self.pos = PositionalEncoding(d_model, max_len=input_len + 8)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.to_latent = nn.Sequential(nn.LayerNorm(d_model * 2), nn.Linear(d_model * 2, latent_dim))
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, input_len),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.input_proj(x.unsqueeze(-1))
        h = self.encoder(self.pos(h))
        pooled = torch.cat([h.mean(dim=1), h.amax(dim=1)], dim=1)
        z = self.to_latent(pooled)
        recon = self.decoder(z)
        return recon, z


class CNNTransformerAE(nn.Module):
    def __init__(
        self,
        input_len: int,
        latent_dim: int,
        cnn_channels: int = 64,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        kernel_size: int = 7,
        dropout: float = 0.1,
        **_: Any,
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        self.input_len = input_len
        self.cnn = nn.Sequential(
            ConvBlock1D(1, cnn_channels, kernel_size=kernel_size, dropout=dropout),
            ConvBlock1D(cnn_channels, d_model, kernel_size=kernel_size, dropout=dropout),
        )
        self.pos = PositionalEncoding(d_model, max_len=input_len + 8)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.to_latent = nn.Sequential(nn.LayerNorm(d_model * 2), nn.Linear(d_model * 2, latent_dim))
        self.decoder = ConvDecoder(input_len, latent_dim, d_model, kernel_size, dropout)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.cnn(x.unsqueeze(1)).transpose(1, 2)
        h = self.encoder(self.pos(h))
        pooled = torch.cat([h.mean(dim=1), h.amax(dim=1)], dim=1)
        z = self.to_latent(pooled)
        recon = self.decoder(z)
        return recon, z


MODEL_REGISTRY = {
    "LinearAE": LinearAE,
    "MLPAE": MLPAE,
    "Conv1DAE": Conv1DAE,
    "ResidualConv1DAE": ResidualConv1DAE,
    "DilatedConv1DAE": DilatedConv1DAE,
    "DilatedResidualConv1DAE": DilatedResidualConv1DAE,
    "LSTMAE": LSTMAE,
    "BiLSTMAE": BiLSTMAE,
    "TransformerAE": TransformerAE,
    "CNNTransformerAE": CNNTransformerAE,
}


def build_model(
    model_name: str,
    input_len: int,
    latent_dim: int,
    **model_kwargs: Any,
) -> nn.Module:
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model_name={model_name}. Available: {sorted(MODEL_REGISTRY)}")
    model_cls = MODEL_REGISTRY[model_name]
    return model_cls(input_len=input_len, latent_dim=latent_dim, **model_kwargs)
