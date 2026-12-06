"""MLP com a janela temporal achatada."""

from __future__ import annotations

import torch
from torch import nn

from .data import ALVOS


class MLPForecaster(nn.Module):
    """Prevê CO e NO₂ na hora seguinte a partir de 24 horas de histórico."""

    def __init__(
        self,
        n_features: int,
        hidden: tuple[int, ...],
        dropout: float = 0.0,
        seq_len: int = 24,
    ) -> None:
        super().__init__()
        camadas: list[nn.Module] = []
        tamanho = seq_len * n_features
        for unidades in hidden:
            camadas += [nn.Linear(tamanho, unidades), nn.ReLU(), nn.Dropout(dropout)]
            tamanho = unidades
        camadas.append(nn.Linear(tamanho, len(ALVOS)))
        self.rede = nn.Sequential(*camadas)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.rede(x.flatten(start_dim=1))


class RNNForecaster(nn.Module):
    """Vanilla RNN com tanh. Prevê CO e NO₂ na hora seguinte a partir de 24 horas de histórico."""

    def __init__(
        self, n_features: int, hidden: tuple[int, ...], dropout: float = 0.2
    ) -> None:
        super().__init__()
        self.camadas = nn.ModuleList()
        entradas = n_features
        for unidades in hidden:
            self.camadas.append(
                nn.RNN(entradas, unidades, batch_first=True, nonlinearity="tanh")
            )
            entradas = unidades

        self.cabecalho = nn.Sequential(
            nn.Linear(entradas, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, len(ALVOS))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for camada in self.camadas:
            x, _ = camada(x)
        return self.cabecalho(x[:, -1, :])
