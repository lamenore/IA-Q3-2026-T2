"""Treino e avaliação do MLP."""

from __future__ import annotations

import time

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data import ALVOS, Dados

EPOCHS = 50
BATCH_SIZE = 64
PATIENCE = 10
SEED = 42


def obter_dispositivo() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _carregador(
    x: np.ndarray, y: np.ndarray, embaralhar: bool, batch_size: int
) -> DataLoader:
    conjunto = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32)),
    )
    gerador = torch.Generator().manual_seed(SEED) if embaralhar else None
    return DataLoader(conjunto, batch_size=batch_size, shuffle=embaralhar, generator=gerador)


def treinar(
    modelo: nn.Module,
    dados: Dados,
    lr: float,
    dispositivo: torch.device,
    batch_size: int = BATCH_SIZE,
    otimizador: str = "adam",
    epocas: int = EPOCHS,
) -> tuple[dict, float, int, float]:
    """Retorna (histórico, tempo, melhor época, melhor MSE de validação)."""
    torch.manual_seed(SEED)
    modelo.to(dispositivo)
    treino = _carregador(dados.x_train, dados.y_train, True, batch_size)
    validacao = _carregador(dados.x_val, dados.y_val, False, batch_size)
    if otimizador == "adam":
        otim = torch.optim.Adam(modelo.parameters(), lr=lr)
    elif otimizador == "sgd":
        otim = torch.optim.SGD(modelo.parameters(), lr=lr, momentum=0.9)
    else:
        raise ValueError("otimizador deve ser 'adam' ou 'sgd'")
    MSELoss = nn.MSELoss()

    historico = {"treino": [], "validacao": []}
    melhor = float("inf")
    melhores_pesos = None
    melhor_epoca = 1
    sem_melhora = 0
    inicio = time.perf_counter()

    for epoca in range(1, epocas + 1):
        modelo.train()
        perdas = []
        for x, y in treino:
            x, y = x.to(dispositivo), y.to(dispositivo)
            otim.zero_grad()
            perda = MSELoss(modelo(x), y)
            perda.backward()
            nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            otim.step()
            perdas.append(perda.item())

        modelo.eval()
        perdas_val = []
        with torch.no_grad():
            for x, y in validacao:
                x, y = x.to(dispositivo), y.to(dispositivo)
                perdas_val.append(MSELoss(modelo(x), y).item() * len(x))
        media_val = sum(perdas_val) / len(dados.x_val)
        historico["treino"].append(float(np.mean(perdas)))
        historico["validacao"].append(media_val)

        if media_val < melhor - 1e-6:
            melhor = media_val
            melhor_epoca = epoca
            sem_melhora = 0
            melhores_pesos = {
                k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()
            }
        else:
            sem_melhora += 1

        if sem_melhora >= PATIENCE:
            break

    tempo = time.perf_counter() - inicio
    modelo.load_state_dict(melhores_pesos)
    return historico, tempo, melhor_epoca, melhor


def prever(modelo: nn.Module, x: np.ndarray, dispositivo: torch.device) -> np.ndarray:
    modelo.eval()
    entradas = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(dispositivo)
    with torch.no_grad():
        return modelo(entradas).cpu().numpy()


def metricas(real: np.ndarray, previsto: np.ndarray) -> dict[str, dict[str, float]]:
    resultados = {}
    for j, alvo in enumerate(ALVOS):
        observado = np.asarray(real)[:, j]
        estimado = np.asarray(previsto)[:, j]
        mse = float(mean_squared_error(observado, estimado))
        resultados[alvo] = {
            "MAE": float(mean_absolute_error(observado, estimado)),
            "MSE": mse,
            "RMSE": float(np.sqrt(mse)),
            "R2": float(r2_score(observado, estimado)),
        }
    return resultados
