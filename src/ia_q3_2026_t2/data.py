"""Leitura e preparação da série temporal de qualidade do ar."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

CAMINHO_DADOS = Path("data/air_quality.csv")
ALVOS = ("CO(GT)", "NO2(GT)")
SEQ_LEN = 24


@dataclass
class Dados:
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    datas_test: pd.DatetimeIndex
    colunas: list[str]
    scaler: StandardScaler

    @property
    def n_features(self) -> int:
        return self.x_train.shape[2]


def carregar_serie(caminho: Path = CAMINHO_DADOS) -> tuple[pd.DataFrame, np.ndarray]:
    tabela = pd.read_csv(caminho)
    datas = pd.to_datetime(
        tabela.pop("Date") + " " + tabela.pop("Time"),
        format="%m/%d/%Y %H:%M:%S",
    )
    serie = tabela.apply(pd.to_numeric, errors="coerce")
    serie.index = pd.DatetimeIndex(datas, name="data")
    serie = serie.sort_index()

    # Horas em que algum alvo não foi medido não podem virar rótulo, mesmo depois
    # da interpolação usada nas variáveis de entrada.
    alvos = list(ALVOS)
    valido = serie[alvos].notna().all(axis=1) & ~serie[alvos].eq(-200).any(axis=1)

    serie = (
        serie.replace(-200, np.nan)
        .drop(columns=["NMHC(GT)"])
        .interpolate(method="time", limit=24, limit_direction="both")
        .dropna()
    )

    # Codificação cíclica do relógio, usada pelos dois modelos da mesma forma.
    hora, dia = serie.index.hour, serie.index.dayofweek
    serie["hora_sin"] = np.sin(2 * np.pi * hora / 24)
    serie["hora_cos"] = np.cos(2 * np.pi * hora / 24)
    serie["dia_sin"] = np.sin(2 * np.pi * dia / 7)
    serie["dia_cos"] = np.cos(2 * np.pi * dia / 7)

    return serie, valido.reindex(serie.index).to_numpy()


def preparar_dados(caminho: Path = CAMINHO_DADOS) -> Dados:
    serie, alvo_valido = carregar_serie(caminho)
    n_treino = int(len(serie) * 0.7)
    n_val = int(len(serie) * 0.85)
    scaler = StandardScaler().fit(serie.iloc[:n_treino])

    normalizado = scaler.transform(serie).astype(np.float32)
    indices_alvo = [serie.columns.get_loc(alvo) for alvo in ALVOS]

    # Uma janela de 24 horas prevê as duas colunas-alvo na hora seguinte.
    inicios = np.arange(SEQ_LEN, len(serie))
    inicios = inicios[alvo_valido[inicios]]
    x = np.stack([normalizado[i - SEQ_LEN:i] for i in inicios])
    y = np.stack([normalizado[i, indices_alvo] for i in inicios])

    treino = inicios < n_treino
    validacao = (inicios >= n_treino) & (inicios < n_val)
    teste = inicios >= n_val

    return Dados(
        x_train=x[treino], y_train=y[treino],
        x_val=x[validacao], y_val=y[validacao],
        x_test=x[teste], y_test=y[teste],
        datas_test=serie.index[inicios[teste]],
        colunas=list(serie.columns),
        scaler=scaler,
    )


def inverter(valores: np.ndarray, dados: Dados) -> np.ndarray:
    """Converte as duas saídas padronizadas de volta às unidades originais."""
    valores = np.asarray(valores, dtype=np.float64)
    posicoes = [dados.colunas.index(alvo) for alvo in ALVOS]
    linhas = np.zeros((len(valores), len(dados.colunas)))
    for j, posicao in enumerate(posicoes):
        linhas[:, posicao] = valores[:, j]
    return dados.scaler.inverse_transform(linhas)[:, posicoes]
