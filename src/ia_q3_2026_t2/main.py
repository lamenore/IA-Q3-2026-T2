"""Compara MLP e RNN na previsão de CO e NO₂."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from .data import ALVOS, CAMINHO_DADOS, Dados, inverter, preparar_dados
from .model import MLPForecaster, RNNForecaster
from .plots import salvar_curvas, salvar_hiperparametros, salvar_previsoes
from .train import metricas, obter_dispositivo, prever, treinar

MODELOS = ("MLP", "RNN")
LRS = (1e-3, 5e-4, 1e-2)
HIDDEN = ((32,), (64, 32), (128, 64))
LR_PADRAO = 1e-3
HIDDEN_PADRAO = (64, 32)


def _parse_hidden(texto: str) -> tuple[int, ...]:
    partes = [parte for parte in texto.replace(",", "-").split("-") if parte.strip()]
    return tuple(int(parte) for parte in partes)


def executar(
    nome: str,
    dados: Dados,
    dispositivo: torch.device,
    lr: float,
    hidden: tuple[int, ...],
) -> tuple[dict, dict, tuple]:
    if nome == "MLP":
        modelo = MLPForecaster(dados.n_features, hidden)
    else:
        modelo = RNNForecaster(dados.n_features, hidden)

    historico, tempo, melhor_epoca, val_mse = treinar(modelo, dados, lr, dispositivo)
    real = inverter(dados.y_test, dados)
    previsto = inverter(prever(modelo, dados.x_test, dispositivo), dados)
    resultados_metricas = metricas(real, previsto)

    linha = {
        "modelo": nome,
        "lr": lr,
        "hidden": hidden,
        "val_mse": round(val_mse, 5),
        "melhor_epoca": melhor_epoca,
        "tempo_s": round(tempo, 2),
    }
    for alvo in ALVOS:
        for metrica, valor in resultados_metricas[alvo].items():
            linha[f"{alvo}_{metrica}"] = round(valor, 4)
    return linha, historico, (real, previsto)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MLP e RNN para previsão de CO e NO₂")
    parser.add_argument("--single", action="store_true", help="roda uma configuração")
    parser.add_argument("--lr", type=float, help="usado apenas com --single")
    parser.add_argument("--hidden", help="ex.: 64-32; usado apenas com --single")
    args = parser.parse_args(argv)

    dispositivo = obter_dispositivo()
    dados = preparar_dados(CAMINHO_DADOS)

    if args.single:
        configs = [(
            args.lr if args.lr is not None else LR_PADRAO,
            _parse_hidden(args.hidden) if args.hidden else HIDDEN_PADRAO,
        )]
    else:
        configs = [(lr, hidden) for lr in LRS for hidden in HIDDEN]

    linhas = []
    melhores = {}
    for nome in MODELOS:
        for lr, hidden in configs:
            linha, historico, previsoes = executar(nome, dados, dispositivo, lr, hidden)
            linhas.append(linha)
            if nome not in melhores or linha["val_mse"] < melhores[nome][0]["val_mse"]:
                melhores[nome] = (linha, historico, previsoes)

    tabela = pd.DataFrame(linhas)
    tabela["hidden"] = tabela["hidden"].apply(lambda h: "x".join(map(str, h)))
    print(tabela.sort_values("val_mse").to_string(index=False))

    caminho_csv = Path("output/resultados.csv")
    caminho_csv.parent.mkdir(parents=True, exist_ok=True)
    tabela.to_csv(caminho_csv, index=False)

    if not args.single:
        for nome in MODELOS:
            salvar_hiperparametros(
                [linha for linha in linhas if linha["modelo"] == nome], nome
            )
    salvar_curvas({nome: melhores[nome][1] for nome in MODELOS})
    salvar_previsoes(
        dados,
        melhores["MLP"][2][0],
        {nome: melhores[nome][2][1] for nome in MODELOS},
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
