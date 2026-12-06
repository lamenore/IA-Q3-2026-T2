"""Compara MLP e RNN na previsão de CO e NO₂."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from .data import ALVOS, CAMINHO_DADOS, Dados, inverter, preparar_dados
from .model import MLPForecaster, RNNForecaster
from .plots import (
    salvar_comparacao,
    salvar_curvas,
    salvar_dispersao,
    salvar_grupos,
    salvar_hiperparametros,
    salvar_previsoes,
)
from .train import metricas, obter_dispositivo, prever, treinar

MODELOS = ("MLP", "RNN")
LRS = (1e-3, 5e-4, 1e-2)
HIDDEN = ((32,), (64, 32), (128, 64))
BATCHES = (16, 64, 256)
OTIMIZADORES = ("adam", "sgd")
DROPOUTS = (0.0, 0.2, 0.4)
JANELAS = (24, 48)
REF = {
    "lr": 1e-3, "hidden": (64, 32), "batch": 64,
    "otimizador": "adam", "dropout": 0.2, "epocas": 50, "seq_len": 24,
}


def _parse_hidden(texto: str) -> tuple[int, ...]:
    partes = [parte for parte in texto.replace(",", "-").split("-") if parte.strip()]
    return tuple(int(parte) for parte in partes)


def _rotulo(cfg: dict) -> str:
    return f"{cfg['lr']:g}-{'-'.join(map(str, cfg['hidden']))}"


def _chave(cfg: dict) -> tuple:
    return (
        cfg["lr"], cfg["hidden"], cfg["batch"],
        cfg["otimizador"], cfg["dropout"], cfg["epocas"], cfg["seq_len"],
    )


def _configuracoes() -> list[tuple[str, str, dict]]:
    entradas = []
    for lr in LRS:
        for hidden in HIDDEN:
            cfg = {**REF, "lr": lr, "hidden": hidden}
            entradas.append(("malha", _rotulo(cfg), cfg))
    for batch in BATCHES:
        cfg = {**REF, "batch": batch}
        entradas.append(("lote", str(batch), cfg))
    for otimizador in OTIMIZADORES:
        cfg = {**REF, "otimizador": otimizador}
        entradas.append(("otimizador", otimizador, cfg))
    for dropout in DROPOUTS:
        cfg = {**REF, "dropout": dropout}
        entradas.append(("dropout", f"{dropout:g}", cfg))
    for seq_len in JANELAS:
        cfg = {**REF, "seq_len": seq_len}
        entradas.append(("janela", str(seq_len), cfg))
    return entradas


def executar(
    nome: str, dados: Dados, dispositivo: torch.device, cfg: dict
) -> tuple[dict, dict, tuple]:
    if nome == "MLP":
        modelo = MLPForecaster(
            dados.n_features, cfg["hidden"], cfg["dropout"], cfg["seq_len"]
        )
    else:
        modelo = RNNForecaster(dados.n_features, cfg["hidden"], cfg["dropout"])

    historico, tempo, melhor_epoca, val_mse = treinar(
        modelo, dados, cfg["lr"], dispositivo,
        batch_size=cfg["batch"], otimizador=cfg["otimizador"], epocas=cfg["epocas"],
    )
    real = inverter(dados.y_test, dados)
    previsto = inverter(prever(modelo, dados.x_test, dispositivo), dados)
    resultados_metricas = metricas(real, previsto)

    linha = {
        "modelo": nome,
        **cfg,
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
    dados_por_janela = {
        n: preparar_dados(CAMINHO_DADOS, seq_len=n) for n in JANELAS
    }

    if args.single:
        cfg = {**REF}
        if args.lr is not None:
            cfg["lr"] = args.lr
        if args.hidden:
            cfg["hidden"] = _parse_hidden(args.hidden)
        entradas = [("único", _rotulo(cfg), cfg)]
    else:
        entradas = _configuracoes()

    # Faz tabela de comparação
    linhas = []
    melhores = {}
    for nome in MODELOS:
        cache = {}
        for grupo, variante, cfg in entradas:
            chave = _chave(cfg)
            if chave not in cache:
                cache[chave] = executar(
                    nome, dados_por_janela[cfg["seq_len"]], dispositivo, cfg
                )
            linha, historico, previsoes = cache[chave]
            registro = {**linha, "grupo": grupo, "variante": variante}
            linhas.append(registro)
            if nome not in melhores or registro["val_mse"] < melhores[nome][0]["val_mse"]:
                melhores[nome] = (registro, historico, previsoes)

    tabela = pd.DataFrame(linhas)
    tabela["hidden"] = tabela["hidden"].apply(lambda h: "x".join(map(str, h)))
    print(tabela.sort_values("val_mse").to_string(index=False))

    caminho_csv = Path("output/resultados.csv")
    caminho_csv.parent.mkdir(parents=True, exist_ok=True)
    tabela.to_csv(caminho_csv, index=False)

    if not args.single:
        for nome in MODELOS:
            salvar_hiperparametros(
                [linha for linha in linhas if linha["modelo"] == nome
                 and linha["grupo"] == "malha"], nome
            )
        for grupo in ("lote", "otimizador", "dropout", "janela"):
            salvar_grupos(tabela, grupo)
        salvar_comparacao(tabela)
    salvar_curvas({nome: melhores[nome][1] for nome in MODELOS})
    dados = dados_por_janela[melhores["MLP"][0]["seq_len"]]
    salvar_previsoes(
        dados,
        melhores["MLP"][2][0],
        {nome: melhores[nome][2][1] for nome in MODELOS},
    )
    salvar_dispersao(
        melhores["MLP"][2][0],
        {nome: melhores[nome][2][1] for nome in MODELOS},
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
