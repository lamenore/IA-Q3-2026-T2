"""Gráficos salvos em disco."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .data import ALVOS, Dados

sns.set_theme()
PLOT_OUTPUT_DIR = Path("plots")


def _salvar_plot(figura, nome_arquivo: str) -> None:
    PLOT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figura.savefig(PLOT_OUTPUT_DIR / nome_arquivo, dpi=150, bbox_inches="tight")
    plt.close(figura)


def _formatar_valor_parametro(parametro: str, valor) -> str:
    if parametro == "hidden":
        return "x".join(str(unidades) for unidades in valor)
    if parametro == "lr":
        return f"{valor:g}"
    return str(valor)


def salvar_hiperparametros(resultados: list[dict], nome_modelo: str) -> None:
    fig, eixos = plt.subplots(1, 2, figsize=(11.7, 4.5))
    fig.suptitle(f"Impacto dos hiperparâmetros — {nome_modelo} (CO e NO₂)")

    for ax, (parametro, rotulo) in zip(
        eixos, [("lr", "taxa de aprendizado"), ("hidden", "arquitetura")]
    ):
        scores_por_valor = defaultdict(list)
        for resultado in resultados:
            scores_por_valor[resultado[parametro]].append(float(resultado["val_mse"]))

        # Ordem crescente: menor MSE é melhor.
        itens = sorted(scores_por_valor.items(), key=lambda item: mean(item[1]))
        linhas = []
        for valor, scores in itens:
            variante = _formatar_valor_parametro(parametro, valor)
            linhas.append({"variante": variante, "tipo": "Média marginal", "valor": mean(scores)})
            linhas.append({"variante": variante, "tipo": "Melhor combinação", "valor": min(scores)})

        sns.barplot(
            data=pd.DataFrame(linhas),
            x="variante",
            y="valor",
            hue="tipo",
            ax=ax,
        )
        ax.set_title(rotulo)
        ax.set_ylabel("MSE de validação (menor é melhor)")
        ax.set_xlabel("")
        ax.tick_params(axis="x", labelrotation=35)
        ax.legend(title="", fontsize="small")

    fig.tight_layout(rect=(0, 0, 1, 0.92))
    _salvar_plot(fig, f"{nome_modelo.lower()}_hiperparametros.png")


def salvar_curvas(historicos: dict[str, dict]) -> None:
    linhas = []
    for nome, historico in historicos.items():
        for tipo in ("treino", "validacao"):
            for epoca, valor in enumerate(historico[tipo], start=1):
                linhas.append({
                    "modelo": nome,
                    "época": epoca,
                    "tipo": "Treino" if tipo == "treino" else "Validação",
                    "valor": valor,
                })

    fig, eixos = plt.subplots(
        len(historicos), 1, figsize=(9, 4 * len(historicos)), squeeze=False
    )
    for ax, nome in zip(eixos.ravel(), historicos):
        sns.lineplot(
            data=pd.DataFrame([linha for linha in linhas if linha["modelo"] == nome]),
            x="época",
            y="valor",
            hue="tipo",
            ax=ax,
        )
        ax.set(
            xlabel="Época", ylabel="MSE (menor é melhor)",
            title=f"Curvas de treino — {nome}",
        )
        ax.legend(title="", fontsize="small")
    fig.tight_layout()
    _salvar_plot(fig, "curvas_aprendizado.png")


def salvar_previsoes(
    dados: Dados, real: np.ndarray, previstos: dict[str, np.ndarray]
) -> None:
    n = min(168, len(real))
    datas = dados.datas_test[:n]
    fig, eixos = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    for ax, j, alvo in zip(eixos, range(len(ALVOS)), ALVOS):
        linhas = [{"data": datas, "modelo": "Observado", "valor": real[:n, j]}]
        for nome, previsto in previstos.items():
            linhas.append({"data": datas, "modelo": nome, "valor": previsto[:n, j]})
        tabela = pd.concat([pd.DataFrame(linha) for linha in linhas], ignore_index=True)

        sns.lineplot(
            data=tabela,
            x="data",
            y="valor",
            hue="modelo",
            ax=ax,
        )
        ax.set_ylabel(alvo)
        ax.legend(title="", fontsize="small")

    eixos[-1].set_xlabel("Data")
    fig.suptitle("Previsão no conjunto de teste")
    fig.autofmt_xdate()
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _salvar_plot(fig, "previsoes_teste.png")


PANEIS = [
    ("val_mse", "MSE de validação (menor é melhor)"),
    ("CO(GT)_RMSE", "RMSE do CO (menor é melhor)"),
    ("NO2(GT)_RMSE", "RMSE do NO₂ (menor é melhor)"),
    ("tempo_s", "Tempo de treino (s) (menor é melhor)"),
    ("CO(GT)_R2", "R² do CO (maior é melhor)"),
    ("NO2(GT)_R2", "R² do NO₂ (maior é melhor)"),
]


def salvar_grupos(tabela: pd.DataFrame, grupo: str) -> None:
    dados = tabela[tabela["grupo"] == grupo]
    fig, eixos = plt.subplots(2, 3, figsize=(16, 7))
    for ax, (coluna, titulo) in zip(eixos.ravel(), PANEIS):
        sns.barplot(data=dados, x="variante", y=coluna, hue="modelo", ax=ax)
        ax.set(title=titulo, xlabel="", ylabel="")
        ax.legend(title="", fontsize="small")
    fig.suptitle(f"Experimento: {grupo}")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _salvar_plot(fig, f"experimento_{grupo}.png")


def salvar_comparacao(tabela: pd.DataFrame) -> None:
    melhores = tabela.sort_values("val_mse").drop_duplicates("modelo")
    fig, eixos = plt.subplots(2, 3, figsize=(14, 7))
    for ax, (coluna, titulo) in zip(eixos.ravel(), PANEIS):
        sns.barplot(data=melhores, x="modelo", y=coluna, ax=ax)
        ax.set(title=titulo, xlabel="", ylabel="")
    fig.suptitle("Melhor MLP vs. melhor RNN (escolhidos pela validação)")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    _salvar_plot(fig, "comparacao_modelos.png")


def salvar_dispersao(real: np.ndarray, previstos: dict[str, np.ndarray]) -> None:
    linhas = []
    for nome, previsto in previstos.items():
        for j, alvo in enumerate(ALVOS):
            linhas.append(pd.DataFrame({
                "alvo": alvo,
                "modelo": nome,
                "observado": real[:, j],
                "previsto": previsto[:, j],
            }))
    tabela = pd.concat(linhas, ignore_index=True)
    fig, eixos = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, alvo in zip(eixos, ALVOS):
        parte = tabela[tabela["alvo"] == alvo]
        sns.scatterplot(
            data=parte, x="observado", y="previsto", hue="modelo",
            s=12, alpha=0.4, ax=ax,
        )
        limite = [0, float(max(parte["observado"].max(), parte["previsto"].max()))]
        ax.plot(limite, limite, "--", color="gray", linewidth=1)
        ax.set_title(alvo)
        ax.legend(title="", fontsize="small")
    fig.tight_layout()
    _salvar_plot(fig, "dispersao_teste.png")
