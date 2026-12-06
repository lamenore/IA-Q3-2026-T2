# Trabalho 2 — IA (UFABC): previsão de qualidade do ar

Comparação de duas arquiteturas na previsão de `CO(GT)` e `NO2(GT)` na hora
seguinte, a partir das últimas 24 horas de medições: um **MLP** (baseline) e uma
**RNN Vanilla** com tanh. Ambas usam exatamente os mesmos dados, escala, divisão
cronológica e malha de hiperparâmetros.

## Instalação

O uv é a forma recomendada de configurar o ambiente virtual.

| Máquina | Comando |
| --- | --- |
| Linux + AMD (ROCm 7.2) | `uv sync --extra rocm` |
| Linux + NVIDIA (CUDA 13.0) | `uv sync --extra cu130` |
| Windows + NVIDIA (CUDA 13.0) | `uv sync --extra cu130` |
| CPU | `uv sync --extra cpu` |

Use o mesmo `--extra` em cada `uv run`.

Sem uv, com pip:

```bash
python3.13 -m venv .venv
# ative o venv (. .venv/bin/activate ou .venv\Scripts\activate)
pip install --index-url https://download.pytorch.org/whl/cu130 \
    torch==2.14.1+cu130
pip install -e .
```

Para CPU, `pip install -e '.[cpu]'`. Sem instalação
editável, rode com `PYTHONPATH=src python -m ia_q3_2026_t2.main`.

## Execução

```bash
# Padrão: MLP e RNN em todas as combinações de lr e arquitetura
uv run --extra cu130 ia-q3-2026-t2

# Uma configuração por modelo (padrões: lr=0.001, hidden=64x32)
uv run --extra cu130 ia-q3-2026-t2 --single
uv run --extra cu130 ia-q3-2026-t2 --single --lr 5e-4 --hidden 128-64
```

Para a MLP, `hidden` são as camadas densas; para a RNN, cada posição é uma
camada recorrente com aquela quantidade de unidades. Configurações fixas:
janela 24 h, previsão de 1 h, lote 64, até 50 épocas, early stopping com
paciência 10, Adam, clipping de gradiente 1.0, semente 42. Também é comparada
a janela de entrada: 24 h e 48 h.

A malha padrão combina `lr ∈ {0.001, 0.0005, 0.01}` e
`hidden ∈ {32, 64x32, 128x64}`, e acrescenta estudos isolados de lote
(16/64/256), otimizador (Adam/SGD) e dropout (0/0.2/0.4). Configurações
repetidas entre estudos são treinadas uma vez só. O melhor de cada arquitetura
é escolhido pelo MSE de validação; o teste é avaliado depois.

## Dados

`data/air_quality.csv` contém o dataset Air Quality da UCI (id 360). `-200`
significa ausente; `NMHC(GT)` é descartado. Os valores ausentes das variáveis de
entrada são interpolados, mas janelas cujo alvo não foi medido são excluídas.
São adicionadas quatro codificações cíclicas (hora do dia e dia da semana em
seno/cosseno), usadas pelos dois modelos, totalizando 16 variáveis de entrada.
A normalização é ajustada só no treino e a divisão é cronológica 70/15/15.

## Saídas

- `output/resultados.csv` — uma linha por combinação e modelo, com MAE/MSE/RMSE/R²
  por poluente, melhor época e tempo de treino.
- `plots/mlp_hiperparametros.png` e `plots/rnn_hiperparametros.png` — média
  marginal e melhor combinação por `lr` e arquitetura.
- `plots/experimento_lote.png`, `experimento_otimizador.png`, `experimento_dropout.png`,
  `experimento_janela.png`
  — MSE, RMSE por poluente e tempo de treino por variante, comparando os modelos.
- `plots/comparacao_modelos.png` — melhor MLP vs. melhor RNN.
- `plots/curvas_aprendizado.png` — curvas de treino/validação do melhor de cada modelo.
- `plots/previsoes_teste.png` e `plots/dispersao_teste.png` — observado vs. previsto.

## Versões

Python 3.13, PyTorch 2.14.1 (`+rocm7.2` no Linux/AMD), numpy 2.x, pandas 2.x,
scikit-learn 1.9, matplotlib 3.11. Versões exatas em `uv.lock`.
