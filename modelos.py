import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# Cada modelo (e sua grade de hiperparâmetros) vem do seu próprio arquivo, e a base
# set + nov e o protocolo de treino/teste vêm de base_completa.py. Este script só
# treina os três do mesmo jeito, compara lado a lado e gera os gráficos.
import modelo_knn
import modelo_random_forest
import modelo_rna
from base_completa import (ALVO, BASELINES, CONJUNTOS, CONJUNTOS_ANTECIPADA, LIMIAR_CHUVA_MM, PASTA,
                           avaliar_familia, dividir, importancia, mae_por_recorte, montar, tabela_metricas)
from modelo_knn import COR_TEXTO, COR_TEXTO_2

# ==========================================
# 1. CONFIGURAÇÕES
# ==========================================
# Uso: python modelos.py [--antecipada]
# --antecipada: previsão feita com antecedência, sem o tempo do ônibus anterior (resultados/modelos/antecipada/)
# Pré-requisitos (tabelas _completo): preparar_dados.py --completo, clima_completo.py
# e eventos_cge.py --completo.
ANTECIPADA = "--antecipada" in sys.argv
if ANTECIPADA:
    PASTA = PASTA + "/antecipada"
    CONJUNTOS = CONJUNTOS_ANTECIPADA
    BASELINES = ["Média histórica"]  # o ônibus anterior não está disponível com antecedência
os.makedirs(PASTA, exist_ok=True)

# família -> (função que recebe um dicionário de hiperparâmetros e devolve o modelo, grade)
MODELOS = {
    "KNN": (modelo_knn.criar_modelo, modelo_knn.GRADE),
    "Random Forest": (modelo_random_forest.criar_modelo, modelo_random_forest.GRADE),
    "RNA": (modelo_rna.criar_modelo, modelo_rna.GRADE),
}

NOMES_FEATURES = {
    "hora_sin": "Hora do dia (seno)", "hora_cos": "Hora do dia (cosseno)", "fim_de_semana": "Fim de semana",
    "tempo_historico_s": "Mediana histórica do trecho", "comprimento_m": "Comprimento do trecho",
    "tempo_onibus_anterior_s": "Tempo do ônibus anterior", "min_desde_anterior": "Minutos desde o ônibus anterior",
    "chuva_mm": "Chuva na hora (centro)", "chuva_3h_mm": "Chuva nas últimas 3 h (centro)",
    "temperatura_c": "Temperatura", "vento_kmh": "Vento", "chuva_regiao_mm": "Chuva na hora (região)",
    "chuva_regiao_3h_mm": "Chuva nas últimas 3 h (região)", "incidente_flag": "Alagamento do CGE",
}

# Cores: uma por família de modelo (paleta validada); "sem contexto" leva hachura
COR_FAMILIA = {"KNN": "#2a78d6", "Random Forest": "#eb6834", "RNA": "#1baf7a"}
COR_BASELINE = {"Média histórica": "#a3a29c", "Ônibus anterior": "#52514e"}

def familia(nome):
    return nome.split(" (")[0]

def cor(nome):
    return COR_BASELINE.get(nome) or COR_FAMILIA[familia(nome)]

# ==========================================
# 2. GRÁFICOS
# ==========================================
plt.rcParams["hatch.color"] = "#ffffff"
plt.rcParams["hatch.linewidth"] = 1.2

def salvar(fig, nome):
    fig.tight_layout()
    fig.savefig(f"{PASTA}/{nome}", dpi=150)
    plt.close(fig)
    print(f"  gráfico salvo: {PASTA}/{nome}")

def grafico_comparacao(tabela):
    nomes = list(tabela.index)[::-1]
    valores = tabela["MAE (s)"].values[::-1]
    fig, ax = plt.subplots(figsize=(10.5, 7.5))
    for i, (nome, v) in enumerate(zip(nomes, valores)):
        hachura = "///" if "sem contexto" in nome else ("..." if "contexto enxuto" in nome else None)
        ax.barh(i, v, height=0.62, color=cor(nome), hatch=hachura, edgecolor="#fcfcfb", linewidth=2)
        ax.text(v + 1.2, i, f"{v:.1f} s", va="center", color=COR_TEXTO)
    ax.set_yticks(range(len(nomes)))
    ax.set_yticklabels(nomes)
    ax.set_xlim(0, max(valores) * 1.15)
    ax.set_title("Erro absoluto médio no conjunto de teste")
    ax.set_xlabel("MAE (segundos por trecho de ~2 km)")
    ax.grid(axis="y", visible=False)
    legenda = [Patch(facecolor="#a3a29c", hatch="///", edgecolor="#fcfcfb", label="Sem contexto"),
               Patch(facecolor="#a3a29c", hatch="...", edgecolor="#fcfcfb", label="Contexto enxuto"),
               Patch(facecolor="#a3a29c", label="Contexto completo")]
    ax.legend(handles=legenda, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    salvar(fig, "30_comparacao_modelos.png")

def grafico_erro_por_hora(teste, principais):
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for nome in principais:
        erro = (teste["prev_" + nome] - teste[ALVO]).abs().groupby(teste["hora"]).mean()
        erro = erro[erro.index >= 4]
        estilo = {"Média histórica": "--", "Ônibus anterior": ":"}.get(nome, "-")
        ax.plot(erro.index, erro.values, color=cor(nome), linestyle=estilo, marker="o", markersize=4,
                label=nome.replace(" (com contexto)", ""))
    ax.set_title("Erro absoluto médio por hora do dia (teste)")
    ax.set_xlabel("Hora do dia")
    ax.set_ylabel("MAE (s)")
    ax.set_xticks(range(4, 24, 2))
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    salvar(fig, "31_erro_por_hora.png")

def grafico_erro_contexto(teste, principais):
    grupos = {"Sem chuva": teste["chuva_regiao_mm"] < LIMIAR_CHUVA_MM,
              "Com chuva (≥ 0,5 mm/h)": teste["chuva_regiao_mm"] >= LIMIAR_CHUVA_MM}
    if teste["incidente_flag"].sum() >= 20:
        grupos["Alagamento no trecho (CGE)"] = teste["incidente_flag"] == 1
    largura = 0.8 / len(principais)
    fig, ax = plt.subplots(figsize=(11, 5.8))
    for i, nome in enumerate(principais):
        valores = [(teste.loc[m, "prev_" + nome] - teste.loc[m, ALVO]).abs().mean() for m in grupos.values()]
        pos = np.arange(len(grupos)) + (i - (len(principais) - 1) / 2) * largura
        ax.bar(pos, valores, width=largura, color=cor(nome), edgecolor="#fcfcfb", linewidth=2,
               label=nome.replace(" (com contexto)", ""))
        for x, v in zip(pos, valores):
            ax.text(x, v + 2, f"{v:.0f}", ha="center", color=COR_TEXTO, fontsize=9)
    ax.set_xticks(range(len(grupos)))
    ax.set_xticklabels([f"{g}\n{m.sum()} passagens" for g, m in grupos.items()])
    ax.set_title("Erro dos modelos com contexto, por condição (teste)")
    ax.set_ylabel("MAE (s)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    salvar(fig, "32_erro_por_condicao.png")

def grafico_importancia(imp):
    imp = imp.sort_values("importancia")
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.barh([NOMES_FEATURES[f] for f in imp.index], imp["importancia"], xerr=imp["desvio"],
            color=COR_FAMILIA["Random Forest"], height=0.62, error_kw={"ecolor": COR_TEXTO_2, "lw": 1})
    for i, v in enumerate(imp["importancia"]):
        ax.text(max(v, 0) + imp["desvio"].max() + 0.5, i, f"{v:.1f} s", va="center", color=COR_TEXTO, fontsize=9)
    ax.set_title("Importância das variáveis — Random Forest com contexto")
    ax.set_xlabel("Aumento do MAE ao embaralhar a variável (s)")
    ax.grid(axis="y", visible=False)
    salvar(fig, "33_importancia_variaveis_rf.png")

def grafico_previsto_real(teste, modelos):
    fig, eixos = plt.subplots(1, len(modelos), figsize=(5.2 * len(modelos), 5.2), sharey=True)
    for ax, nome in zip(eixos, modelos):
        ax.hexbin(teste[ALVO] / 60, teste["prev_" + nome] / 60, gridsize=50, cmap="Blues", mincnt=1,
                  bins="log", extent=(0, 25, 0, 25))
        ax.plot([0, 25], [0, 25], color=COR_TEXTO_2, linestyle="--", linewidth=1.2)
        ax.set_xlim(0, 25)
        ax.set_ylim(0, 25)
        ax.set_title(nome.replace(" (com contexto)", ""), fontsize=13)
        ax.set_xlabel("Tempo real no trecho (min)")
    eixos[0].set_ylabel("Tempo previsto (min)")
    fig.suptitle("Tempo previsto × real, modelos com contexto (teste)", x=0.01, ha="left",
                 fontweight="bold", fontsize=15)
    salvar(fig, "34_previsto_vs_real.png")

# ==========================================
# 3. EXECUÇÃO
# ==========================================
if __name__ == "__main__":
    inicio = time.time()
    treino_bruto, teste_bruto = dividir(montar())

    teste, configs, modelos_finais = None, [], {}
    for familia_nome, (construir, grade) in MODELOS.items():
        print(f"\n--- {familia_nome} ({len(grade)} configurações na validação) ---")
        teste_familia, cfg, mods = avaliar_familia(familia_nome, construir, grade, treino_bruto, teste_bruto,
                                                   CONJUNTOS)
        if teste is None:
            teste = teste_familia
        else:  # mesmas linhas de teste; só acrescenta as previsões da nova família
            novas = [c for c in teste_familia.columns if c.startswith("prev_") and c not in teste.columns]
            teste = teste.join(teste_familia[novas])
        configs.append(cfg)
        modelos_finais.update(mods)

    nomes = BASELINES + [f"{f} ({c})" for f in MODELOS for c in CONJUNTOS]
    tabela = tabela_metricas(teste, nomes)
    print("\nResultados no conjunto de teste (23/09 e 17–19/11):")
    print(tabela.to_string())
    tabela.to_csv(f"{PASTA}/metricas_modelos.csv")
    pd.concat(configs).to_csv(f"{PASTA}/hiperparametros.csv", index=False)

    por_recorte = mae_por_recorte(teste, nomes)
    print("\nMAE (s) por recorte do teste:")
    print(por_recorte.to_string())
    por_recorte.to_csv(f"{PASTA}/mae_por_recorte.csv")

    print("\nImportância por permutação (Random Forest com contexto)...")
    imp = importancia(modelos_finais["Random Forest (com contexto)"], teste, CONJUNTOS["com contexto"],
                      amostra=20000)
    print(imp.sort_values("importancia", ascending=False).round(2).to_string())
    imp.to_csv(f"{PASTA}/importancia_rf.csv")

    print("\nGerando gráficos...")
    principais = BASELINES + [f"{f} (com contexto)" for f in MODELOS]
    grafico_comparacao(tabela)
    grafico_erro_por_hora(teste, principais)
    grafico_erro_contexto(teste, principais)
    grafico_importancia(imp)
    grafico_previsto_real(teste, [f"{f} (com contexto)" for f in MODELOS])

    colunas = (["linha", "sentido", "trecho", "trecho_nome", "prefixo_veiculo", "t_inicio", "coleta",
                "chuva_regiao_mm", "incidente_flag", ALVO] + [f"prev_{n}" for n in nomes])
    teste[colunas].to_csv(f"{PASTA}/previsoes_teste.csv", index=False)
    print(f"\nConcluído em {(time.time() - inicio) / 60:.1f} min.")
