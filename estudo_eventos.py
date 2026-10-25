import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from modelo_knn import (carregar, adicionar_historico, knn, salvar, CORES_MODELO, COR_TEXTO,
                        COR_TEXTO_2, CORES_LINHA, FEATURES_BASE, FEATURES_CLIMA, FEATURES_EVENTOS, CHAVE_TRECHO)

# ==========================================
# 1. CONFIGURAÇÕES
# ==========================================
# 22/09 é o dia com mais alagamentos do CGE sobre as linhas estudadas
DIA_EVENTO = pd.Timestamp("2026-09-22")
K, PESOS = 50, "distance"  # mesma configuração escolhida em modelo_knn.py

FEATURES_SEM_EVENTO = FEATURES_BASE + FEATURES_CLIMA
FEATURES_COM_EVENTO = FEATURES_BASE + FEATURES_CLIMA + FEATURES_EVENTOS

# ==========================================
# 2. ESTUDO DE CASO: COMO O ALAGAMENTO MUDA O TEMPO DE VIAGEM
# ==========================================
def tempo_relativo(df):
    """Tempo da passagem dividido pela mediana do mesmo trecho e hora nos OUTROS dias."""
    outros = df[df["dia"] != DIA_EVENTO]
    normal = outros.groupby(CHAVE_TRECHO + ["hora"])["tempo_percurso_s"].median().rename("normal_s")
    dia = df[df["dia"] == DIA_EVENTO].join(normal, on=CHAVE_TRECHO + ["hora"]).dropna(subset=["normal_s"])
    dia["relativo"] = dia["tempo_percurso_s"] / dia["normal_s"]
    return dia

def grafico_estudo_de_caso(dia):
    trechos_afetados = dia.loc[dia["incidente_flag"] == 1, CHAVE_TRECHO].drop_duplicates()
    afetado = dia.merge(trechos_afetados.assign(trecho_afetado=True), on=CHAVE_TRECHO, how="left")
    afetado["trecho_afetado"] = afetado["trecho_afetado"].fillna(False).astype(bool)
    linhas_afetadas = trechos_afetados["linha"].unique()
    afetado = afetado[afetado["linha"].isin(linhas_afetadas) & afetado["hora"].between(5, 13)]

    fig, ax = plt.subplots(figsize=(11, 5.8))
    ax.axvspan(6 + 28 / 60, 10 + 20 / 60, color="#2a78d6", alpha=0.08, linewidth=0)
    ax.text(6.55, 0.02, "Alagamento na Av. Santo Amaro\n(CGE, 06:28 – 10:20)", color=COR_TEXTO_2,
            transform=ax.get_xaxis_transform(), fontsize=10)
    for grupo, cor, nome in [(True, "#e34948", "Trechos com alagamento"),
                             (False, COR_TEXTO_2, "Demais trechos das mesmas linhas")]:
        g = afetado[afetado["trecho_afetado"] == grupo]
        serie = g.groupby(g["t_inicio"].dt.floor("30min"))["relativo"].median()
        x = serie.index.hour + serie.index.minute / 60
        ax.plot(x, (serie.values - 1) * 100, color=cor, marker="o", markersize=5, label=nome)
    ax.axhline(0, color=COR_TEXTO_2, linewidth=1)
    ax.set_title("22/09: tempo de viagem em relação a um dia normal")
    ax.set_xlabel("Hora do dia")
    ax.set_ylabel("Tempo acima do normal (%)")
    ax.set_xticks(range(5, 14))
    ax.legend(loc="upper right")
    salvar(fig, "10_estudo_de_caso_alagamento.png")

    resumo = afetado[afetado["hora"].between(6, 10)].groupby("trecho_afetado")["relativo"].median()
    print("Mediana do tempo relativo ao normal entre 6h e 10h de 22/09:")
    print(f"  trechos com alagamento: {(resumo[True] - 1) * 100:+.0f}%")
    print(f"  demais trechos:         {(resumo[False] - 1) * 100:+.0f}%")

# ==========================================
# 3. OS MODELOS ERRAM MAIS DURANTE ALAGAMENTOS?
# ==========================================
def experimento_flag(df):
    """
    Treina em todos os outros dias e testa em 22/09. Mede o erro nas passagens com
    e sem alagamento e verifica se o flag de evento melhora a previsão.
    """
    treino_bruto = df[df["dia"] != DIA_EVENTO]
    treino = adicionar_historico(treino_bruto, treino_bruto)
    teste = adicionar_historico(treino_bruto, df[df["dia"] == DIA_EVENTO])
    n_treino = int(treino["incidente_flag"].sum())
    print(f"\nPassagens com flag = 1 -> treino: {n_treino}, teste (22/09): {int(teste['incidente_flag'].sum())}")

    modelos = {
        "KNN": (knn(K, PESOS), FEATURES_SEM_EVENTO),
        "KNN com flag": (knn(K, PESOS), FEATURES_COM_EVENTO),
    }
    for nome, (modelo, features) in modelos.items():
        modelo.fit(treino[features], treino["tempo_percurso_s"])
        teste["prev_" + nome] = modelo.predict(teste[features])
    teste["prev_Média histórica"] = teste["tempo_historico_s"]

    grupos = {"Sem alagamento": teste["incidente_flag"] == 0, "Com alagamento (CGE)": teste["incidente_flag"] == 1}
    nomes = ["Média histórica"] + list(modelos)
    tabela = pd.DataFrame({
        g: [(teste.loc[m, "prev_" + n] - teste.loc[m, "tempo_percurso_s"]).abs().mean() for n in nomes]
        for g, m in grupos.items()
    }, index=nomes).round(1)
    print("\nMAE (s) em 22/09:")
    print(tabela.to_string())
    if n_treino == 0:
        print("Atenção: nenhum alagamento no treino; o flag não pode ser aprendido (com/sem flag ficam iguais).")
    tabela.to_csv("resultados/metricas_eventos.csv")
    return tabela.loc[["Média histórica", "KNN"]], grupos

def grafico_flag(tabela, grupos):
    cores = {"Média histórica": CORES_MODELO["Média histórica"], "KNN": CORES_MODELO["KNN com contexto"]}
    largura = 0.3
    fig, ax = plt.subplots(figsize=(10, 5.8))
    for i, nome in enumerate(tabela.index):
        pos = np.arange(len(tabela.columns)) + (i - (len(tabela) - 1) / 2) * largura
        ax.bar(pos, tabela.loc[nome], width=largura - 0.03, color=cores[nome], label=nome)
        for x, v in zip(pos, tabela.loc[nome]):
            ax.text(x, v + 2, f"{v:.0f} s", ha="center", color=COR_TEXTO, fontsize=10)
    ax.set_xticks(range(len(tabela.columns)))
    ax.set_xticklabels([f"{g}\n{m.sum()} passagens" for g, m in grupos.items()])
    ax.set_title("Erro dos modelos durante alagamentos — 22/09")
    ax.set_ylabel("MAE (s)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=len(tabela), loc="upper center", bbox_to_anchor=(0.5, -0.16))
    salvar(fig, "11_erro_durante_alagamento.png")

# ==========================================
# 4. EXECUÇÃO
# ==========================================
if __name__ == "__main__":
    df = carregar()
    afetadas = df[df["incidente_flag"] == 1]
    print("Passagens afetadas por alagamento, por dia e linha:")
    print(afetadas.groupby([afetadas["dia"].dt.date, "sentido"]).size().to_string(), "\n")

    grafico_estudo_de_caso(tempo_relativo(df))
    tabela, grupos = experimento_flag(df)
    grafico_flag(tabela, grupos)
