import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from base_completa import montar
from comboios import calcular_intervalos
from modelo_knn import CHAVE_TRECHO, CORES_LINHA, COR_TEXTO, COR_TEXTO_2

# ==========================================
# 1. CONFIGURAÇÕES
# ==========================================
# Uso: python analises_finais.py   (depois de preparar_dados.py --completo, clima_completo.py
#                                    e eventos_cge.py --completo)
# Figuras e números de caracterização do relatório final, com as duas coletas.
PASTA = "resultados/final"
os.makedirs(PASTA, exist_ok=True)

# Classes de chuva na região do trecho, na hora da passagem (mm/h)
CLASSES_CHUVA = [(-0.01, 0.0, "Sem chuva"), (0.0, 2.0, "Fraca\n(até 2 mm/h)"),
                 (2.0, 5.0, "Moderada\n(2–5 mm/h)"), (5.0, np.inf, "Forte\n(≥ 5 mm/h)")]
COR_CHUVA = "#2a78d6"
COR_ALAGADO, COR_NORMAL = "#e34948", COR_TEXTO_2

# Estudos de caso: dia, horas mostradas e descrição dos alagamentos sobre as linhas
CASOS = [
    ("2026-09-22", (7, 13), "22/09 — Av. Santo Amaro × Av. Roque Petroni Jr. e outros"),
    ("2026-11-18", (14, 22), "18/11 — Av. Alcântara Machado, Marginal Pinheiros e outros"),
]

def salvar(fig, nome):
    fig.tight_layout()
    fig.savefig(f"{PASTA}/{nome}", dpi=150)
    plt.close(fig)
    print(f"  gráfico salvo: {PASTA}/{nome}")

# ==========================================
# 2. VELOCIDADE POR LINHA (dias úteis, set + nov)
# ==========================================
def velocidade_por_linha(df):
    uteis = df[df["fim_de_semana"] == 0]
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for linha, cor in CORES_LINHA.items():
        v = uteis[uteis["linha"] == linha].groupby("hora")["velocidade_kmh"].mean()
        v = v[v.index >= 4]
        ax.plot(v.index, v.values, color=cor, marker="o", markersize=4, label=linha)
    ax.set_title("Velocidade média por hora do dia (dias úteis, setembro e novembro)")
    ax.set_xlabel("Hora do dia")
    ax.set_ylabel("Velocidade média (km/h)")
    ax.set_xticks(range(4, 24, 2))
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    salvar(fig, "f1_velocidade_por_linha.png")
    resumo = uteis.groupby(["linha", uteis["hora"].isin([7, 8, 17, 18]).map({True: "pico", False: "fora"})])[
        "velocidade_kmh"].mean().unstack().round(1)
    print("\nVelocidade média (km/h), dias úteis:")
    print(resumo.to_string())

# ==========================================
# 3. EFEITO DA CHUVA NO TEMPO DE VIAGEM
# ==========================================
def efeito_chuva(df):
    """
    Tempo da passagem dividido pelo tempo 'normal' do mesmo trecho, tipo de dia e hora,
    em que o normal é a mediana das passagens sem chuva nas últimas 3 h.
    """
    chave = CHAVE_TRECHO + ["fim_de_semana", "hora"]
    seco = df[df["chuva_regiao_3h_mm"] == 0]
    normal = seco.groupby(chave)["tempo_percurso_s"].median().rename("normal_s")
    d = df.join(normal, on=chave).dropna(subset=["normal_s"])
    d["acima_pct"] = (d["tempo_percurso_s"] / d["normal_s"] - 1) * 100
    d["classe"] = pd.cut(d["chuva_regiao_mm"], [c[0] for c in CLASSES_CHUVA] + [np.inf],
                         labels=[c[2] for c in CLASSES_CHUVA])
    tabela = d.groupby("classe", observed=True).agg(
        passagens=("acima_pct", "size"), mediana_pct=("acima_pct", "median"), media_pct=("acima_pct", "mean"),
        p90_pct=("acima_pct", lambda x: x.quantile(0.9)))
    print("\nTempo acima do normal por intensidade da chuva na região do trecho:")
    print(tabela.round(1).to_string())

    # Diferença em relação às passagens sem chuva (a média do grupo sem chuva fica acima de 0
    # porque atrasos grandes puxam a média para cima; comparamos contra ela)
    tabela["vs_sem_chuva_pp"] = tabela["media_pct"] - tabela["media_pct"].iloc[0]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(tabela))
    ax.bar(x, tabela["vs_sem_chuva_pp"], width=0.6, color=COR_CHUVA, edgecolor="#fcfcfb", linewidth=2)
    for i, v in enumerate(tabela["vs_sem_chuva_pp"]):
        ax.text(i, v + (0.3 if v >= 0 else -0.8), f"{v:+.1f} p.p.", ha="center", color=COR_TEXTO)
    ax.axhline(0, color=COR_TEXTO_2, linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n{n:,} passagens".replace(",", ".") for c, n in
                        zip(tabela.index, tabela["passagens"])])
    ax.set_title("Tempo de viagem em relação às passagens sem chuva")
    ax.set_ylabel("Diferença no tempo médio (p.p.)")
    ax.grid(axis="x", visible=False)
    salvar(fig, "f2_efeito_chuva.png")

    horas = df.drop_duplicates("hora_cheia")
    print("\nChuva no centro de SP por coleta (Open-Meteo):")
    print(horas.groupby("coleta")["chuva_mm"].agg(total_mm="sum", max_mm_h="max",
                                                 horas_com_chuva=lambda s: (s >= 0.5).sum()).round(1).to_string())

# ==========================================
# 4. REGULARIDADE E COMBOIOS
# ==========================================
def regularidade():
    p = calcular_intervalos("_completo", "onibus_posicao")
    p["coleta"] = np.where(p["t_passagem"].dt.month == 9, "set", "nov")
    p = p[p["t_passagem"].dt.dayofweek < 5]  # dias úteis, como no relatório parcial
    resumo = p.groupby("linha").agg(
        planejado_min=("planejado_min", "median"), real_mediana_min=("intervalo_min", "median"),
        desvio_padrao_min=("intervalo_min", "std"), comboios_pct=("comboio", "mean"))
    resumo["comboios_pct"] *= 100
    por_coleta = p.groupby(["linha", "coleta"])["comboio"].mean().unstack() * 100
    resumo = resumo.join(por_coleta.add_prefix("comboios_pct_"))
    print(f"\n{len(p)} intervalos entre ônibus (dias úteis) em {p['stop_id'].nunique()} pontos:")
    print(resumo.round(1).to_string())
    faixas = pd.cut(p["hora"], [4, 9, 15, 19, 23], labels=["05h–09h", "10h–15h", "16h–19h", "20h–23h"])
    print("\nComboios (%) por faixa horária:")
    print((p.groupby(["linha", faixas], observed=True)["comboio"].mean().unstack() * 100).round(1).to_string())
    resumo.round(2).to_csv(f"{PASTA}/comboios_resumo.csv")

# ==========================================
# 5. ESTUDOS DE CASO DE ALAGAMENTO
# ==========================================
def estudos_de_caso(df):
    uteis = df[df["fim_de_semana"] == 0]
    fig, eixos = plt.subplots(1, len(CASOS), figsize=(13, 5.2), sharey=True)
    for ax, (dia, (h0, h1), titulo) in zip(eixos, CASOS):
        dia = pd.Timestamp(dia)
        outros = uteis[uteis["dia"] != dia]
        normal = outros.groupby(CHAVE_TRECHO + ["hora"])["tempo_percurso_s"].median().rename("normal_s")
        d = uteis[uteis["dia"] == dia].join(normal, on=CHAVE_TRECHO + ["hora"]).dropna(subset=["normal_s"])
        d["acima_pct"] = (d["tempo_percurso_s"] / d["normal_s"] - 1) * 100

        marcadas = d[d["incidente_flag"] == 1]
        afetados = marcadas[CHAVE_TRECHO].drop_duplicates().assign(afetado=True)
        d = d.merge(afetados, on=CHAVE_TRECHO, how="left")
        d["afetado"] = d["afetado"].fillna(False).astype(bool)
        d = d[d["linha"].isin(afetados["linha"]) & d["hora"].between(h0, h1 - 1)]

        ini, fim = marcadas["t_inicio"].min(), marcadas["t_fim"].max()
        ax.axvspan(ini.hour + ini.minute / 60, fim.hour + fim.minute / 60, color=COR_CHUVA, alpha=0.08,
                   linewidth=0)
        for grupo, cor, nome in [(True, COR_ALAGADO, "Trechos com alagamento"),
                                 (False, COR_NORMAL, "Demais trechos das mesmas linhas")]:
            g = d[d["afetado"] == grupo]
            serie = g.groupby(g["t_inicio"].dt.floor("30min"))["acima_pct"].median()
            ax.plot(serie.index.hour + serie.index.minute / 60, serie.values, color=cor, marker="o",
                    markersize=4, label=nome)
        ax.axhline(0, color=COR_TEXTO_2, linewidth=1)
        ax.set_title(titulo, fontsize=11.5)
        ax.set_xlabel("Hora do dia")
        ax.set_xticks(range(h0, h1 + 1, 2))

        durante = d[d["t_inicio"].between(ini, fim)].groupby("afetado")["acima_pct"].median()
        print(f"\n{dia:%d/%m}: {len(marcadas)} passagens com alagamento em "
              f"{afetados['linha'].nunique()} linhas, {ini:%H:%M}–{fim:%H:%M}. "
              f"Mediana acima do normal durante o evento: alagados {durante.get(True, np.nan):+.0f}%, "
              f"demais {durante.get(False, np.nan):+.0f}%")
    eixos[0].set_ylabel("Tempo acima de um dia útil normal (%)")
    eixos[0].legend(loc="upper left")
    fig.suptitle("Alagamentos do CGE: tempo de viagem em relação a um dia normal", x=0.01, ha="left",
                 fontweight="bold", fontsize=15)
    salvar(fig, "f3_estudos_de_caso_alagamento.png")


# ==========================================
# 6. SÉRIE DE TRECHOS ALAGADOS EM 18/11 (dia de teste) COM OS TRÊS MODELOS
# ==========================================
PREVISOES = "resultados/modelos/previsoes_teste.csv"   # gerado por modelos.py
SERIES = {"Média histórica": (COR_TEXTO_2, "--"), "KNN (com contexto)": ("#2a78d6", "-"),
          "Random Forest (com contexto)": ("#eb6834", "-"), "RNA (com contexto)": ("#1baf7a", "-")}

TITULOS_SERIE = {"607C-10": "chegada ao Terminal Santo Amaro", "4313-10": "Av. Alcântara Machado"}

def serie_alagamento(dia="2026-11-18", horas=(14, 22)):
    t = pd.read_csv(PREVISOES, parse_dates=["t_inicio"])
    t = t[t["t_inicio"].dt.normalize() == pd.Timestamp(dia)]
    marcadas = t[t["incidente_flag"] == 1]
    # Em cada linha afetada, o trecho com mais passagens durante o alagamento
    escolhidos = (marcadas.groupby(["linha", "sentido", "trecho", "trecho_nome"]).size()
                  .sort_values(ascending=False).reset_index().drop_duplicates("linha"))
    fig, eixos = plt.subplots(1, len(escolhidos), figsize=(13, 5), sharey=True)
    for ax, (_, e) in zip(np.atleast_1d(eixos), escolhidos.iterrows()):
        d = t[(t["sentido"] == e["sentido"]) & (t["trecho"] == e["trecho"])
              & t["t_inicio"].dt.hour.between(horas[0], horas[1] - 1)].sort_values("t_inicio")
        x = d["t_inicio"].dt.hour + d["t_inicio"].dt.minute / 60
        m = marcadas[(marcadas["sentido"] == e["sentido"]) & (marcadas["trecho"] == e["trecho"])]
        ax.axvspan(m["t_inicio"].min().hour + m["t_inicio"].min().minute / 60,
                   m["t_inicio"].max().hour + m["t_inicio"].max().minute / 60 + 0.1,
                   color=COR_CHUVA, alpha=0.08, linewidth=0, label="Alagamento no trecho (CGE)")
        ax.scatter(x, d["tempo_percurso_s"] / 60, s=16, color=COR_TEXTO, zorder=3, label="Tempo real")
        for nome, (cor, estilo) in SERIES.items():
            ax.plot(x, d["prev_" + nome] / 60, color=cor, linestyle=estilo, linewidth=1.8,
                    label=nome.replace(" (com contexto)", ""))
        ax.set_title(f"{e['sentido']} — {TITULOS_SERIE.get(e['linha'], e['trecho_nome'])}", fontsize=12)
        ax.set_xlabel("Hora do dia (18/11)")
        ax.set_xticks(range(horas[0], horas[1] + 1, 2))
        print(f"\n{e['sentido']} trecho {e['trecho']} ({e['trecho_nome']}): {len(m)} passagens com alagamento")
        print((m[["tempo_percurso_s"] + ["prev_" + n for n in SERIES]].mean() / 60).round(1).to_string())
    np.atleast_1d(eixos)[0].set_ylabel("Tempo no trecho (min)")
    np.atleast_1d(eixos)[0].legend(loc="upper left", fontsize=9)
    fig.suptitle("Previsões durante os alagamentos de 18/11 (dia de teste)", x=0.01, ha="left",
                 fontweight="bold", fontsize=15)
    salvar(fig, "f4_serie_alagamento_modelos.png")

# ==========================================
# 7. EXECUÇÃO
# ==========================================
if __name__ == "__main__":
    df = montar()
    print("\nPassagens por trecho, por coleta:")
    print(df.groupby("coleta").agg(passagens=("tempo_percurso_s", "size"), dias=("dia", "nunique"),
                                   viagens=("viagem_id", "nunique"), trechos=("trecho_nome", "nunique"),
                                   tempo_medio_min=("tempo_percurso_s", lambda x: x.mean() / 60),
                                   alagamento=("incidente_flag", "sum")).round(1).to_string())
    velocidade_por_linha(df)
    efeito_chuva(df)
    estudos_de_caso(df)
    regularidade()
    if os.path.exists(PREVISOES):
        serie_alagamento()
