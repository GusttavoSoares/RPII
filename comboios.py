import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from modelo_knn import engine, salvar, CORES_LINHA, COR_TEXTO, COR_TEXTO_2, COR_GRADE

# ==========================================
# 1. CONFIGURAÇÕES
# ==========================================
# Comboio: ônibus chega ao ponto menos de 25% do intervalo planejado depois do anterior
# (ex.: intervalo planejado de 8 min -> chegou menos de 2 min depois)
LIMIAR_COMBOIO = 0.25
INTERVALO_MAX_MIN = 90          # intervalos maiores são falhas de coleta, não de operação
BURACO_COLETA_MIN = 10          # sem extrações por mais que isso = buraco na coleta
HORAS = range(5, 24)
LINHA_DIAGRAMA, SENTIDO_DIAGRAMA = "4313-10", 0
JANELA_DIAGRAMA = ("2026-09-17 05:00", "2026-09-17 10:00")

# ==========================================
# 2. INTERVALOS ENTRE ÔNIBUS EM CADA PONTO
# ==========================================
def buracos_da_coleta(tabela_avl="posicao_veiculos"):
    extracoes = pd.read_sql(f"SELECT DISTINCT data_hora_extracao FROM {tabela_avl} ORDER BY 1", engine)
    t = extracoes["data_hora_extracao"]
    gap = t.diff() > pd.Timedelta(minutes=BURACO_COLETA_MIN)
    return pd.DataFrame({"inicio": t.shift()[gap].values, "fim": t[gap].values})

def intervalo_planejado():
    """Headway do frequencies.txt por linha, sentido e hora (em minutos)."""
    freq = pd.read_sql(
        """
        SELECT r.route_short_name AS linha, t.direction_id::int AS direction_id,
               split_part(f.start_time, ':', 1)::int AS hora, f.headway_secs::int / 60.0 AS planejado_min
        FROM frequencies f JOIN trips t USING (trip_id) JOIN routes r USING (route_id)
        WHERE r.route_short_name IN ('4313-10', '6000-10', '607C-10', '6450-10', '675K-10')
        """, engine)
    return freq.groupby(["linha", "direction_id", "hora"])["planejado_min"].mean().reset_index()

def calcular_intervalos(sufixo="", tabela_avl="posicao_veiculos"):
    """sufixo='_completo' e tabela_avl='onibus_posicao' usam as duas coletas."""
    p = pd.read_sql(f"SELECT * FROM passagens_parada{sufixo}", engine)
    p = p.sort_values(["linha", "direction_id", "stop_sequence", "t_passagem"])
    grupo = p.groupby(["linha", "direction_id", "stop_sequence"])
    p["t_anterior"] = grupo["t_passagem"].shift()
    p["prefixo_anterior"] = grupo["prefixo_veiculo"].shift()
    p["intervalo_min"] = (p["t_passagem"] - p["t_anterior"]).dt.total_seconds() / 60
    p = p.dropna(subset=["intervalo_min"])
    p = p[(p["intervalo_min"] <= INTERVALO_MAX_MIN) & (p["prefixo_veiculo"] != p["prefixo_anterior"])]

    # Intervalos que atravessam um buraco da coleta não são confiáveis
    for _, b in buracos_da_coleta(tabela_avl).iterrows():
        p = p[~((p["t_anterior"] < b["fim"]) & (p["t_passagem"] > b["inicio"]))]

    p["hora"] = p["t_passagem"].dt.hour
    p = p.merge(intervalo_planejado(), on=["linha", "direction_id", "hora"], how="inner")
    p["comboio"] = p["intervalo_min"] < LIMIAR_COMBOIO * p["planejado_min"]
    return p

# ==========================================
# 3. GRÁFICOS
# ==========================================
def grafico_real_planejado(p):
    """Refaz a Figura 1 do artigo com todos os pontos de cada linha (sentido ida)."""
    ida = p[(p["direction_id"] == 0) & p["hora"].isin(HORAS)]
    fig, eixos = plt.subplots(5, 1, figsize=(11, 13), sharex=True)
    for ax, (linha, cor) in zip(eixos, CORES_LINHA.items()):
        d = ida[ida["linha"] == linha]
        real = d.groupby("hora")["intervalo_min"]
        plan = d.groupby("hora")["planejado_min"].first()
        ax.fill_between(real.quantile(0.25).index, real.quantile(0.25), real.quantile(0.75),
                        color=cor, alpha=0.18, linewidth=0, label="50% central dos intervalos reais")
        ax.plot(real.median().index, real.median().values, color=cor, marker="o", markersize=4,
                label="Intervalo real (mediana)")
        ax.plot(plan.index, plan.values, color=COR_TEXTO_2, linestyle="--", label="Planejado (GTFS)")
        ax.set_title(f"{linha} (ida)", fontsize=12)
        ax.set_ylabel("min")
    eixos[0].legend(ncol=3, loc="upper left", fontsize=9)
    eixos[-1].set_xlabel("Hora do dia")
    eixos[-1].set_xticks(list(HORAS))
    fig.suptitle("Intervalo entre ônibus: planejado × real", x=0.02, ha="left", fontsize=15, fontweight="bold")
    salvar(fig, "14_intervalo_real_planejado.png")

def grafico_taxa_comboios(p):
    faixas = pd.cut(p["hora"], [4, 9, 15, 19, 23], labels=["05h–09h", "10h–15h", "16h–19h", "20h–23h"])
    taxa = p.groupby(["linha", faixas], observed=True)["comboio"].mean().unstack() * 100
    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(taxa.values, cmap="Reds", vmin=0, aspect="auto")
    for i in range(taxa.shape[0]):
        for j in range(taxa.shape[1]):
            v = taxa.values[i, j]
            ax.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=12,
                    color="white" if v > taxa.values.max() * 0.6 else COR_TEXTO)
    ax.set_xticks(range(taxa.shape[1]))
    ax.set_xticklabels(taxa.columns)
    ax.set_yticks(range(taxa.shape[0]))
    ax.set_yticklabels(taxa.index)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="% das chegadas em comboio")
    ax.set_title("Chegadas em comboio por linha e faixa horária")
    salvar(fig, "15_taxa_comboios.png")
    return taxa

def grafico_espaco_tempo(p):
    """Cada linha é um ônibus: quando duas linhas se encostam, os ônibus andam colados."""
    ini, fim = map(pd.Timestamp, JANELA_DIAGRAMA)
    leit = pd.read_sql(
        "SELECT viagem_id, t, s FROM leituras_viagem WHERE linha = %(l)s AND direction_id = %(d)s "
        "AND t BETWEEN %(i)s AND %(f)s", engine,
        params={"l": LINHA_DIAGRAMA, "d": SENTIDO_DIAGRAMA, "i": ini, "f": fim})
    comb = p[(p["linha"] == LINHA_DIAGRAMA) & (p["direction_id"] == SENTIDO_DIAGRAMA) & p["comboio"]
             & p["t_passagem"].between(ini, fim)]

    fig, ax = plt.subplots(figsize=(12, 6.5))
    for _, v in leit.groupby("viagem_id"):
        ax.plot(v["t"], v["s"] / 1000, color=CORES_LINHA[LINHA_DIAGRAMA], linewidth=1.2, alpha=0.8)
    ax.scatter(comb["t_passagem"], comb["s"] / 1000, s=14, color="#e34948", zorder=4,
               label=f"Chegada em comboio ({len(comb)} no período)")
    ax.set_title(f"Diagrama espaço-tempo — {LINHA_DIAGRAMA} ida, {ini:%d/%m} das {ini:%Hh} às {fim:%Hh}")
    ax.set_ylabel("Distância percorrida na linha (km)")
    ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%H:%M"))
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.95)
    salvar(fig, "16_diagrama_espaco_tempo.png")

# ==========================================
# 4. EXECUÇÃO
# ==========================================
if __name__ == "__main__":
    p = calcular_intervalos()
    print(f"{len(p)} intervalos entre ônibus calculados em {p['stop_id'].nunique()} pontos")
    resumo = p.groupby("linha").agg(
        intervalo_planejado_min=("planejado_min", "median"), intervalo_real_min=("intervalo_min", "median"),
        desvio_padrao_min=("intervalo_min", "std"), taxa_comboio_pct=("comboio", "mean"))
    resumo["taxa_comboio_pct"] *= 100
    print(resumo.round(1).to_string())
    resumo.round(2).to_csv("resultados/comboios_resumo.csv")

    grafico_real_planejado(p)
    grafico_taxa_comboios(p)
    grafico_espaco_tempo(p)
