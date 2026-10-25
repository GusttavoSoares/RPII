import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from modelo_knn import engine, salvar, CORES_LINHA, COR_TEXTO, COR_TEXTO_2, COR_FUNDO
from mapas import mercator, mapa_de_fundo, carregar_tracados

# ==========================================
# 1. CONFIGURAÇÕES
# ==========================================
# Com uma leitura a cada ~3 min, não dá para medir a parada comum num ponto (20–60 s).
# Medimos as PARADAS LONGAS: duas leituras seguidas com o ônibus praticamente no mesmo lugar.
DT_MIN_S, DT_MAX_S = 120, 420      # par de leituras consecutivas (2 a 7 min)
DESLOCAMENTO_MAX_M = 30            # andou menos que isso = parado
RAIO_TERMINAL_M = 300              # perto do início/fim do traçado = terminal
RAIO_PONTO_M = 50                  # perto de um ponto de ônibus = parado no ponto

COR_TIPO = {"Ponto de ônibus": "#2a78d6", "Fora de ponto (trânsito, semáforo)": "#eb6834"}

# ==========================================
# 2. DETECÇÃO
# ==========================================
def detectar_paradas():
    leit = pd.read_sql("SELECT * FROM leituras_viagem", engine).sort_values(["viagem_id", "t"])
    g = leit.groupby("viagem_id")
    leit["dt_s"] = g["t"].diff().dt.total_seconds()
    leit["ds_m"] = g["s"].diff()
    leit["s_anterior"] = g["s"].shift()
    paradas = leit[leit["dt_s"].between(DT_MIN_S, DT_MAX_S) & (leit["ds_m"].abs() < DESLOCAMENTO_MAX_M)].copy()
    paradas["s_parada"] = (paradas["s"] + paradas["s_anterior"]) / 2
    paradas["minutos"] = paradas["dt_s"] / 60

    # Comprimento de cada traçado e pontos de ônibus de cada linha/sentido
    comprimento = {k: t.comprimento for k, (t, _) in carregar_tracados().items()}
    paradas["comprimento"] = [comprimento[(l, d)] for l, d in zip(paradas["linha"], paradas["direction_id"])]
    pontos = pd.read_sql("SELECT DISTINCT linha, direction_id, stop_id, stop_name, s FROM passagens_parada", engine)

    tipos, nomes, s_pontos = [], [], []
    for _, p in paradas.iterrows():
        pts = pontos[(pontos["linha"] == p["linha"]) & (pontos["direction_id"] == p["direction_id"])]
        i = (pts["s"] - p["s_parada"]).abs().idxmin()
        perto = abs(pts.at[i, "s"] - p["s_parada"]) <= RAIO_PONTO_M
        if p["s_parada"] < RAIO_TERMINAL_M or p["s_parada"] > p["comprimento"] - RAIO_TERMINAL_M:
            tipos.append("Terminal")
        elif perto:
            tipos.append("Ponto de ônibus")
        else:
            tipos.append("Fora de ponto (trânsito, semáforo)")
        nomes.append(pts.at[i, "stop_name"] if perto else None)
        s_pontos.append(p["s_parada"])
    paradas["tipo"] = tipos
    paradas["ponto"] = nomes
    return paradas, leit

def localizar(paradas):
    """Converte a posição ao longo da linha (s) de volta para latitude/longitude."""
    tracados = carregar_tracados()
    lat, lon = np.empty(len(paradas)), np.empty(len(paradas))
    for i, (_, p) in enumerate(paradas.iterrows()):
        tracado, shp = tracados[(p["linha"], p["direction_id"])]
        j = np.abs(tracado.dist_acum - p["s_parada"]).argmin()
        lat[i], lon[i] = shp["lat"].values[j], shp["lon"].values[j]
    return paradas.assign(lat=lat, lon=lon)

# ==========================================
# 3. GRÁFICOS
# ==========================================
def grafico_por_linha(paradas, leit):
    """Minutos parados (em paradas longas) por viagem, fora dos terminais."""
    viagens = leit.groupby("linha")["viagem_id"].nunique()
    no_caminho = paradas[paradas["tipo"] != "Terminal"]
    por_viagem = no_caminho.groupby(["linha", "tipo"])["minutos"].sum().unstack().div(viagens, axis=0)
    por_viagem = por_viagem[list(COR_TIPO)]

    fig, ax = plt.subplots(figsize=(10, 5.2))
    base = np.zeros(len(por_viagem))
    for tipo, cor in COR_TIPO.items():
        ax.barh(por_viagem.index, por_viagem[tipo], left=base, color=cor, height=0.6, label=tipo,
                edgecolor=COR_FUNDO, linewidth=2)
        base += por_viagem[tipo].values
    for i, total in enumerate(base):
        ax.text(total + 0.05, i, f"{total:.1f} min", va="center", color=COR_TEXTO)
    ax.invert_yaxis()
    ax.set_title("Tempo parado por viagem em paradas de 3 min ou mais (fora dos terminais)")
    ax.set_xlabel("Minutos por viagem")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    salvar(fig, "17_tempo_parado_por_linha.png")
    return por_viagem

def grafico_pontos_criticos(paradas, n=12):
    no_ponto = paradas[paradas["tipo"] == "Ponto de ônibus"]
    dias = paradas["t"].dt.normalize().nunique()
    top = (no_ponto.groupby(["linha", "ponto"])["minutos"].sum() / dias).sort_values().tail(n)
    rotulos = [f"{p}  ({l})" for l, p in top.index]
    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.barh(rotulos, top.values, color=[CORES_LINHA[l] for l, _ in top.index], height=0.65)
    for i, v in enumerate(top.values):
        ax.text(v + 0.3, i, f"{v:.0f} min/dia", va="center", color=COR_TEXTO, fontsize=10)
    ax.set_title("Pontos com mais tempo parado (paradas ≥ 3 min)")
    ax.set_xlabel("Minutos parados por dia, somando todos os ônibus da linha")
    ax.grid(axis="y", visible=False)
    salvar(fig, "18_pontos_com_mais_tempo_parado.png")
    return top

def mapa_paradas(paradas):
    p = localizar(paradas[paradas["tipo"] != "Terminal"])
    p["x"], p["y"] = mercator(p["lat"].values, p["lon"].values)
    fig, ax = plt.subplots(figsize=(12, 10))
    for (linha, _), (_, shp) in carregar_tracados().items():
        x, y = mercator(shp["lat"].values, shp["lon"].values)
        ax.plot(x, y, color=CORES_LINHA[linha], linewidth=1.5, alpha=0.6)
    hb = ax.hexbin(p["x"], p["y"], C=p["minutos"], reduce_C_function=np.sum, gridsize=70, cmap="Reds",
                   mincnt=1, bins="log", zorder=3)
    fig.colorbar(hb, ax=ax, shrink=0.5, pad=0.02, label="Minutos parados na semana (escala log)")
    ax.legend(handles=[Line2D([], [], color=c, linewidth=2, label=l) for l, c in CORES_LINHA.items()],
              loc="lower right", frameon=True, facecolor=COR_FUNDO, edgecolor="none")
    ax.set_aspect("equal")
    ax.margins(0.04)
    ax.set_axis_off()
    ax.set_title("Onde os ônibus ficam parados 3 min ou mais (fora dos terminais)")
    mapa_de_fundo(ax)
    salvar(fig, "19_mapa_paradas_longas.png")

# ==========================================
# 4. EXECUÇÃO
# ==========================================
if __name__ == "__main__":
    paradas, leit = detectar_paradas()
    pares = leit["dt_s"].between(DT_MIN_S, DT_MAX_S).sum()
    print(f"{len(paradas)} paradas longas em {pares} pares de leituras ({len(paradas) / pares * 100:.1f}%)")
    print(paradas.groupby("tipo")["minutos"].agg(["size", "sum"]).rename(
        columns={"size": "ocorrências", "sum": "minutos"}).round(0).to_string())

    por_viagem = grafico_por_linha(paradas, leit)
    print("\nMinutos parados por viagem (fora dos terminais):")
    print(por_viagem.round(2).to_string())
    print("\nPontos com mais tempo parado (min/dia):")
    print(grafico_pontos_criticos(paradas).round(1).iloc[::-1].to_string())
    mapa_paradas(paradas)
