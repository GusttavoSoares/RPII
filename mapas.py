import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from preparar_dados import Tracado, carregar_gtfs
from modelo_knn import engine, salvar, PASTA, CORES_LINHA, COR_TEXTO, COR_TEXTO_2, COR_FUNDO

# ==========================================
# 1. CONFIGURAÇÕES
# ==========================================
PICO_MANHA = (7, 9)                    # horas usadas no mapa de velocidade
DIA_ANIMACAO = "2026-09-22"
JANELA_ANIMACAO = ("07:30", "11:00")
COR_ALAGAMENTO = "#e34948"
RAIO_TERRA_MERCATOR = 6378137

# ==========================================
# 2. FUNÇÕES AUXILIARES
# ==========================================
def mercator(lat, lon):
    """Coordenadas em Web Mercator (EPSG:3857), a projeção dos mapas de fundo."""
    x = np.radians(lon) * RAIO_TERRA_MERCATOR
    y = np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)) * RAIO_TERRA_MERCATOR
    return x, y

def mapa_de_fundo(ax):
    try:
        import contextily as cx
        cx.add_basemap(ax, source=cx.providers.Esri.WorldGrayCanvas, attribution_size=7)
    except Exception as erro:
        print(f"  (sem mapa de fundo: {erro})")

def carregar_eventos():
    return pd.read_sql("SELECT * FROM eventos_cge WHERE lat IS NOT NULL", engine)

def carregar_tracados():
    viagens, shapes, _ = carregar_gtfs()
    tracados = {}
    for _, vg in viagens.iterrows():
        shp = shapes[shapes["shape_id"] == vg["shape_id"]]
        tracados[(vg["linha"], vg["direction_id"])] = (Tracado(shp["lat"].values, shp["lon"].values), shp)
    return tracados

# ==========================================
# 3. MAPA: VELOCIDADE NO PICO DA MANHÃ + ALAGAMENTOS
# ==========================================
def mapa_velocidade(tracados, eventos):
    trechos = pd.read_sql(
        "SELECT linha, direction_id, trecho, s_inicio, s_fim, velocidade_kmh, t_inicio FROM tempos_trecho", engine)
    trechos = trechos[trechos["t_inicio"].dt.hour.between(PICO_MANHA[0], PICO_MANHA[1] - 1)]
    vel = trechos.groupby(["linha", "direction_id", "trecho"]).agg(
        s_inicio=("s_inicio", "first"), s_fim=("s_fim", "first"), vel=("velocidade_kmh", "mean")).reset_index()
    vel = vel[vel["direction_id"] == 0]  # um sentido por linha, para os traçados não se sobreporem

    segmentos, valores = [], []
    fig, ax = plt.subplots(figsize=(12, 10))
    for (linha, sentido), (tracado, shp) in tracados.items():
        if sentido != 0:
            continue
        x, y = mercator(shp["lat"].values, shp["lon"].values)
        ax.plot(x, y, color=COR_TEXTO_2, linewidth=1, alpha=0.5)  # trechos de terminal, sem medição
        for _, t in vel[vel["linha"] == linha].iterrows():
            dentro = (tracado.dist_acum >= t["s_inicio"]) & (tracado.dist_acum <= t["s_fim"])
            pts = np.column_stack([x[dentro], y[dentro]])
            segmentos += [pts[i:i + 2] for i in range(len(pts) - 1)]
            valores += [t["vel"]] * (len(pts) - 1)
        ax.annotate(linha, (x[0], y[0]), xytext=(-6, 8), textcoords="offset points", fontsize=10, ha="right",
                    fontweight="bold", color=COR_TEXTO,
                    bbox=dict(boxstyle="round,pad=0.2", fc=COR_FUNDO, ec="none", alpha=0.85))

    linhas = LineCollection(segmentos, cmap="Reds_r", linewidths=5, capstyle="round")
    linhas.set_array(np.array(valores))
    linhas.set_clim(10, 30)
    ax.add_collection(linhas)
    fig.colorbar(linhas, ax=ax, shrink=0.5, pad=0.02, label="Velocidade média 7h–9h (km/h)")

    ex, ey = mercator(eventos["lat"].values, eventos["lon"].values)
    ax.scatter(ex, ey, s=90, marker="o", facecolor=COR_ALAGAMENTO, edgecolor="white", linewidth=1.5, zorder=5)
    ax.legend(handles=[Line2D([], [], marker="o", linestyle="", markersize=9, markerfacecolor=COR_ALAGAMENTO,
                              markeredgecolor="white", label="Alagamento registrado pelo CGE (21–22/09)")],
              loc="lower left", frameon=True, facecolor=COR_FUNDO, edgecolor="none")

    ax.set_aspect("equal")
    ax.margins(0.06)
    ax.set_axis_off()
    ax.set_title("Velocidade no pico da manhã e pontos de alagamento")
    mapa_de_fundo(ax)
    salvar(fig, "12_mapa_velocidade_alagamentos.png")

# ==========================================
# 4. ANIMAÇÃO: ÔNIBUS NA MANHÃ DE 22/09
# ==========================================
def animacao(tracados, eventos):
    ini, fim = (pd.Timestamp(f"{DIA_ANIMACAO} {h}") for h in JANELA_ANIMACAO)
    pos = pd.read_sql(
        "SELECT letreiro_linha AS linha, latitude, longitude, data_hora_extracao FROM posicao_veiculos "
        "WHERE data_hora_extracao BETWEEN %(ini)s AND %(fim)s",
        engine, params={"ini": ini, "fim": fim})
    pos["x"], pos["y"] = mercator(pos["latitude"].values, pos["longitude"].values)
    quadros = sorted(pos["data_hora_extracao"].unique())
    eventos = eventos[eventos["data"].astype(str) == DIA_ANIMACAO].copy()
    eventos["x"], eventos["y"] = mercator(eventos["lat"].values, eventos["lon"].values)
    print(f"  {len(quadros)} quadros entre {quadros[0]:%H:%M} e {quadros[-1]:%H:%M}")

    fig, ax = plt.subplots(figsize=(9, 9.6))
    for (linha, _), (_, shp) in tracados.items():
        x, y = mercator(shp["lat"].values, shp["lon"].values)
        ax.plot(x, y, color=CORES_LINHA[linha], linewidth=1.2, alpha=0.35)
    ax.set_aspect("equal")
    ax.set_axis_off()
    mapa_de_fundo(ax)

    pontos = {l: ax.scatter([], [], s=28, color=c, edgecolor="white", linewidth=0.6, zorder=4)
              for l, c in CORES_LINHA.items()}
    alag = ax.scatter([], [], s=260, marker="o", facecolor="none", edgecolor=COR_ALAGAMENTO, linewidth=2.5, zorder=5)
    # Relógio e status ficam fora do mapa, para não cobrir ônibus nem alagamentos
    relogio = fig.text(0.97, 0.955, "", fontsize=22, fontweight="bold", ha="right", va="center", color=COR_TEXTO)
    status = fig.text(0.03, 0.03, "", fontsize=12, va="bottom", color=COR_ALAGAMENTO)
    legenda = [Line2D([], [], marker="o", linestyle="", markersize=7, markerfacecolor=c, markeredgecolor="white",
                      label=l) for l, c in CORES_LINHA.items()]
    legenda.append(Line2D([], [], marker="o", linestyle="", markersize=12, markerfacecolor="none",
                          markeredgecolor=COR_ALAGAMENTO, markeredgewidth=2, label="Alagamento ativo (CGE)"))
    ax.legend(handles=legenda, loc="lower right", frameon=True, facecolor=COR_FUNDO, edgecolor="none", fontsize=10)
    ax.set_title(f"Ônibus das 5 linhas em {pd.Timestamp(DIA_ANIMACAO):%d/%m} (Olho Vivo)")
    fig.tight_layout(rect=(0, 0.05, 1, 1))

    def desenhar(i):
        agora = pd.Timestamp(quadros[i])
        q = pos[pos["data_hora_extracao"] == quadros[i]]
        for linha, sc in pontos.items():
            sc.set_offsets(q.loc[q["linha"] == linha, ["x", "y"]].values.reshape(-1, 2))
        ativos = eventos[(eventos["inicio"] <= agora) & (eventos["fim"] >= agora)]
        alag.set_offsets(ativos[["x", "y"]].values.reshape(-1, 2))
        relogio.set_text(f"{agora:%H:%M}")
        status.set_text(f"{len(ativos)} ponto(s) de alagamento ativo(s)" if len(ativos) else "")
        return [*pontos.values(), alag, relogio, status]

    anim = FuncAnimation(fig, desenhar, frames=len(quadros), blit=False)
    caminho = f"{PASTA}/13_animacao_onibus_22-09.mp4"
    anim.save(caminho, writer=FFMpegWriter(fps=4, bitrate=2500), dpi=130)
    desenhar(len(quadros) // 3)
    salvar(fig, "13_animacao_quadro.png")
    print(f"  animação salva: {caminho}")

# ==========================================
# 5. EXECUÇÃO
# ==========================================
if __name__ == "__main__":
    tracados = carregar_tracados()
    eventos = carregar_eventos()
    print("Mapa de velocidade...")
    mapa_velocidade(tracados, eventos)
    print("Animação...")
    animacao(tracados, eventos)
