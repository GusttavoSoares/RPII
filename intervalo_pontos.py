import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from modelo_knn import engine, salvar, CORES_LINHA, COR_TEXTO, COR_TEXTO_2, COR_FUNDO
from comboios import calcular_intervalos, buracos_da_coleta, intervalo_planejado, INTERVALO_MAX_MIN
from preparar_dados import haversine, OFFSET_SENTIDO_2

# ==========================================
# 1. CONFIGURAÇÕES
# ==========================================
# Os mesmos pontos auditados na Figura 1 do artigo (sentido ida)
PONTOS = {
    "4313-10": "240012630",   # Av. Aricanduva, 6949
    "607C-10": "720015794",   # Parada Monte Alegre
    "675K-10": "7206906",     # Av. Adolfo Pinheiro, 96
    "6450-10": "720015730",   # Parada 1 - Banespa B/C
    "6000-10": "230009861",   # Luís Rota B/C
}
RAIO_M = 150                  # método do artigo
NOVA_PASSAGEM_MIN = 10        # detecções do mesmo ônibus separadas por mais que isso = nova passagem
HORAS = range(5, 24)
COR_150M = "#a3a29c"
COR_ACIMA, COR_ABAIXO = "#e34948", "#2a78d6"

# ==========================================
# 2. MÉTODO DO ARTIGO: ÔNIBUS DETECTADO A ATÉ 150 m DO PONTO
# ==========================================
def intervalos_metodo_150m(linha, stop_id):
    ponto = pd.read_sql("SELECT stop_lat::float AS lat, stop_lon::float AS lon FROM stops WHERE stop_id = %(s)s",
                        engine, params={"s": stop_id}).iloc[0]
    leit = pd.read_sql(
        "SELECT prefixo_veiculo, latitude, longitude, horario_captura_gps AS t FROM posicao_veiculos "
        "WHERE letreiro_linha = %(l)s AND codigo_linha < %(o)s",
        engine, params={"l": linha, "o": OFFSET_SENTIDO_2})
    leit["dist"] = haversine(leit["latitude"], leit["longitude"], ponto["lat"], ponto["lon"])
    perto = leit[leit["dist"] <= RAIO_M].sort_values(["prefixo_veiculo", "t"])

    # Várias leituras do mesmo ônibus perto do ponto contam como uma passagem (a mais próxima)
    nova = perto.groupby("prefixo_veiculo")["t"].diff() > pd.Timedelta(minutes=NOVA_PASSAGEM_MIN)
    perto["passagem"] = nova.groupby(perto["prefixo_veiculo"]).cumsum()
    passagens = perto.loc[perto.groupby(["prefixo_veiculo", "passagem"])["dist"].idxmin()].sort_values("t")

    passagens["intervalo_min"] = passagens["t"].diff().dt.total_seconds() / 60
    passagens["t_anterior"] = passagens["t"].shift()
    passagens = passagens[passagens["intervalo_min"].between(0, INTERVALO_MAX_MIN, inclusive="right")]
    for _, b in buracos_da_coleta().iterrows():
        passagens = passagens[~((passagens["t_anterior"] < b["fim"]) & (passagens["t"] > b["inicio"]))]
    passagens["hora"] = passagens["t"].dt.hour
    return passagens

# ==========================================
# 3. GRÁFICOS
# ==========================================
def grafico_ponto(linha, nome_ponto, stop_id, interp, m150, planejado):
    real = interp.groupby("hora")["intervalo_min"]
    mediana = real.median().reindex(HORAS)
    q1, q3 = real.quantile(0.25).reindex(HORAS), real.quantile(0.75).reindex(HORAS)
    med_150 = m150.groupby("hora")["intervalo_min"].median().reindex(HORAS)
    plan = planejado.reindex(HORAS)
    diferenca = mediana - plan
    cor = CORES_LINHA[linha]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax1.fill_between(HORAS, q1, q3, color=cor, alpha=0.18, linewidth=0)
    ax1.plot(HORAS, plan, color=COR_TEXTO_2, linestyle="--", marker="o", markersize=4)
    ax1.plot(HORAS, med_150, color=COR_150M, linestyle=":", marker="s", markersize=5)
    ax1.plot(HORAS, mediana, color=cor, marker="o", markersize=5)
    ax1.set_ylabel("Intervalo entre ônibus (min)")
    legenda = [
        Line2D([], [], color=COR_TEXTO_2, linestyle="--", marker="o", label="Planejado (GTFS)"),
        Line2D([], [], color=COR_150M, linestyle=":", marker="s", label="Real — método do artigo (raio 150 m)"),
        Line2D([], [], color=cor, marker="o", label="Real — interpolação ao longo da linha (mediana)"),
        plt.Rectangle((0, 0), 1, 1, color=cor, alpha=0.18, label="50% central dos intervalos reais"),
        plt.Rectangle((0, 0), 1, 1, color=COR_ACIMA, label="Ônibus mais espaçados que o planejado"),
        plt.Rectangle((0, 0), 1, 1, color=COR_ABAIXO, label="Ônibus mais frequentes que o planejado"),
    ]
    ax1.set_title(f"Linha {linha} (ida) — ponto {stop_id}, {nome_ponto} — dias úteis")

    cores = [COR_ACIMA if d > 0 else COR_ABAIXO for d in diferenca.fillna(0)]
    ax2.bar(HORAS, diferenca, color=cores, width=0.7)
    ax2.axhline(0, color=COR_TEXTO_2, linewidth=1)
    ax2.set_ylabel("Real − planejado (min)")
    ax2.set_xlabel("Hora do dia")
    ax2.set_xticks(list(HORAS))
    ax2.legend(handles=legenda, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.3), fontsize=10)
    salvar(fig, f"20_intervalo_ponto_{linha}.png")

def grafico_figura1(dados):
    """Versão corrigida da Figura 1 do artigo: os 5 pontos auditados em um único painel."""
    fig, eixos = plt.subplots(3, 2, figsize=(13, 12), sharex=True)
    for ax, (letra, (linha, (nome, stop_id, interp, m150, planejado))) in zip(eixos.flat, zip("abcde", dados.items())):
        real = interp.groupby("hora")["intervalo_min"]
        cor = CORES_LINHA[linha]
        ax.fill_between(HORAS, real.quantile(0.25).reindex(HORAS), real.quantile(0.75).reindex(HORAS),
                        color=cor, alpha=0.18, linewidth=0)
        ax.plot(HORAS, planejado.reindex(HORAS), color=COR_TEXTO_2, linestyle="--", marker="o", markersize=3)
        ax.plot(HORAS, m150.groupby("hora")["intervalo_min"].median().reindex(HORAS), color=COR_150M,
                linestyle=":", marker="s", markersize=3.5)
        ax.plot(HORAS, real.median().reindex(HORAS), color=cor, marker="o", markersize=4)
        ax.set_title(f"({letra}) Linha {linha} — {nome}", fontsize=12)
        ax.set_ylabel("Intervalo (min)")
        ax.set_xticks(list(HORAS)[::2])
    # O painel (d) não tem gráfico abaixo dele (a última célula é a legenda), então mostra o eixo x
    for ax in (eixos[-1, 0], eixos[-2, 1]):
        ax.set_xlabel("Hora do dia")
        ax.tick_params(labelbottom=True)

    legenda = eixos.flat[-1]
    legenda.set_axis_off()
    legenda.legend(handles=[
        Line2D([], [], color=COR_TEXTO_2, linestyle="--", marker="o", label="Planejado (GTFS)"),
        Line2D([], [], color=COR_150M, linestyle=":", marker="s", label="Real — raio de 150 m (método anterior)"),
        Line2D([], [], color=COR_TEXTO, marker="o", label="Real — interpolação (mediana)"),
        plt.Rectangle((0, 0), 1, 1, color=COR_TEXTO_2, alpha=0.18, label="50% central dos intervalos reais"),
    ], loc="center", fontsize=12, title="Sentido ida, dias úteis", title_fontsize=12)
    fig.suptitle("Intervalo entre ônibus planejado e real nos pontos auditados", x=0.02, ha="left",
                 fontsize=15, fontweight="bold")
    salvar(fig, "figura1_corrigida.png")

def grafico_resumo(resumo):
    largura = 0.26
    x = np.arange(len(resumo))
    fig, ax = plt.subplots(figsize=(11, 5.8))
    series = [("Planejado (GTFS)", "planejado", COR_TEXTO_2),
              ("Método do artigo (raio 150 m)", "metodo_150m", COR_150M),
              ("Interpolação ao longo da linha", "interpolacao", "#2a78d6")]
    for i, (nome, col, cor) in enumerate(series):
        ax.bar(x + (i - 1) * largura, resumo[col], width=largura - 0.03, color=cor, label=nome)
        for xi, v in zip(x + (i - 1) * largura, resumo[col]):
            ax.text(xi, v + 0.3, f"{v:.0f}", ha="center", color=COR_TEXTO, fontsize=10)
    rotulos = [f"{l}\n{r['ponto']}\n(150 m detecta {r['deteccao_pct']:.0f}%)" for l, r in resumo.iterrows()]
    ax.set_xticks(x)
    ax.set_xticklabels(rotulos, fontsize=9)
    ax.set_ylabel("Intervalo mediano entre ônibus (min)")
    ax.set_title("O raio de 150 m perde ônibus e infla o intervalo medido")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    salvar(fig, "21_metodo_150m_vs_interpolacao.png")

# ==========================================
# 4. EXECUÇÃO
# ==========================================
if __name__ == "__main__":
    todos = calcular_intervalos()
    plan = intervalo_planejado()
    linhas_resumo, dados_figura1 = {}, {}
    for linha, stop_id in PONTOS.items():
        interp = todos[(todos["stop_id"] == stop_id) & (todos["direction_id"] == 0)]
        nome = interp["stop_name"].iloc[0]
        m150 = intervalos_metodo_150m(linha, stop_id)
        planejado = plan[(plan["linha"] == linha) & (plan["direction_id"] == 0)].set_index("hora")["planejado_min"]
        grafico_ponto(linha, nome, stop_id, interp, m150, planejado)
        dados_figura1[linha] = (nome, stop_id, interp, m150, planejado)

        # Quantas passagens (pela interpolação) o método de 150 m enxergou
        deteccao = len(m150) / max(len(interp), 1) * 100
        linhas_resumo[linha] = {"ponto": nome, "planejado": planejado.reindex(HORAS).median(),
                                "metodo_150m": m150["intervalo_min"].median(),
                                "interpolacao": interp["intervalo_min"].median(), "deteccao_pct": deteccao}

    resumo = pd.DataFrame(linhas_resumo).T
    for c in ["planejado", "metodo_150m", "interpolacao", "deteccao_pct"]:
        resumo[c] = resumo[c].astype(float)
    print(resumo.round(1).to_string())
    resumo.round(2).to_csv("resultados/intervalo_pontos_resumo.csv")
    grafico_resumo(resumo)
    grafico_figura1(dados_figura1)
