import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sqlalchemy import create_engine
from dotenv import load_dotenv
from sklearn.model_selection import ParameterGrid
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

load_dotenv()

# ==========================================
# 1. CONFIGURAÇÕES
# ==========================================
engine = create_engine(os.getenv("DATABASE_URL"))
PASTA = "resultados"
os.makedirs(PASTA, exist_ok=True)

DIA_TESTE = pd.Timestamp("2026-09-23")
VALORES_K = [1, 3, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300]
CHAVE_TRECHO = ["linha", "direction_id", "trecho"]
JANELA_ANTERIOR_MIN = 60
RAIO_EVENTO_M = 300  # o artigo prevê raio parametrizável de 100 m a 1.000 m

FEATURES_BASE = [
    "hora_sin", "hora_cos",          # horário do dia (cíclico)
    "tempo_historico_s",             # mediana histórica do trecho naquela hora
    "comprimento_m",
    "tempo_onibus_anterior_s",       # ônibus precedente no mesmo trecho
    "min_desde_anterior",
]
FEATURES_CLIMA = ["chuva_mm", "chuva_3h_mm", "temperatura_c", "vento_kmh"]
FEATURES_EVENTOS = ["incidente_flag"]
FEATURES_CONTEXTO = FEATURES_BASE + FEATURES_CLIMA + FEATURES_EVENTOS

# Paleta (categórica validada) e cores de texto/fundo
COR_FUNDO, COR_TEXTO, COR_TEXTO_2, COR_GRADE = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
CORES_LINHA = dict(zip(["4313-10", "6000-10", "607C-10", "6450-10", "675K-10"],
                       ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]))
CORES_MODELO = {
    "Média histórica": "#a3a29c",
    "Ônibus anterior": "#eb6834",
    "KNN sem contexto": "#1baf7a",
    "KNN com contexto": "#2a78d6",
}
PRINCIPAIS = ["Média histórica", "Ônibus anterior", "KNN sem contexto", "KNN com contexto"]

plt.rcParams.update({
    "figure.facecolor": COR_FUNDO, "axes.facecolor": COR_FUNDO, "savefig.facecolor": COR_FUNDO,
    "axes.edgecolor": COR_GRADE, "axes.labelcolor": COR_TEXTO_2, "text.color": COR_TEXTO,
    "xtick.color": COR_TEXTO_2, "ytick.color": COR_TEXTO_2,
    "axes.grid": True, "grid.color": COR_GRADE, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 15, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 12, "font.size": 11, "legend.frameon": False, "lines.linewidth": 2,
})

def salvar(fig, nome):
    fig.tight_layout()
    fig.savefig(f"{PASTA}/{nome}", dpi=150)
    plt.close(fig)
    print(f"  gráfico salvo: {PASTA}/{nome}")

# ==========================================
# 2. MONTAGEM DO DATASET
# ==========================================
def marcar_eventos(df, sufixo=""):
    """
    Flag de contexto (Etapa 3 do artigo): 1 quando a passagem do ônibus pelo trecho
    coincide no tempo com um alagamento do CGE localizado a até RAIO_EVENTO_M do
    traçado, dentro dos limites do trecho.
    """
    eventos = pd.read_sql(
        "SELECT el.linha, el.direction_id, el.s_evento, el.dist_tracado_m, e.inicio, e.fim "
        f"FROM eventos_linha{sufixo} el JOIN eventos_cge{sufixo} e USING (evento_id)",
        engine,
    )
    eventos = eventos[eventos["dist_tracado_m"] <= RAIO_EVENTO_M]
    df["incidente_flag"] = 0
    for _, ev in eventos.iterrows():
        afetado = (
            (df["linha"] == ev["linha"]) & (df["direction_id"] == ev["direction_id"])
            & (df["s_inicio"] - RAIO_EVENTO_M <= ev["s_evento"]) & (ev["s_evento"] <= df["s_fim"] + RAIO_EVENTO_M)
            & (df["t_inicio"] <= ev["fim"]) & (df["t_fim"] >= ev["inicio"])
        )
        df.loc[afetado, "incidente_flag"] = 1
    return df

def carregar(sufixo=""):
    """sufixo='_completo' usa as tabelas com as duas coletas (setembro + novembro)."""
    df = pd.read_sql(f"SELECT * FROM tempos_trecho{sufixo}", engine)
    clima = pd.read_sql(f"SELECT * FROM clima_horario{sufixo}", engine).sort_values("data_hora")
    # Janela por tempo (não por linhas), para não somar horas de coletas diferentes
    clima["chuva_3h_mm"] = clima.rolling("3h", on="data_hora")["chuva_mm"].sum()

    df["hora_cheia"] = df["t_inicio"].dt.floor("h")
    df = df.merge(clima.rename(columns={"data_hora": "hora_cheia"}), on="hora_cheia", how="left")

    # Chuva da região mais próxima de cada trecho (planilha clima_sp, ver importar_clima_regional.py)
    regiao = pd.read_sql(f"SELECT linha, direction_id, trecho, regiao FROM trecho_regiao{sufixo}", engine)
    clima_regional = pd.read_sql(f"SELECT * FROM clima_regional{sufixo}", engine)
    df = df.merge(regiao, on=CHAVE_TRECHO, how="left").merge(clima_regional, on=["regiao", "hora_cheia"], how="left")
    df = marcar_eventos(df, sufixo)

    hora = df["t_inicio"].dt.hour + df["t_inicio"].dt.minute / 60
    df["hora"] = df["t_inicio"].dt.hour
    df["hora_sin"] = np.sin(2 * np.pi * hora / 24)
    df["hora_cos"] = np.cos(2 * np.pi * hora / 24)
    df["dia"] = df["t_inicio"].dt.normalize()

    # Ônibus precedente: último veículo que TERMINOU o mesmo trecho antes deste começar
    df = df.sort_values("t_inicio")
    anteriores = (df[CHAVE_TRECHO + ["t_fim", "tempo_percurso_s"]]
                  .rename(columns={"t_fim": "t_fim_anterior", "tempo_percurso_s": "tempo_onibus_anterior_s"})
                  .sort_values("t_fim_anterior"))
    df = pd.merge_asof(df, anteriores, left_on="t_inicio", right_on="t_fim_anterior", by=CHAVE_TRECHO,
                       allow_exact_matches=False, tolerance=pd.Timedelta(minutes=JANELA_ANTERIOR_MIN))
    df["min_desde_anterior"] = (df["t_inicio"] - df["t_fim_anterior"]).dt.total_seconds() / 60
    return df.reset_index(drop=True)

def adicionar_historico(treino, alvo):
    """Mediana do tempo de percurso por trecho e hora, calculada só com dados de treino."""
    por_hora = treino.groupby(CHAVE_TRECHO + ["hora"])["tempo_percurso_s"].median().rename("hist_hora")
    por_trecho = treino.groupby(CHAVE_TRECHO)["tempo_percurso_s"].median().rename("hist_trecho")
    alvo = alvo.drop(columns=["hist_hora", "hist_trecho"], errors="ignore")
    alvo = alvo.join(por_hora, on=CHAVE_TRECHO + ["hora"]).join(por_trecho, on=CHAVE_TRECHO)
    alvo["tempo_historico_s"] = alvo["hist_hora"].fillna(alvo["hist_trecho"])

    # Sem ônibus anterior na última hora: usa a mediana histórica
    alvo["tempo_onibus_anterior_s"] = alvo["tempo_onibus_anterior_s"].fillna(alvo["tempo_historico_s"])
    alvo["min_desde_anterior"] = alvo["min_desde_anterior"].fillna(JANELA_ANTERIOR_MIN)
    return alvo.dropna(subset=["tempo_historico_s"])

def knn(k, pesos):
    # n_jobs=-1: busca dos vizinhos em todos os núcleos (não muda o resultado, só o tempo)
    return make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=k, weights=pesos, n_jobs=-1))

# Mesma interface de modelo_random_forest.py e modelo_rna.py (usada por base_completa.py e modelos.py)
GRADE = list(ParameterGrid({"k": VALORES_K, "pesos": ["uniform", "distance"]}))

def criar_modelo(parametros):
    return knn(parametros["k"], parametros["pesos"])

def metricas(y, p):
    return {
        "MAE (s)": mean_absolute_error(y, p),
        "RMSE (s)": np.sqrt(mean_squared_error(y, p)),
        "MAPE (%)": np.mean(np.abs(y - p) / y) * 100,
        "R²": r2_score(y, p),
    }

def intervalo_knn(modelo, treino_y, X, nivel=0.95):
    """
    Modelagem de incerteza: os k vizinhos mais próximos formam uma distribuição
    empírica do tempo de percurso; os percentis 2,5% e 97,5% dão o intervalo de 95%.
    """
    escalado = modelo[:-1].transform(X)
    _, idx = modelo[-1].kneighbors(escalado)
    vizinhos = treino_y.values[idx]
    alfa = (1 - nivel) / 2
    return np.quantile(vizinhos, alfa, axis=1), np.quantile(vizinhos, 1 - alfa, axis=1)

# ==========================================
# 3. ESCOLHA DO k (validação cruzada por dia)
# ==========================================
def validar_k(treino, features):
    """Cada dia de treino vira validação uma vez (evita vazamento entre viagens do mesmo dia)."""
    linhas = []
    for dia in sorted(treino["dia"].unique()):
        fold_treino = treino[treino["dia"] != dia]
        fold_val = treino[treino["dia"] == dia]
        if len(fold_val) < 1000:
            continue
        fold_treino = adicionar_historico(fold_treino, fold_treino)
        fold_val = adicionar_historico(fold_treino, fold_val)
        for pesos in ["uniform", "distance"]:
            for k in VALORES_K:
                modelo = knn(k, pesos).fit(fold_treino[features], fold_treino["tempo_percurso_s"])
                mae = mean_absolute_error(fold_val["tempo_percurso_s"], modelo.predict(fold_val[features]))
                linhas.append({"dia": dia, "pesos": pesos, "k": k, "mae": mae})
    cv = pd.DataFrame(linhas).groupby(["pesos", "k"])["mae"].mean().reset_index()
    melhor = cv.loc[cv["mae"].idxmin()]
    return cv, int(melhor["k"]), melhor["pesos"]

# ==========================================
# 4. GRÁFICOS
# ==========================================
def grafico_chuva_velocidade(df):
    por_hora = df.groupby("hora_cheia").agg(vel=("velocidade_kmh", "mean"), chuva=("chuva_mm", "first"),
                                            n=("velocidade_kmh", "size"))
    por_hora = por_hora[por_hora["n"] >= 20]
    # Horas sem coleta ficam vazias, para a linha não ligar dias diferentes
    por_hora = por_hora.reindex(pd.date_range(por_hora.index.min(), por_hora.index.max(), freq="h"))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True, gridspec_kw={"height_ratios": [1, 2]})
    ax1.bar(por_hora.index, por_hora["chuva"], width=0.035, color="#2a78d6")
    ax1.set_ylabel("Chuva (mm/h)")
    ax1.set_title("Precipitação e velocidade média da frota na semana da coleta")
    ax2.plot(por_hora.index, por_hora["vel"], marker="o", markersize=3, color=COR_TEXTO_2)
    ax2.set_ylabel("Velocidade média (km/h)")
    ax2.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d/%m\n%Hh"))
    salvar(fig, "01_chuva_velocidade.png")

def grafico_velocidade_por_linha(df):
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for linha, cor in CORES_LINHA.items():
        v = df[df["linha"] == linha].groupby("hora")["velocidade_kmh"].mean()
        v = v[v.index >= 4]
        ax.plot(v.index, v.values, color=cor, marker="o", markersize=4, label=linha)
    ax.set_title("Velocidade média por hora do dia (dias úteis)")
    ax.set_xlabel("Hora do dia")
    ax.set_ylabel("Velocidade média (km/h)")
    ax.set_xticks(range(4, 24, 2))
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    salvar(fig, "02_velocidade_por_linha.png")

def grafico_curva_k(cv, k, pesos):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for p, cor, nome in [("uniform", "#eb6834", "Pesos uniformes"), ("distance", "#2a78d6", "Pesos pela distância")]:
        c = cv[cv["pesos"] == p]
        ax.plot(c["k"], c["mae"], color=cor, marker="o", markersize=6, label=nome)
    melhor = cv[(cv["k"] == k) & (cv["pesos"] == pesos)]["mae"].iloc[0]
    ax.scatter([k], [melhor], s=160, facecolors="none", edgecolors=COR_TEXTO, linewidths=1.5, zorder=5)
    ax.annotate(f"melhor: k = {k}\nMAE = {melhor:.0f} s", (k, melhor), xytext=(12, 18),
                textcoords="offset points", color=COR_TEXTO)
    ax.set_xscale("log")
    ax.set_xticks(VALORES_K)
    ax.set_xticklabels(VALORES_K)
    ax.set_title("Escolha do número de vizinhos (validação cruzada por dia)")
    ax.set_xlabel("k (número de vizinhos)")
    ax.set_ylabel("Erro absoluto médio (s)")
    ax.legend()
    salvar(fig, "03_curva_k.png")

def grafico_comparacao(tabela):
    fig, ax = plt.subplots(figsize=(10, 5.2))
    nomes = tabela.index[::-1]
    valores = tabela["MAE (s)"][::-1]
    ax.barh(nomes, valores, color=[CORES_MODELO[n] for n in nomes], height=0.6)
    for i, v in enumerate(valores):
        ax.text(v + 1.5, i, f"{v:.0f} s", va="center", color=COR_TEXTO)
    ax.set_title("Erro absoluto médio no dia de teste (23/09)")
    ax.set_xlabel("MAE (segundos por trecho de ~2 km)")
    ax.grid(axis="y", visible=False)
    salvar(fig, "04_comparacao_modelos.png")

def grafico_previsto_real(teste):
    fig, ax = plt.subplots(figsize=(7.5, 7))
    real, prev = teste["tempo_percurso_s"] / 60, teste["prev_KNN com contexto"] / 60
    hb = ax.hexbin(real, prev, gridsize=60, cmap="Blues", mincnt=1, bins="log", extent=(0, 25, 0, 25))
    ax.plot([0, 25], [0, 25], color=COR_TEXTO_2, linestyle="--", linewidth=1.2)
    ax.text(20, 21.5, "previsão perfeita", color=COR_TEXTO_2, rotation=45, ha="center")
    fig.colorbar(hb, ax=ax, label="Nº de passagens (escala log)")
    ax.set_xlim(0, 25)
    ax.set_ylim(0, 25)
    ax.set_title("KNN: tempo previsto × real (23/09)")
    ax.set_xlabel("Tempo real no trecho (min)")
    ax.set_ylabel("Tempo previsto (min)")
    salvar(fig, "05_previsto_vs_real.png")

def grafico_erro_por_hora(teste):
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for nome in PRINCIPAIS:
        erro = (teste["prev_" + nome] - teste["tempo_percurso_s"]).abs().groupby(teste["hora"]).mean()
        erro = erro[erro.index >= 4]
        ax.plot(erro.index, erro.values, color=CORES_MODELO[nome], marker="o", markersize=4, label=nome)
    ax.set_title("Erro absoluto médio por hora do dia (23/09)")
    ax.set_xlabel("Hora do dia")
    ax.set_ylabel("MAE (s)")
    ax.set_xticks(range(4, 24, 2))
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    salvar(fig, "06_erro_por_hora.png")

def grafico_serie_trecho(teste, cobertura):
    chave = teste.groupby(CHAVE_TRECHO + ["trecho_nome", "sentido"]).size().idxmax()
    t = teste.set_index(CHAVE_TRECHO + ["trecho_nome", "sentido"]).sort_index().loc[chave].sort_values("t_inicio")
    fig, ax = plt.subplots(figsize=(12, 5.8))
    ax.fill_between(t["t_inicio"], t["ic_inf"] / 60, t["ic_sup"] / 60, color=CORES_MODELO["KNN com contexto"],
                    alpha=0.15, linewidth=0, label=f"Intervalo de 95% (cobertura real: {cobertura:.0f}%)")
    ax.scatter(t["t_inicio"], t["tempo_percurso_s"] / 60, s=22, color=COR_TEXTO_2, label="Real", zorder=3)
    ax.plot(t["t_inicio"], t["prev_KNN com contexto"] / 60, color=CORES_MODELO["KNN com contexto"],
            label="KNN com contexto")
    ax.plot(t["t_inicio"], t["prev_Média histórica"] / 60, color=CORES_MODELO["Média histórica"],
            linestyle="--", label="Média histórica")
    ax.set_title(f"{chave[-1]} — {chave[-2]} (23/09)")
    ax.set_ylabel("Tempo no trecho (min)")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Hh"))
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    salvar(fig, "07_serie_trecho.png")

def grafico_erro_chuva(teste):
    com_chuva = teste["chuva_mm"] >= 0.5
    grupos = {"Sem chuva (< 0,5 mm/h)": ~com_chuva, "Com chuva (≥ 0,5 mm/h)": com_chuva}
    largura = 0.2
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for i, nome in enumerate(PRINCIPAIS):
        valores = [(teste.loc[m, "prev_" + nome] - teste.loc[m, "tempo_percurso_s"]).abs().mean() for m in grupos.values()]
        pos = np.arange(len(grupos)) + (i - 1.5) * largura
        ax.bar(pos, valores, width=largura - 0.02, color=CORES_MODELO[nome], label=nome)
        for x, v in zip(pos, valores):
            ax.text(x, v + 2, f"{v:.0f}", ha="center", color=COR_TEXTO, fontsize=10)
    rotulos = [f"{g}\n{m.sum()} passagens" for g, m in grupos.items()]
    ax.set_xticks(range(len(grupos)))
    ax.set_xticklabels(rotulos)
    ax.set_title("Erro dos modelos com e sem chuva (23/09)")
    ax.set_ylabel("MAE (s)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    salvar(fig, "08_erro_com_sem_chuva.png")

# ==========================================
# 5. EXECUÇÃO
# ==========================================
if __name__ == "__main__":
    # Padrão: base com setembro + novembro. --so-setembro reproduz o relatório parcial (teste em 23/09).
    if "--so-setembro" not in sys.argv:
        from base_completa import executar  # import aqui: base_completa importa este arquivo
        executar("KNN", criar_modelo, GRADE)
        sys.exit()

    df = carregar()
    treino_bruto = df[df["dia"] < DIA_TESTE]
    teste_bruto = df[df["dia"] == DIA_TESTE]
    print(f"Treino: {len(treino_bruto)} passagens ({treino_bruto['dia'].nunique()} dias) | "
          f"Teste: {len(teste_bruto)} passagens (23/09)")
    print(f"Passagens afetadas por alagamento (flag = 1): {int(df['incidente_flag'].sum())}")

    print("\nAnálise exploratória...")
    grafico_chuva_velocidade(df)
    grafico_velocidade_por_linha(df)

    treino = adicionar_historico(treino_bruto, treino_bruto)
    teste = adicionar_historico(treino_bruto, teste_bruto)
    y = teste["tempo_percurso_s"]

    configs = {}
    teste["prev_Média histórica"] = teste["tempo_historico_s"]
    teste["prev_Ônibus anterior"] = teste["tempo_onibus_anterior_s"]

    for nome, features in [("KNN sem contexto", FEATURES_BASE), ("KNN com contexto", FEATURES_CONTEXTO)]:
        print(f"\nValidando k para '{nome}'...")
        cv, k, pesos = validar_k(treino_bruto, features)
        configs[nome] = (k, pesos)
        print(f"  melhor k = {k}, pesos = {pesos}")
        modelo = knn(k, pesos).fit(treino[features], treino["tempo_percurso_s"])
        teste["prev_" + nome] = modelo.predict(teste[features])
        if nome == "KNN com contexto":
            grafico_curva_k(cv, k, pesos)
            teste["ic_inf"], teste["ic_sup"] = intervalo_knn(modelo, treino["tempo_percurso_s"], teste[features])

    tabela = pd.DataFrame({n: metricas(y, teste["prev_" + n]) for n in CORES_MODELO}).T.round(2)
    print("\nResultados no dia de teste (23/09):")
    print(tabela.to_string())
    tabela.to_csv(f"{PASTA}/metricas.csv")

    dentro = (y >= teste["ic_inf"]) & (y <= teste["ic_sup"])
    cobertura = dentro.mean() * 100
    largura = (teste["ic_sup"] - teste["ic_inf"]).median()
    print(f"\nIntervalo de 95% do KNN: cobertura real {cobertura:.1f}%, largura mediana {largura / 60:.1f} min")

    print("\nGerando gráficos dos resultados...")
    grafico_comparacao(tabela)
    grafico_previsto_real(teste)
    grafico_erro_por_hora(teste)
    grafico_serie_trecho(teste, cobertura)
    grafico_erro_chuva(teste)

    teste.to_csv(f"{PASTA}/previsoes_teste.csv", index=False)
    print(f"\nConfigurações escolhidas: {configs}")
