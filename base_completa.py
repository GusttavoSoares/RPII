"""
Base com as duas coletas (setembro + novembro) e o protocolo de treino/teste
comum a modelo_knn.py, modelo_random_forest.py, modelo_rna.py e modelos.py.

Pré-requisitos (tabelas _completo): preparar_dados.py --completo,
clima_completo.py e eventos_cge.py --completo.
"""
import os
import time
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold

from modelo_knn import carregar, metricas, CHAVE_TRECHO, JANELA_ANTERIOR_MIN

# ==========================================
# 1. CONFIGURAÇÕES
# ==========================================
SUFIXO = "_completo"
PASTA = "resultados/modelos"
ALVO = "tempo_percurso_s"
# Teste: último dia da coleta 1 e últimos 3 dias úteis da coleta 2. O resto é treino.
DIAS_TESTE = pd.to_datetime(["2026-09-23", "2026-11-17", "2026-11-18", "2026-11-19"])
N_FOLDS = 3          # validação cruzada agrupada por dia (dias inteiros ficam juntos)
SEMENTE = 42
LIMIAR_CHUVA_MM = 0.5

FEATURES_BASE = [
    "hora_sin", "hora_cos",          # horário do dia (cíclico)
    "fim_de_semana",                 # a coleta 2 inclui sábados e domingos
    "tempo_historico_s",             # mediana histórica do trecho (tipo de dia x hora)
    "comprimento_m",
    "tempo_onibus_anterior_s",       # ônibus precedente no mesmo trecho
    "min_desde_anterior",
]
FEATURES_CLIMA = [
    "chuva_mm", "chuva_3h_mm", "temperatura_c", "vento_kmh",   # Open-Meteo, centro de SP
    "chuva_regiao_mm", "chuva_regiao_3h_mm",                   # Open-Meteo, região do trecho
]
FEATURES_EVENTOS = ["incidente_flag"]                          # alagamento do CGE no trecho
# Contexto enxuto: só a chuva acumulada na região do trecho e o alagamento. Com as 7 variáveis
# de clima, o KNN e a RNA pioraram (o clima "dilui" a distância do KNN e vira quase um
# identificador do dia para a RNA, com só 16 dias de treino).
FEATURES_CONTEXTO_ENXUTO = ["chuva_regiao_3h_mm"] + FEATURES_EVENTOS
CONJUNTOS = {
    "sem contexto": FEATURES_BASE,
    "contexto enxuto": FEATURES_BASE + FEATURES_CONTEXTO_ENXUTO,
    "com contexto": FEATURES_BASE + FEATURES_CLIMA + FEATURES_EVENTOS,
}
BASELINES = ["Média histórica", "Ônibus anterior"]

# Previsão antecipada (ex.: 30–60 min antes da viagem): o tempo do ônibus anterior ainda
# não existe. Mesmos conjuntos, sem as variáveis de tempo real.
TEMPO_REAL = ["tempo_onibus_anterior_s", "min_desde_anterior"]
CONJUNTOS_ANTECIPADA = {nome: [f for f in feats if f not in TEMPO_REAL] for nome, feats in CONJUNTOS.items()}

# ==========================================
# 2. DATASET
# ==========================================
def adicionar_historico(treino, alvo):
    """
    Mediana do tempo no trecho calculada só com o treino. Tenta a chave mais
    específica (trecho x tipo de dia x hora) e cai para as mais gerais se faltar.
    """
    alvo = alvo.copy()
    hist = pd.Series(np.nan, index=alvo.index)
    for chave in [CHAVE_TRECHO + ["fim_de_semana", "hora"], CHAVE_TRECHO + ["hora"], CHAVE_TRECHO]:
        mediana = treino.groupby(chave)[ALVO].median().rename("mediana")
        hist = hist.fillna(alvo[chave].join(mediana, on=chave)["mediana"])
    alvo["tempo_historico_s"] = hist
    # Sem ônibus anterior na última hora: usa a mediana histórica
    alvo["tempo_onibus_anterior_s"] = alvo["tempo_onibus_anterior_s"].fillna(hist)
    alvo["min_desde_anterior"] = alvo["min_desde_anterior"].fillna(JANELA_ANTERIOR_MIN)
    return alvo.dropna(subset=["tempo_historico_s"])

def montar():
    """Passagens por trecho das duas coletas, com clima e alagamentos."""
    df = carregar(SUFIXO)
    df["fim_de_semana"] = (df["t_inicio"].dt.dayofweek >= 5).astype(int)
    df["coleta"] = np.where(df["t_inicio"].dt.month == 9, "Coleta 1 (set)", "Coleta 2 (nov)")
    contexto = FEATURES_CLIMA + FEATURES_EVENTOS
    faltando = df[contexto].isna().any(axis=1)
    if faltando.any():
        print(f"Passagens sem clima/região descartadas: {faltando.sum()}")
    return df[~faltando].reset_index(drop=True)

def dividir(df):
    teste = df[df["dia"].isin(DIAS_TESTE)]
    treino = df[~df["dia"].isin(DIAS_TESTE)]
    print(f"Base set + nov | treino: {len(treino)} passagens ({treino['dia'].nunique()} dias) | "
          f"teste: {len(teste)} passagens ({', '.join(DIAS_TESTE.strftime('%d/%m'))})")
    print(f"Passagens com alagamento do CGE no trecho: {int(df['incidente_flag'].sum())} "
          f"(teste: {int(teste['incidente_flag'].sum())})")
    return treino, teste

# ==========================================
# 3. VALIDAÇÃO CRUZADA POR DIA E AVALIAÇÃO
# ==========================================
def preparar_folds(treino):
    folds = []
    for i_tr, i_val in GroupKFold(n_splits=N_FOLDS).split(treino, groups=treino["dia"]):
        f_tr, f_val = treino.iloc[i_tr], treino.iloc[i_val]
        folds.append((adicionar_historico(f_tr, f_tr), adicionar_historico(f_tr, f_val)))
    return folds

def validar(construir, grade, folds, features):
    """construir(hiperparametros) -> modelo; devolve a tabela da validação e a melhor configuração."""
    linhas = []
    for i, hp in enumerate(grade):
        maes = [mean_absolute_error(f_val[ALVO], construir(hp).fit(f_tr[features], f_tr[ALVO])
                                    .predict(f_val[features]))
                for f_tr, f_val in folds]
        linhas.append({**{k: str(v) for k, v in hp.items()}, "config": i, "mae_cv": np.mean(maes)})
    cv = pd.DataFrame(linhas)
    return cv, grade[int(cv.loc[cv["mae_cv"].idxmin(), "config"])]

def avaliar_familia(familia, construir, grade, treino_bruto, teste_bruto, conjuntos=None):
    """
    Treina a família sem e com contexto. Devolve o teste com as colunas prev_<modelo>
    (inclusive os dois baselines), as configurações escolhidas e os modelos ajustados.
    """
    treino = adicionar_historico(treino_bruto, treino_bruto)
    teste = adicionar_historico(treino_bruto, teste_bruto)
    folds = preparar_folds(treino_bruto)
    teste["prev_Média histórica"] = teste["tempo_historico_s"]
    teste["prev_Ônibus anterior"] = teste["tempo_onibus_anterior_s"]

    configs, modelos = [], {}
    for conjunto, features in (conjuntos or CONJUNTOS).items():
        nome = f"{familia} ({conjunto})"
        t0 = time.time()
        cv, melhor = validar(construir, grade, folds, features)
        modelo = construir(melhor).fit(treino[features], treino[ALVO])
        teste["prev_" + nome] = modelo.predict(teste[features])
        modelos[nome] = modelo
        mae = mean_absolute_error(teste[ALVO], teste["prev_" + nome])
        configs.append({"modelo": nome, **{k: str(v) for k, v in melhor.items()},
                        "mae_cv": cv["mae_cv"].min(), "mae_teste": mae})
        print(f"{nome:32s} melhor {melhor} | MAE val. {cv['mae_cv'].min():.1f} s | "
              f"MAE teste {mae:.1f} s ({time.time() - t0:.0f} s)")
    return teste, pd.DataFrame(configs), modelos

def tabela_metricas(teste, nomes):
    return pd.DataFrame({n: metricas(teste[ALVO], teste["prev_" + n]) for n in nomes}).T.round(2)

def mae_por_recorte(teste, nomes):
    """MAE (s) por coleta, chuva e alagamento."""
    recortes = {
        **{c: teste["coleta"] == c for c in sorted(teste["coleta"].unique())},
        "Sem chuva": teste["chuva_regiao_mm"] < LIMIAR_CHUVA_MM,
        "Com chuva": teste["chuva_regiao_mm"] >= LIMIAR_CHUVA_MM,
        "Alagamento (CGE)": teste["incidente_flag"] == 1,
    }
    recortes = {r: m for r, m in recortes.items() if m.sum() > 0}
    tabela = pd.DataFrame({r: {n: (teste.loc[m, "prev_" + n] - teste.loc[m, ALVO]).abs().mean() for n in nomes}
                           for r, m in recortes.items()}).round(1)
    tabela.loc["passagens"] = [int(m.sum()) for m in recortes.values()]
    return tabela

def importancia(modelo, teste, features, amostra=10000):
    """Aumento do MAE (s) ao embaralhar cada variável, numa amostra do teste."""
    a = teste.sample(min(amostra, len(teste)), random_state=SEMENTE)
    perm = permutation_importance(modelo, a[features], a[ALVO], scoring="neg_mean_absolute_error",
                                  n_repeats=5, random_state=SEMENTE, n_jobs=-1)
    return pd.DataFrame({"importancia": perm.importances_mean, "desvio": perm.importances_std}, index=features)

# ==========================================
# 4. EXECUÇÃO DE UMA FAMÍLIA (usada pelos arquivos de cada modelo)
# ==========================================
def executar(familia, construir, grade):
    """Roda um modelo na base set + nov, imprime e salva as métricas em resultados/modelos/."""
    os.makedirs(PASTA, exist_ok=True)
    arquivo = familia.lower().replace(" ", "_")
    treino_bruto, teste_bruto = dividir(montar())
    teste, configs, modelos = avaliar_familia(familia, construir, grade, treino_bruto, teste_bruto)
    nomes = BASELINES + [f"{familia} ({c})" for c in CONJUNTOS]

    tabela = tabela_metricas(teste, nomes)
    print("\nMétricas no teste (23/09 e 17–19/11):")
    print(tabela.to_string())
    recortes = mae_por_recorte(teste, nomes)
    print("\nMAE (s) por recorte do teste:")
    print(recortes.to_string())

    nome = f"{familia} (com contexto)"
    imp = importancia(modelos[nome], teste, CONJUNTOS["com contexto"])
    print(f"\nAumento do MAE (s) ao embaralhar cada variável — {nome}:")
    print(imp["importancia"].sort_values(ascending=False).round(2).to_string())

    tabela.to_csv(f"{PASTA}/metricas_{arquivo}.csv")
    recortes.to_csv(f"{PASTA}/mae_por_recorte_{arquivo}.csv")
    configs.to_csv(f"{PASTA}/hiperparametros_{arquivo}.csv", index=False)
    imp.to_csv(f"{PASTA}/importancia_{arquivo}.csv")
    print(f"\nTabelas salvas em {PASTA}/ (sufixo _{arquivo}).")
    return teste, configs, modelos
