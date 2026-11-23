import os
import sys
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv

from importar_avl import corrigir_coordenada
from preparar_dados import Tracado, carregar_gtfs, haversine

load_dotenv()

# ==========================================
# 1. CONFIGURAÇÕES
# ==========================================
# Uso: python importar_clima_regional.py "data/clima_sp - Página1.csv"
ARQUIVO = sys.argv[1] if len(sys.argv) > 1 else "data/clima_sp - Página1.csv"
engine = create_engine(os.getenv("DATABASE_URL"))

# ==========================================
# 2. CLIMA POR REGIÃO, AGREGADO POR HORA
# ==========================================
def carregar_clima_regional():
    """
    A planilha tem leituras a cada 20 min, mas elas são interpoladas a partir dos
    dados horários do Open-Meteo; por isso agregamos de volta para a hora cheia.
    """
    df = pd.read_csv(ARQUIVO, dtype={"latitude": str, "longitude": str}, parse_dates=["data_hora"])
    df["latitude"] = df["latitude"].map(corrigir_coordenada)
    df["longitude"] = df["longitude"].map(corrigir_coordenada)
    df["hora_cheia"] = df["data_hora"].dt.floor("h")
    por_hora = df.groupby(["regiao", "hora_cheia"]).agg(
        chuva_regiao_mm=("chuva_mm", "sum"), vento_regiao_kmh=("vento_kmh", "mean")).reset_index()
    por_hora["chuva_regiao_3h_mm"] = (por_hora.groupby("regiao")["chuva_regiao_mm"]
                                      .transform(lambda s: s.rolling(3, min_periods=1).sum()))
    regioes = df.groupby("regiao")[["latitude", "longitude"]].first()
    return por_hora, regioes

# ==========================================
# 3. REGIÃO MAIS PRÓXIMA DE CADA TRECHO
# ==========================================
def regiao_dos_trechos(regioes, tabela="tempos_trecho"):
    trechos = pd.read_sql(
        f"SELECT DISTINCT linha, direction_id, trecho, s_inicio, s_fim FROM {tabela}", engine)
    viagens, shapes, _ = carregar_gtfs()
    linhas = []
    for _, vg in viagens.iterrows():
        shp = shapes[shapes["shape_id"] == vg["shape_id"]]
        tracado = Tracado(shp["lat"].values, shp["lon"].values)
        lat, lon = shp["lat"].values, shp["lon"].values
        do_sentido = trechos[(trechos["linha"] == vg["linha"]) & (trechos["direction_id"] == vg["direction_id"])]
        for _, t in do_sentido.iterrows():
            # Ponto do traçado mais próximo do meio do trecho
            i = np.abs(tracado.dist_acum - (t["s_inicio"] + t["s_fim"]) / 2).argmin()
            dist = haversine(lat[i], lon[i], regioes["latitude"].values, regioes["longitude"].values)
            linhas.append({"linha": t["linha"], "direction_id": t["direction_id"], "trecho": t["trecho"],
                           "regiao": regioes.index[dist.argmin()], "dist_regiao_km": dist.min() / 1000})
    return pd.DataFrame(linhas)

# ==========================================
# 4. EXECUÇÃO
# ==========================================
if __name__ == "__main__":
    clima, regioes = carregar_clima_regional()
    print(regioes)
    mapa = regiao_dos_trechos(regioes)

    clima.to_sql("clima_regional", engine, if_exists="replace", index=False)
    mapa.to_sql("trecho_regiao", engine, if_exists="replace", index=False)
    print(f"\n{len(clima)} horas x região salvas em 'clima_regional'.")
    print("Trechos por região (linha x região):")
    print(pd.crosstab(mapa["linha"], mapa["regiao"]))
