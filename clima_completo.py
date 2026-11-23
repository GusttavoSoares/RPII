import os
import requests
import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv

from importar_clima_regional import regiao_dos_trechos

load_dotenv()

# ==========================================
# 1. CONFIGURAÇÕES
# ==========================================
# Uso: python clima_completo.py   (depois de python preparar_dados.py --completo)
#
# Chuva, vento e temperatura por hora do Open-Meteo para as duas coletas,
# no centro de SP (clima_horario_completo) e em 5 regiões da cidade
# (clima_regional_completo). Substitui a planilha clima_sp, que só cobre setembro.
engine = create_engine(os.getenv("DATABASE_URL").strip())

URL = "https://archive-api.open-meteo.com/v1/archive"
PERIODOS = [("2026-09-16", "2026-09-23"), ("2026-11-06", "2026-11-19")]
VARIAVEIS = {"precipitation": "chuva_mm", "wind_speed_10m": "vento_kmh", "temperature_2m": "temperatura_c"}

# Mesmos pontos da planilha clima_sp; o centro também é o ponto do clima geral
REGIOES = pd.DataFrame({
    "regiao": ["Centro", "Leste", "Norte", "Oeste", "Sul"],
    "latitude": [-23.5489, -23.5350, -23.5015, -23.5650, -23.6550],
    "longitude": [-46.6388, -46.4600, -46.6251, -46.7020, -46.7088],
}).set_index("regiao")

# ==========================================
# 2. DOWNLOAD
# ==========================================
def baixar(inicio, fim):
    """Uma requisição com as 5 regiões; o Open-Meteo devolve uma resposta por coordenada."""
    resposta = requests.get(URL, timeout=60, params={
        "latitude": ",".join(map(str, REGIOES["latitude"])),
        "longitude": ",".join(map(str, REGIOES["longitude"])),
        "start_date": inicio, "end_date": fim,
        "hourly": ",".join(VARIAVEIS),
        "timezone": "America/Sao_Paulo",
    })
    resposta.raise_for_status()
    tabelas = []
    for regiao, dados in zip(REGIOES.index, resposta.json()):
        h = pd.DataFrame(dados["hourly"]).rename(columns={"time": "hora_cheia", **VARIAVEIS})
        h["hora_cheia"] = pd.to_datetime(h["hora_cheia"])
        h.insert(0, "regiao", regiao)
        tabelas.append(h)
    return pd.concat(tabelas)

# ==========================================
# 3. EXECUÇÃO
# ==========================================
if __name__ == "__main__":
    clima = pd.concat([baixar(i, f) for i, f in PERIODOS], ignore_index=True)
    clima = clima.sort_values(["regiao", "hora_cheia"])
    print(f"{len(clima)} horas x região baixadas; horas sem dado: {clima['chuva_mm'].isna().sum()}")

    # Clima geral (centro), no mesmo formato de clima_horario
    geral = (clima[clima["regiao"] == "Centro"]
             .rename(columns={"hora_cheia": "data_hora"})[["data_hora", "chuva_mm", "vento_kmh", "temperatura_c"]])

    # Clima por região, no mesmo formato de clima_regional
    regional = clima.rename(columns={"chuva_mm": "chuva_regiao_mm", "vento_kmh": "vento_regiao_kmh"})
    # Soma móvel de 3 h dentro de cada região (o rolling não atravessa o intervalo entre coletas
    # porque a primeira hora de cada coleta é 00h, com o dia anterior fora do download)
    regional["chuva_regiao_3h_mm"] = (regional.groupby("regiao")["chuva_regiao_mm"]
                                      .transform(lambda s: s.rolling(3, min_periods=1).sum()))
    regional = regional[["regiao", "hora_cheia", "chuva_regiao_mm", "vento_regiao_kmh", "chuva_regiao_3h_mm"]]

    mapa = regiao_dos_trechos(REGIOES, tabela="tempos_trecho_completo")

    geral.to_sql("clima_horario_completo", engine, if_exists="replace", index=False)
    regional.to_sql("clima_regional_completo", engine, if_exists="replace", index=False)
    mapa.to_sql("trecho_regiao_completo", engine, if_exists="replace", index=False)

    print(f"{len(geral)} horas salvas em 'clima_horario_completo', {len(regional)} em 'clima_regional_completo'.")
    print("\nChuva total por região e coleta (mm):")
    regional["coleta"] = regional["hora_cheia"].dt.month.map({9: "setembro", 11: "novembro"})
    print(regional.pivot_table(index="regiao", columns="coleta", values="chuva_regiao_mm", aggfunc="sum").round(1))
    print("\nTrechos por região (linha x região):")
    print(pd.crosstab(mapa["linha"], mapa["regiao"]))
