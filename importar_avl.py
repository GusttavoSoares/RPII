import os
import re
import sys
import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv

load_dotenv()

# ==========================================
# 1. CONFIGURAÇÕES
# ==========================================
# Uso: python importar_avl.py data/posicoes.csv [--dry-run]
ARQUIVO = sys.argv[1] if len(sys.argv) > 1 else "data/posicoes.csv"
DRY_RUN = "--dry-run" in sys.argv
TABELA = "posicao_veiculos"

# Limites aproximados da cidade de São Paulo, para validar as coordenadas
LAT_MIN, LAT_MAX = -24.1, -23.3
LON_MIN, LON_MAX = -47.0, -46.3

# ==========================================
# 2. FUNÇÕES DE LIMPEZA
# ==========================================
def corrigir_coordenada(valor):
    """
    A planilha em pt-BR transformou o '.' decimal em separador de milhar
    (ex.: '-2.356.755.125' em vez de -23.56755125). Como toda coordenada de SP
    tem 2 dígitos inteiros (-23/-24 de latitude, -46/-47 de longitude),
    basta remover a pontuação e recolocar a vírgula após os 2 primeiros dígitos.
    """
    if pd.isna(valor):
        return None
    digitos = re.sub(r"\D", "", str(valor))
    if len(digitos) < 3:
        return None
    return -float(f"{digitos[:2]}.{digitos[2:]}")

def padronizar_colunas(df):
    # Normaliza nomes (ex.: 'data_hora_rxtração' -> 'data_hora_extracao')
    renomear = {}
    for col in df.columns:
        nome = col.strip().lower()
        if nome.startswith("data_hora"):
            nome = "data_hora_extracao"
        renomear[col] = nome
    return df.rename(columns=renomear)

def limpar(df):
    df = padronizar_colunas(df)

    df["latitude"] = df["latitude"].map(corrigir_coordenada)
    df["longitude"] = df["longitude"].map(corrigir_coordenada)

    # GPS vem em UTC ('Z'); convertemos para o horário local de SP sem fuso
    df["horario_captura_gps"] = (
        pd.to_datetime(df["horario_captura_gps"], utc=True, errors="coerce")
        .dt.tz_convert("America/Sao_Paulo")
        .dt.tz_localize(None)
    )
    df["data_hora_extracao"] = pd.to_datetime(df["data_hora_extracao"], errors="coerce")

    df["acessivel"] = df["acessivel"].astype(str).str.strip().str.upper().map({"TRUE": True, "FALSE": False})
    df["codigo_linha"] = pd.to_numeric(df["codigo_linha"], errors="coerce").astype("Int64")
    df["prefixo_veiculo"] = pd.to_numeric(df["prefixo_veiculo"], errors="coerce").astype("Int64")
    df["letreiro_linha"] = df["letreiro_linha"].astype(str).str.strip()

    total = len(df)
    dentro_sp = df["latitude"].between(LAT_MIN, LAT_MAX) & df["longitude"].between(LON_MIN, LON_MAX)
    df = df[dentro_sp & df["horario_captura_gps"].notna()]

    # Mesma leitura de GPS repetida em extrações consecutivas
    df = df.drop_duplicates(subset=["prefixo_veiculo", "horario_captura_gps"])

    print(f"Registros lidos: {total} | válidos e únicos: {len(df)} | descartados: {total - len(df)}")
    return df

# ==========================================
# 3. EXECUÇÃO
# ==========================================
if __name__ == "__main__":
    if ARQUIVO.endswith(".xlsx"):
        bruto = pd.read_excel(ARQUIVO, dtype=str)
    else:
        bruto = pd.read_csv(ARQUIVO, dtype=str, sep=None, engine="python")

    df = limpar(bruto)
    print(df.head())
    print(df.groupby("letreiro_linha").size().rename("registros"))

    if DRY_RUN:
        print("\n--dry-run: nada foi gravado no banco.")
    else:
        engine = create_engine(os.getenv("DATABASE_URL"))
        df.to_sql(TABELA, engine, if_exists="replace", index=False, chunksize=50000)
        print(f"\nTabela '{TABELA}' gravada com {len(df)} registros.")
