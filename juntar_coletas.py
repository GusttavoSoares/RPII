import os
import sys
import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv

load_dotenv()

# ==========================================
# 1. CONFIGURAÇÕES
# ==========================================
# Uso: python juntar_coletas.py [planilha_coleta2.xlsx] [saida.xlsx]
#
# Junta as duas coletas em um único Excel com o esquema da tabela
# posicao_veiculos do PostgreSQL:
#   - Coleta 1 (16/09 a 23/09): tabela posicao_veiculos do banco
#   - Coleta 2 (06/11 a 19/11): planilha exportada do Google Sheets
PLANILHA = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/Downloads/planilha1.xlsx")
SAIDA = sys.argv[2] if len(sys.argv) > 2 else "data/posicao_veiculos_completo.xlsx"
TABELA = "posicao_veiculos"

COLUNAS = [
    "horario_referencia",
    "letreiro_linha",
    "codigo_linha",
    "prefixo_veiculo",
    "acessivel",
    "latitude",
    "longitude",
    "horario_captura_gps",
    "data_hora_extracao",
]

LIMITE_LINHAS_EXCEL = 1_048_575  # 1.048.576 menos o cabeçalho

# ==========================================
# 2. LEITURA
# ==========================================
def ler_banco():
    engine = create_engine(os.getenv("DATABASE_URL").strip())
    df = pd.read_sql(f"SELECT {', '.join(COLUNAS)} FROM {TABELA}", engine)
    print(f"Banco ({TABELA}): {len(df)} registros")
    return df

def ler_planilha(caminho):
    df = pd.read_excel(caminho, sheet_name="Posicoes")
    print(f"Planilha ({caminho}): {len(df)} registros")
    print(df["origem_horario_coleta"].value_counts().to_string())

    # A coleta 2 não gravou o horário do GPS; usamos o horário da coleta
    # (estimado ou do monitoramento, tratados igualmente) nessa coluna.
    # Arredondado para segundos, como no banco.
    df["horario_captura_gps"] = pd.to_datetime(df["horario_coleta"]).dt.floor("s")

    # Descarta as colunas auxiliares (horario_coleta, origem_horario_coleta,
    # horario_coleta_reconstruido, horario_coleta_reconstruido_corrigido)
    return df[COLUNAS]

# ==========================================
# 3. PADRONIZAÇÃO
# ==========================================
def padronizar(df):
    df["horario_referencia"] = df["horario_referencia"].astype(str).str.strip()
    df["letreiro_linha"] = df["letreiro_linha"].astype(str).str.strip()
    df["codigo_linha"] = pd.to_numeric(df["codigo_linha"]).astype("Int64")
    df["prefixo_veiculo"] = pd.to_numeric(df["prefixo_veiculo"]).astype("Int64")
    df["acessivel"] = df["acessivel"].astype("boolean")
    df["latitude"] = df["latitude"].astype(float)
    df["longitude"] = df["longitude"].astype(float)
    df["horario_captura_gps"] = pd.to_datetime(df["horario_captura_gps"])
    df["data_hora_extracao"] = pd.to_datetime(df["data_hora_extracao"])
    return df

# ==========================================
# 4. EXECUÇÃO
# ==========================================
if __name__ == "__main__":
    banco = padronizar(ler_banco())
    planilha = padronizar(ler_planilha(PLANILHA))

    df = pd.concat([banco, planilha], ignore_index=True)
    df = df.sort_values(["horario_captura_gps", "letreiro_linha", "prefixo_veiculo"], ignore_index=True)

    antes = len(df)
    df = df.drop_duplicates(subset=["prefixo_veiculo", "horario_captura_gps"])
    if antes != len(df):
        print(f"Duplicatas removidas: {antes - len(df)}")

    print(f"\nTotal: {len(df)} registros")
    print(df.groupby(df["horario_captura_gps"].dt.date).size().rename("registros_por_dia").to_string())

    if len(df) > LIMITE_LINHAS_EXCEL:
        raise SystemExit(f"{len(df)} linhas excedem o limite do Excel ({LIMITE_LINHAS_EXCEL}).")

    print(f"\nGravando {SAIDA} ...")
    with pd.ExcelWriter(SAIDA, engine="xlsxwriter", datetime_format="yyyy-mm-dd hh:mm:ss") as writer:
        df.to_excel(writer, sheet_name="posicao_veiculos", index=False)
        aba = writer.sheets["posicao_veiculos"]
        aba.freeze_panes(1, 0)
        aba.autofilter(0, 0, len(df), len(COLUNAS) - 1)
        aba.set_column(0, 6, 15)
        aba.set_column(7, 8, 21)
    print("Concluído.")
