import os
import zipfile
import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv

load_dotenv()

# Pega o caminho da pasta onde o script atual está localizado
pasta_atual = os.path.dirname(os.path.abspath(__file__))
zip_path = os.path.join(pasta_atual, "data/herebr_gtfs.zip")

engine = create_engine(os.getenv("DATABASE_URL"))

print("Iniciando a migração do GTFS para o PostgreSQL...")

try:
    with zipfile.ZipFile(zip_path, 'r') as z:
        for file_name in z.namelist():
            if file_name.endswith('.txt'):
                table_name = file_name.replace('.txt', '')
                print(f"Carregando a tabela: {table_name}...")
                
                # Lendo em blocos de 100.000 linhas
                chunk_iterator = pd.read_csv(
                    z.open(file_name), 
                    chunksize=100000, 
                    low_memory=False, 
                    dtype=str
                )
                
                first_chunk = True
                for chunk in chunk_iterator:
                    if first_chunk:
                        # No primeiro bloco, substitui a tabela (cria do zero)
                        chunk.to_sql(table_name, engine, if_exists='replace', index=False)
                        first_chunk = False
                    else:
                        # Nos blocos seguintes, apenas adiciona os dados
                        chunk.to_sql(table_name, engine, if_exists='append', index=False)

    print("\nTodos os dados do GTFS foram importados com sucesso para o banco 'mobilidade_sp'!")

except Exception as e:
    print(f"Ocorreu um erro: {e}")