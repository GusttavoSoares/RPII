import os
import requests
import pandas as pd
from sqlalchemy import create_engine
from urllib.parse import quote_plus
import time
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

# ==========================================
# 1. CONFIGURAÇÕES
# ==========================================
TOKEN = os.getenv("TOKEN")
URL_BASE = 'http://api.olhovivo.sptrans.com.br/v2.1'

# Configuração do PostgreSQL
engine = create_engine(os.getenv("DATABASE_URL"))

session = requests.Session()

# ==========================================
# 2. FUNÇÕES DA API
# ==========================================
def autenticar():
    url_login = f"{URL_BASE}/Login/Autenticar?token={TOKEN}"
    
    # Disfarce para o firewall da SPTrans achar que somos um navegador real
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
    }
    
    try:
        response = session.post(url_login, headers=headers)
        
        # A API deve retornar 'true'
        if response.text.strip().lower() == 'true':
            print("Autenticação realizada com sucesso!")
            return True
        else:
            # Se falhar, vamos ver exatamente o que a SPTrans respondeu
            print(f"Falha na autenticação. Código de Status HTTP: {response.status_code}")
            print(f"Resposta exata da API: '{response.text}'")
            return False
            
    except Exception as e:
        print(f"Erro de conexão na autenticação: {e}")
        return False

def buscar_posicoes():
    url_posicao = f"{URL_BASE}/Posicao"
    try:
        response = session.get(url_posicao)
        if response.status_code == 200:
            return response.json()
        print(f"Erro ao buscar posições. Status: {response.status_code}")
    except Exception as e:
        print(f"Erro de conexão na busca: {e}")
    return None

# ==========================================
# 3. TRANSFORMAÇÃO E CARGA (ETL)
# ==========================================
def processar_e_salvar(dados_json):
    if not dados_json or 'l' not in dados_json:
        return

    registros = []
    horario_referencia = dados_json.get('hr', '')
    
    # Navega pelo JSON aninhado e extrai os dados
    for linha in dados_json['l']:
        letreiro = linha.get('c')
        codigo_linha = linha.get('cl')
        
        for veiculo in linha.get('vs', []):
            registros.append({
                'horario_referencia': horario_referencia,
                'letreiro_linha': letreiro,
                'codigo_linha': codigo_linha,
                'prefixo_veiculo': veiculo.get('p'),
                'acessivel': veiculo.get('a'),
                'latitude': veiculo.get('py'),
                'longitude': veiculo.get('px'),
                'horario_captura_gps': veiculo.get('t') # Momento exato que o GPS atualizou
            })
    
    if registros:
        df = pd.DataFrame(registros)
        # Adiciona a data/hora em que nosso servidor rodou o script
        df['data_hora_extracao'] = datetime.now()
        
        # Envia para o PostgreSQL
        df.to_sql('posicao_veiculos', engine, if_exists='append', index=False)
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {len(df)} posições de ônibus salvas no banco!")

# ==========================================
# 4. LOOP DE EXECUÇÃO
# ==========================================
if __name__ == "__main__":
    print("Iniciando captura de dados em tempo real...")
    
    # A autenticação da SPTrans tem uma validade. Se o loop for infinito, 
    # é recomendado reautenticar periodicamente.
    while True:
        if autenticar():
            dados = buscar_posicoes()
            processar_e_salvar(dados)
        else:
            print("Tentando novamente na próxima iteração...")
            
        # Espera 120 segundos (2 minutos) para a próxima requisição
        # Não reduza muito esse tempo para evitar que a SPTrans bloqueie seu IP
        time.sleep(180)