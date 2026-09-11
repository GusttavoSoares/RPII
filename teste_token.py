import os
import requests
from dotenv import load_dotenv

load_dotenv()

TOKEN = os.getenv("TOKEN")
URL = f"http://api.olhovivo.sptrans.com.br/v2.1/Login/Autenticar?token={TOKEN}"

print("Testando comunicação com a SPTrans...")
try:
    # Fazemos um POST (como a API exige)
    resposta = requests.post(URL)
    
    print(f"Código HTTP: {resposta.status_code}")
    print(f"Resposta da API: {resposta.text}")
    
    if resposta.text.strip().lower() == 'true':
        print("\nSUCESSO! Seu token foi ativado pela SPTrans!\n")
    else:
        print("\nNEGADO. O token ainda não está ativo no sistema deles.")
        
except Exception as e:
    print(f"Erro ao conectar: {e}")