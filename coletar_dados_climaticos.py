import os
import openmeteo_requests
import requests_cache
import pandas as pd
from retry_requests import retry
from sqlalchemy import create_engine
from dotenv import load_dotenv

load_dotenv()

# 1. Configurar cache e retentativas (essencial para evitar bloqueios da API)
cache_session = requests_cache.CachedSession('.cache', expire_after = 3600)
retry_session = retry(cache_session, retries = 5, backoff_factor = 0.2)
openmeteo = openmeteo_requests.Client(session = retry_session)

# 2. Definir os parâmetros para São Paulo
url = "https://archive-api.open-meteo.com/v1/archive"
params = {
    "latitude": -23.5489,  # Latitude do centro de São Paulo
    "longitude": -46.6388, # Longitude do centro de São Paulo
    "start_date": "2026-09-16", # Semana da coleta do Olho Vivo
    "end_date": "2026-09-23",
    "hourly": ["precipitation", "wind_speed_10m", "temperature_2m"], # Chuva (mm), Vento (km/h) e Temperatura (°C)
    "timezone": "America/Sao_Paulo"
}

# 3. Executar a requisição
responses = openmeteo.weather_api(url, params=params)
response = responses[0]

# 4. Extrair os dados horários
hourly = response.Hourly()

# A ordem aqui segue exatamente a ordem passada na lista 'hourly' nos parâmetros
hourly_precipitation = hourly.Variables(0).ValuesAsNumpy()
hourly_wind_speed = hourly.Variables(1).ValuesAsNumpy()
hourly_temperature = hourly.Variables(2).ValuesAsNumpy()

# 5. Estruturar o DataFrame do Pandas
hourly_data = {"data_hora": pd.date_range(
    start = pd.to_datetime(hourly.Time(), unit = "s", utc = True),
    end = pd.to_datetime(hourly.TimeEnd(), unit = "s", utc = True),
    freq = pd.Timedelta(seconds = hourly.Interval()),
    inclusive = "left"
)}

# Preenchendo as colunas de métricas
hourly_data["chuva_mm"] = hourly_precipitation
hourly_data["vento_kmh"] = hourly_wind_speed
hourly_data["temperatura_c"] = hourly_temperature

df_clima = pd.DataFrame(data = hourly_data)

# 6. Converter o fuso horário para o horário local de SP
df_clima['data_hora'] = df_clima['data_hora'].dt.tz_convert('America/Sao_Paulo').dt.tz_localize(None)

# 7. Salvar no PostgreSQL
engine = create_engine(os.getenv("DATABASE_URL"))
df_clima.to_sql("clima_horario", engine, if_exists="replace", index=False)

print(df_clima[df_clima["chuva_mm"] > 0].to_string())
print(f"\n{len(df_clima)} horas salvas na tabela 'clima_horario'.")