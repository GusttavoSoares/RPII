import os
import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv

load_dotenv()
engine = create_engine(os.getenv("DATABASE_URL"))

# Query para listar as paradas de uma viagem específica de uma rota
query = """
SELECT 
    t.trip_id,
    t.trip_headsign,
    t.direction_id,
    COUNT(st.stop_id) AS qtd_paradas
FROM trips t
JOIN stop_times st ON t.trip_id = st.trip_id
JOIN routes r ON t.route_id = r.route_id
WHERE r.route_short_name = '4708-10'
GROUP BY t.trip_id, t.trip_headsign, t.direction_id
ORDER BY qtd_paradas DESC;
"""

df_rota = pd.read_sql_query(query, engine)
print(df_rota)