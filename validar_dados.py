import os
import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv

load_dotenv()
engine = create_engine(os.getenv("DATABASE_URL"))

# Query para listar as paradas de uma viagem específica de uma rota
query = """
SELECT 
    r.route_short_name, 
    r.route_long_name,
    t.trip_id,
    st.stop_sequence,
    s.stop_name,
    st.arrival_time,
    st.departure_time,
    s.stop_lat,
    s.stop_lon
FROM routes r
JOIN trips t ON r.route_id = t.route_id
JOIN stop_times st ON t.trip_id = st.trip_id
JOIN stops s ON st.stop_id = s.stop_id
WHERE r.route_short_name = '8050-10' -- Substitua por uma linha conhecida (ex: Praça Ramos)
ORDER BY t.trip_id, CAST(st.stop_sequence AS INTEGER)
LIMIT 60;
"""

df_rota = pd.read_sql_query(query, engine)
print(df_rota)