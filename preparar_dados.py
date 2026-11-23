import os
import sys
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv

load_dotenv()

# ==========================================
# 1. CONFIGURAÇÕES
# ==========================================
engine = create_engine(os.getenv("DATABASE_URL"))

# --completo: usa as duas coletas (setembro + novembro, tabela onibus_posicao) e
# grava as tabelas com sufixo _completo, sem alterar as tabelas só de setembro.
SUFIXO = "_completo" if "--completo" in sys.argv else ""
TABELA_AVL = "onibus_posicao" if SUFIXO else "posicao_veiculos"

LINHAS = ["6000-10", "675K-10", "4313-10", "6450-10", "607C-10"]

RAIO_TOLERANCIA_M = 150      # distância máxima do GPS ao traçado (shapes.txt)
DIST_MIN_TRECHO_M = 2000     # espaçamento mínimo entre os pontos de controle
GAP_MAX_S = 7 * 60           # maior intervalo aceito entre leituras para interpolar
NOVA_VIAGEM_GAP_S = 15 * 60  # sem sinal por mais que isso = nova viagem
VEL_MAX_KMH = 80             # saltos acima disso são ruído de GPS
VEL_TRECHO_MIN, VEL_TRECHO_MAX = 2, 60

# No Olho Vivo, o sentido 2 tem codigo_linha = codigo do sentido 1 + 32768
OFFSET_SENTIDO_2 = 32768

RAIO_TERRA_M = 6371000

# ==========================================
# 2. FUNÇÕES GEOGRÁFICAS
# ==========================================
def haversine(lat1, lon1, lat2, lon2):
    """Equação (1) do artigo: distância geodésica em metros."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * RAIO_TERRA_M * np.arcsin(np.sqrt(a))

def para_metros(lat, lon, lat0, lon0):
    """Projeção plana local (válida na escala da cidade) usada só para a projeção ortogonal."""
    x = np.radians(lon - lon0) * RAIO_TERRA_M * np.cos(np.radians(lat0))
    y = np.radians(lat - lat0) * RAIO_TERRA_M
    return x, y

class Tracado:
    """Polilinha de um shape do GTFS, com distância acumulada calculada por Haversine."""

    def __init__(self, lat, lon):
        self.lat0, self.lon0 = lat.mean(), lon.mean()
        self.x, self.y = para_metros(lat, lon, self.lat0, self.lon0)
        trechos = haversine(lat[:-1], lon[:-1], lat[1:], lon[1:])
        self.dist_acum = np.concatenate([[0], np.cumsum(trechos)])
        self.comprimento = self.dist_acum[-1]

    def projetar(self, lat, lon, bloco=2000):
        """
        Projeção ortogonal mais curta de cada ponto sobre o traçado.
        Retorna (distância percorrida ao longo da linha, distância perpendicular), em metros.
        """
        px, py = para_metros(np.asarray(lat), np.asarray(lon), self.lat0, self.lon0)
        ax, ay = self.x[:-1], self.y[:-1]
        dx, dy = self.x[1:] - ax, self.y[1:] - ay
        seg_len2 = np.maximum(dx ** 2 + dy ** 2, 1e-9)
        seg_len = np.sqrt(seg_len2)

        s_out = np.empty(len(px))
        d_out = np.empty(len(px))
        for i in range(0, len(px), bloco):
            bx, by = px[i:i + bloco, None], py[i:i + bloco, None]
            t = np.clip(((bx - ax) * dx + (by - ay) * dy) / seg_len2, 0, 1)
            dist2 = (ax + t * dx - bx) ** 2 + (ay + t * dy - by) ** 2
            j = dist2.argmin(axis=1)
            linhas = np.arange(len(j))
            s_out[i:i + bloco] = self.dist_acum[j] + t[linhas, j] * seg_len[j]
            d_out[i:i + bloco] = np.sqrt(dist2[linhas, j])
        return s_out, d_out

# ==========================================
# 3. LEITURA DO GTFS E DO AVL
# ==========================================
def carregar_gtfs():
    viagens = pd.read_sql(
        """
        SELECT r.route_short_name AS linha, t.trip_id, t.direction_id::int AS direction_id, t.shape_id
        FROM trips t JOIN routes r USING (route_id)
        WHERE r.route_short_name IN %(linhas)s
        """,
        engine, params={"linhas": tuple(LINHAS)},
    )
    shapes = pd.read_sql(
        "SELECT shape_id, shape_pt_lat::float AS lat, shape_pt_lon::float AS lon, shape_pt_sequence::int AS seq "
        "FROM shapes WHERE shape_id IN %(ids)s",
        engine, params={"ids": tuple(viagens["shape_id"])},
    ).sort_values(["shape_id", "seq"])
    paradas = pd.read_sql(
        """
        SELECT st.trip_id, st.stop_sequence::int AS seq, st.arrival_time, s.stop_id, s.stop_name,
               s.stop_lat::float AS lat, s.stop_lon::float AS lon
        FROM stop_times st JOIN stops s USING (stop_id)
        WHERE st.trip_id IN %(ids)s
        """,
        engine, params={"ids": tuple(viagens["trip_id"])},
    ).sort_values(["trip_id", "seq"])
    return viagens, shapes, paradas

def carregar_avl():
    df = pd.read_sql(
        "SELECT letreiro_linha AS linha, codigo_linha, prefixo_veiculo, latitude, longitude, horario_captura_gps "
        f"FROM {TABELA_AVL}",
        engine,
    )
    df["direction_id"] = (df["codigo_linha"] >= OFFSET_SENTIDO_2).astype(int)
    return df

def segundos_gtfs(hhmmss):
    h, m, s = map(int, hhmmss.split(":"))
    return h * 3600 + m * 60 + s

def projetar_paradas(paradas_viagem, tracado):
    """Ajuste de paradas (Etapa 2.1): projeção ortogonal de cada ponto de ônibus no traçado."""
    s, _ = tracado.projetar(paradas_viagem["lat"].values, paradas_viagem["lon"].values)
    return paradas_viagem.assign(s=s, t_prog=paradas_viagem["arrival_time"].map(segundos_gtfs))

def pontos_de_controle(paradas_viagem):
    """
    Escolhe pontos espaçados de pelo menos DIST_MIN_TRECHO_M para delimitar os trechos.
    O terminal inicial é ignorado para não contar o tempo parado no terminal.
    """
    escolhidas = [paradas_viagem.iloc[1]]
    for _, p in paradas_viagem.iloc[2:-1].iterrows():
        if p["s"] - escolhidas[-1]["s"] >= DIST_MIN_TRECHO_M:
            escolhidas.append(p)
    return pd.DataFrame(escolhidas).reset_index(drop=True)

# ==========================================
# 4. LIMPEZA E SEPARAÇÃO EM VIAGENS (Etapa 2.3)
# ==========================================
def separar_viagens(pontos):
    """Recebe as leituras de um veículo em um sentido, ordenadas no tempo."""
    pontos = pontos.sort_values("horario_captura_gps").copy()
    t = (pontos["horario_captura_gps"] - pd.Timestamp(0)).dt.total_seconds().values
    s = pontos["s"].values

    dt = np.diff(t, prepend=t[0])
    ds = np.diff(s, prepend=s[0])
    # Volta ao início do traçado ou sinal perdido por muito tempo = nova viagem
    nova = (dt > NOVA_VIAGEM_GAP_S) | (ds < -1000)
    pontos["viagem"] = np.cumsum(nova)
    pontos["t"] = t
    return pontos

def limpar_viagem(v):
    """Remove saltos fisicamente impossíveis e garante avanço monotônico ao longo da linha."""
    s, t = v["s"].values, v["t"].values
    manter = [0]
    for i in range(1, len(v)):
        j = manter[-1]
        dt = t[i] - t[j]
        if dt <= 0:
            continue
        vel_kmh = (s[i] - s[j]) / dt * 3.6
        if vel_kmh > VEL_MAX_KMH or s[i] < s[j] - 300:
            continue
        manter.append(i)
    v = v.iloc[manter].copy()
    # Pequenos recuos (ruído de GPS) são achatados
    v["s"] = np.maximum.accumulate(v["s"].values)
    return v

def tempos_de_passagem(v, controles):
    """
    Interpola o instante em que o ônibus cruza cada ponto de controle.
    Usa a última leitura antes e a primeira depois do ponto; com isso, o tempo
    parado no terminal antes da partida não entra na conta.
    """
    s, t = v["s"].values, v["t"].values
    passagens = np.full(len(controles), np.nan)
    for k, b in enumerate(controles["s"].values):
        if not (s[0] < b <= s[-1]):
            continue
        i = np.searchsorted(s, b, side="left")
        if t[i] - t[i - 1] > GAP_MAX_S or s[i] == s[i - 1]:
            continue
        passagens[k] = t[i - 1] + (b - s[i - 1]) / (s[i] - s[i - 1]) * (t[i] - t[i - 1])
    return passagens

# ==========================================
# 5. EXECUÇÃO
# ==========================================
def processar():
    viagens_gtfs, shapes, paradas = carregar_gtfs()
    avl = carregar_avl()
    resultados, leituras, passagens = [], [], []

    for _, vg in viagens_gtfs.iterrows():
        shp = shapes[shapes["shape_id"] == vg["shape_id"]]
        tracado = Tracado(shp["lat"].values, shp["lon"].values)
        todas_paradas = projetar_paradas(paradas[paradas["trip_id"] == vg["trip_id"]].reset_index(drop=True), tracado)
        controles = pontos_de_controle(todas_paradas)

        dados = avl[(avl["linha"] == vg["linha"]) & (avl["direction_id"] == vg["direction_id"])].copy()
        total = len(dados)
        dados["s"], dados["dist_tracado"] = tracado.projetar(dados["latitude"].values, dados["longitude"].values)
        dados = dados[dados["dist_tracado"] <= RAIO_TOLERANCIA_M]
        print(f"{vg['linha']} sentido {vg['direction_id']}: {len(dados)}/{total} leituras a até "
              f"{RAIO_TOLERANCIA_M} m do traçado ({tracado.comprimento / 1000:.1f} km, {len(controles) - 1} trechos)")

        for prefixo, pts in dados.groupby("prefixo_veiculo"):
            pts = separar_viagens(pts)
            for n_viagem, v in pts.groupby("viagem"):
                if len(v) < 3:
                    continue
                v = limpar_viagem(v)
                viagem_id = f"{prefixo}-{vg['direction_id']}-{n_viagem}"
                identificacao = {"linha": vg["linha"], "direction_id": vg["direction_id"],
                                 "prefixo_veiculo": prefixo, "viagem_id": viagem_id}
                leituras.append(pd.DataFrame({**identificacao, "t": pd.to_datetime(v["t"].values, unit="s"),
                                              "s": v["s"].values}))

                # Horário de passagem em todos os pontos de ônibus (para intervalos e comboios)
                em_cada_ponto = tempos_de_passagem(v, todas_paradas)
                ok = ~np.isnan(em_cada_ponto)
                passagens.append(pd.DataFrame({**identificacao, "stop_sequence": todas_paradas["seq"].values[ok],
                                               "stop_id": todas_paradas["stop_id"].values[ok],
                                               "stop_name": todas_paradas["stop_name"].values[ok],
                                               "s": todas_paradas["s"].values[ok],
                                               "t_passagem": pd.to_datetime(em_cada_ponto[ok], unit="s")}))

                passagens_controle = tempos_de_passagem(v, controles)
                for k in range(len(controles) - 1):
                    if np.isnan(passagens_controle[k]) or np.isnan(passagens_controle[k + 1]):
                        continue
                    origem, destino = controles.iloc[k], controles.iloc[k + 1]
                    resultados.append({
                        "linha": vg["linha"],
                        "direction_id": vg["direction_id"],
                        "sentido": vg["linha"] + (" ida" if vg["direction_id"] == 0 else " volta"),
                        "prefixo_veiculo": prefixo,
                        "viagem_id": viagem_id,
                        "trecho": k,
                        "trecho_nome": f"{origem['stop_name']} → {destino['stop_name']}",
                        "s_inicio": origem["s"],
                        "s_fim": destino["s"],
                        "comprimento_m": destino["s"] - origem["s"],
                        "tempo_programado_s": destino["t_prog"] - origem["t_prog"],
                        "t_inicio": passagens_controle[k],
                        "t_fim": passagens_controle[k + 1],
                    })

    df = pd.DataFrame(resultados)
    df["tempo_percurso_s"] = df["t_fim"] - df["t_inicio"]
    df["velocidade_kmh"] = df["comprimento_m"] / df["tempo_percurso_s"] * 3.6
    df["t_inicio"] = pd.to_datetime(df["t_inicio"], unit="s")
    df["t_fim"] = pd.to_datetime(df["t_fim"], unit="s")

    antes = len(df)
    df = df[df["velocidade_kmh"].between(VEL_TRECHO_MIN, VEL_TRECHO_MAX)]
    print(f"\nTrechos com velocidade implausível removidos: {antes - len(df)}")
    return df, pd.concat(leituras), pd.concat(passagens)

if __name__ == "__main__":
    df, leituras, passagens = processar()
    leituras.to_sql("leituras_viagem" + SUFIXO, engine, if_exists="replace", index=False, chunksize=50000)
    passagens.to_sql("passagens_parada" + SUFIXO, engine, if_exists="replace", index=False, chunksize=50000)
    print(f"{len(leituras)} leituras limpas salvas em 'leituras_viagem{SUFIXO}'.")
    print(f"{len(passagens)} passagens por ponto de ônibus salvas em 'passagens_parada{SUFIXO}'.")
    df.to_sql("tempos_trecho" + SUFIXO, engine, if_exists="replace", index=False)
    df.to_csv(f"data/tempos_trecho{SUFIXO}.csv", index=False)
    print(f"{len(df)} passagens por trecho salvas na tabela 'tempos_trecho{SUFIXO}'.\n")
    print(df.groupby("sentido").agg(
        passagens=("tempo_percurso_s", "size"),
        viagens=("viagem_id", "nunique"),
        trechos=("trecho", "nunique"),
        tempo_medio_min=("tempo_percurso_s", lambda x: round(x.mean() / 60, 1)),
        vel_media_kmh=("velocidade_kmh", lambda x: round(x.mean(), 1)),
    ))
