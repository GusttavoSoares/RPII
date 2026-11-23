import os
import re
import json
import time
import requests
import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv

from preparar_dados import Tracado, carregar_gtfs, SUFIXO

load_dotenv()

# ==========================================
# 1. CONFIGURAÇÕES
# ==========================================
engine = create_engine(os.getenv("DATABASE_URL"))

DATAS = pd.date_range("2026-09-16", "2026-09-23", freq="D")
if SUFIXO:  # --completo: inclui a segunda coleta
    DATAS = DATAS.append(pd.date_range("2026-11-06", "2026-11-19", freq="D"))
URL_CGE = "https://www.cgesp.org/v3/alagamentos.jsp"
URL_NOMINATIM = "https://nominatim.openstreetmap.org/search"
URL_OVERPASS = "https://overpass-api.de/api/interpreter"
HEADERS = {"User-Agent": "RP2-EACH-USP-mobilidade/1.0 (projeto academico)"}
CACHE_GEO = "data/geocode_cache.json"

# Abreviações usadas pelo CGE -> nomes como aparecem no OpenStreetMap
ABREVIACOES = {
    "AV": "Avenida", "R": "Rua", "AL": "Alameda", "PC": "Praça", "PCA": "Praça", "PTE": "Ponte",
    "VD": "Viaduto", "VEL": "Elevado", "JR": "Junior", "ESTR": "Estrada", "TV": "Travessa", "LGO": "Largo",
    "STO": "Santo", "STA": "Santa", "PRES": "Presidente", "PROF": "Professor", "COMEN": "Comendador",
    "DR": "Doutor", "ENG": "Engenheiro", "GAL": "General", "MAL": "Marechal", "CEL": "Coronel",
    "JORN": "Jornalista", "BRIG": "Brigadeiro", "DEP": "Deputado", "SEN": "Senador",
}
PREFIXOS_RUA = ("AV ", "R ", "AL ", "PC ", "PCA ", "VD ", "ESTR ", "TV ", "LGO ", "MARGINAL ")
# Retângulo da cidade de São Paulo (oeste, norte, leste, sul) para o Nominatim não buscar em outras cidades
VIEWBOX_SP = "-46.83,-23.36,-46.36,-24.01"
ACENTOS = {"a": "[aáàâã]", "e": "[eéê]", "i": "[ií]", "o": "[oóôõ]", "u": "[uúü]", "c": "[cç]"}

# ==========================================
# 2. COLETA DO HISTÓRICO DO CGE
# ==========================================
def coletar_dia(data):
    resposta = requests.get(URL_CGE, params={"dataBusca": data.strftime("%d/%m/%Y"), "enviaBusca": "Buscar"},
                            headers=HEADERS, timeout=30)
    html = resposta.text
    eventos = []
    zona = bairro = None
    # Percorre o HTML em ordem: título da zona, nome do bairro e cada ponto de alagamento
    padrao = re.compile(
        r'<h1 class="tit-bairros">(?P<zona>[^<]+)</h1>'
        r'|<td class="bairro[^"]*">\s*(?P<bairro>[^<]+?)\s*<hr'
        r'|<li class="(?P<status>(?:ativo|inativo)-(?:transitavel|intransitavel))"'
        r'[\s\S]*?De (?P<ini>\d\d:\d\d) a (?P<fim>\d\d:\d\d)<br/>(?P<rua>[^<]+)</li>'
        r'[\s\S]*?Sentido: (?P<sentido>[^<]*)<br/>Referência: (?P<ref>[^<]*)</li>'
    )
    for m in padrao.finditer(html):
        if m["zona"]:
            zona = m["zona"].strip()
        elif m["bairro"]:
            bairro = m["bairro"].strip()
        else:
            eventos.append({
                "data": data.date(), "zona": zona, "bairro": bairro,
                "inicio": pd.Timestamp(f"{data.date()} {m['ini']}"),
                "fim": pd.Timestamp(f"{data.date()} {m['fim']}"),
                "intransitavel": m["status"].endswith("-intransitavel"),
                "rua": m["rua"].strip(), "sentido": m["sentido"].strip(), "referencia": m["ref"].strip(),
            })
    return eventos

# ==========================================
# 3. GEOCODIFICAÇÃO (OpenStreetMap)
# ==========================================
def expandir(nome):
    nome = re.sub(r"[.\-]", " ", nome)
    return " ".join(ABREVIACOES.get(p, p.title()) for p in nome.split())

def nominatim(consulta, cache):
    if consulta not in cache:
        time.sleep(1.1)  # política de uso do Nominatim: no máximo 1 requisição por segundo
        r = requests.get(URL_NOMINATIM, params={"q": consulta, "format": "json", "limit": 1, "countrycodes": "br",
                                                "viewbox": VIEWBOX_SP, "bounded": 1},
                         headers=HEADERS, timeout=30).json()
        cache[consulta] = r[0] if r else None
    return cache[consulta]

def regex_nome(rua):
    """
    'Rua Leopoldo Couto Magalhaes Junior' -> regex que também aceita
    'Rua Leopoldo Couto de Magalhães Júnior' (acentos e palavras intermediárias).
    """
    palavras = ["".join(ACENTOS.get(ch, ch) for ch in p.lower()) for p in rua.split()]
    return "^" + ".*".join(palavras) + "$"

def cruzamento(rua1, rua2, cache):
    """Nó do OpenStreetMap compartilhado pelas duas ruas (a esquina)."""
    chave = f"cruzamento|{rua1}|{rua2}"
    if chave not in cache:
        consulta = (f'[out:json][timeout:50];area["name"="São Paulo"]["admin_level"="8"]->.a;'
                    f'way(area.a)["highway"]["name"~"{regex_nome(rua1)}",i]->.w1;'
                    f'way(area.a)["highway"]["name"~"{regex_nome(rua2)}",i]->.w2;'
                    f'node(w.w1)(w.w2);out;')
        for tentativa in range(4):
            try:
                resposta = requests.post(URL_OVERPASS, data={"data": consulta}, headers=HEADERS, timeout=90)
                resposta.raise_for_status()
                nos = resposta.json()["elements"]
                break
            except (requests.RequestException, ValueError, KeyError):
                # Overpass sobrecarregado (429/504 ou HTML em vez de JSON): espera e tenta de novo
                time.sleep(15 * (tentativa + 1))
        else:
            print(f"  Overpass indisponível para {rua1} x {rua2}; usando só a rua")
            return None  # não vai para o cache, para tentar de novo numa próxima execução
        cache[chave] = {"lat": nos[0]["lat"], "lon": nos[0]["lon"]} if nos else None
    return cache[chave]

def geocodificar(ev, cache):
    rua = expandir(ev["rua"])
    numero = re.search(r"N\.?\s*(\d+)", ev["referencia"])
    if numero:
        r = nominatim(f"{rua}, {numero.group(1)}, São Paulo, SP", cache)
        if r:
            # O OSM quase não tem numeração em SP: em geral volta um ponto qualquer da rua
            return float(r["lat"]), float(r["lon"]), "número (aproximado)"
    if ev["referencia"].startswith(PREFIXOS_RUA):
        r = cruzamento(rua, expandir(ev["referencia"]), cache)
        if r:
            return float(r["lat"]), float(r["lon"]), "cruzamento"
    r = nominatim(f"{rua}, São Paulo, SP", cache)
    if r:
        return float(r["lat"]), float(r["lon"]), "só a rua"
    return None, None, "não encontrado"

# ==========================================
# 4. EXECUÇÃO
# ==========================================
if __name__ == "__main__":
    eventos = []
    for data in DATAS:
        do_dia = coletar_dia(data)
        print(f"{data:%d/%m}: {len(do_dia)} pontos de alagamento")
        eventos += do_dia
    eventos = pd.DataFrame(eventos)
    eventos.insert(0, "evento_id", range(len(eventos)))

    cache = json.load(open(CACHE_GEO)) if os.path.exists(CACHE_GEO) else {}
    geo = [geocodificar(ev, cache) for _, ev in eventos.iterrows()]
    json.dump(cache, open(CACHE_GEO, "w"), ensure_ascii=False, indent=1)
    eventos[["lat", "lon", "precisao_geo"]] = pd.DataFrame(geo, index=eventos.index)

    # Posição de cada evento ao longo do traçado de cada linha e sentido
    viagens, shapes, _ = carregar_gtfs()
    projecoes = []
    localizados = eventos.dropna(subset=["lat"])
    for _, vg in viagens.iterrows():
        shp = shapes[shapes["shape_id"] == vg["shape_id"]]
        s, d = Tracado(shp["lat"].values, shp["lon"].values).projetar(localizados["lat"].values,
                                                                     localizados["lon"].values)
        projecoes.append(pd.DataFrame({"evento_id": localizados["evento_id"].values, "linha": vg["linha"],
                                       "direction_id": vg["direction_id"], "s_evento": s, "dist_tracado_m": d}))
    projecoes = pd.concat(projecoes)

    eventos.to_sql("eventos_cge" + SUFIXO, engine, if_exists="replace", index=False)
    projecoes.to_sql("eventos_linha" + SUFIXO, engine, if_exists="replace", index=False)

    perto = projecoes[projecoes["dist_tracado_m"] <= 1000].merge(eventos, on="evento_id")
    print(f"\n{len(eventos)} eventos salvos em 'eventos_cge{SUFIXO}'. Eventos a até 1 km de alguma linha:")
    print(perto[["inicio", "fim", "rua", "referencia", "precisao_geo", "linha", "direction_id",
                 "dist_tracado_m"]].round({"dist_tracado_m": 0}).to_string(index=False))
