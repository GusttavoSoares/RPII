# RP II — Mobilidade SP

## Pré-requisitos

- Python 3.10+
- PostgreSQL em execução (local ou remoto)
## Instalação

```bash
# Criar e ativar o ambiente virtual
python3 -m venv .venv
source .venv/bin/activate

# Instalar as dependências
pip install -r requirements.txt
```

## Configuração

Crie um arquivo `.env` na raiz do projeto com:

```
DATABASE_URL=postgresql://usuario:senha@host:5432/nome_do_banco
TOKEN=seu_token_da_api_sptrans
```

## Dados de entrada

Coloque o arquivo GTFS compactado em `data/herebr_gtfs.zip` 
## Uso

Execute os scripts na ordem abaixo, conforme a necessidade.

### 1. Carregar a base GTFS no banco

```bash
python criabase.py
```

Lê `data/herebr_gtfs.zip`, extrai as tabelas `.txt` do GTFS e carrega cada uma como uma tabela no PostgreSQL.

### 2. Importar as posições coletadas do Olho Vivo

```bash
python importar_avl.py data/linhasOnibus.csv
```

Lê o CSV exportado do Google Sheets, corrige as coordenadas (a planilha em pt-BR trocou o ponto decimal por separador de milhar), converte o horário do GPS de UTC para o horário de SP, remove duplicatas e grava a tabela `posicao_veiculos`. Use `--dry-run` para conferir sem gravar.

### 3. Coletar dados meteorológicos

```bash
python coletar_dados_climaticos.py
```

Baixa chuva, vento e temperatura por hora do Open-Meteo para a semana da coleta e grava a tabela `clima_horario`.

### 4. Coletar eventos de exceção (alagamentos do CGE)

```bash
python eventos_cge.py
```

Lê o histórico de alagamentos do CGE (Prefeitura de SP) de 16 a 23/09, converte rua + referência em coordenadas pelo OpenStreetMap (Nominatim para números, Overpass para cruzamentos; cache em `data/geocode_cache.json`) e projeta cada ponto no traçado das linhas. Grava as tabelas `eventos_cge` e `eventos_linha`.

### 5. Calcular os tempos de percurso por trecho

```bash
python preparar_dados.py
```

Projeta cada leitura de GPS no traçado da linha (`shapes.txt`), descarta leituras a mais de 150 m, separa as viagens de cada veículo, remove saltos impossíveis e interpola o instante em que o ônibus passa por pontos de controle espaçados de ~2 km. Grava a tabela `tempos_trecho` (uma linha por ônibus × trecho).

### 6. Treinar e avaliar os modelos

```bash
python modelo_knn.py --so-setembro
```

(Sem `--so-setembro`, o script usa as duas coletas; ver passo 11.) Treina com 16–22/09 e testa em 23/09. Escolhe `k` por validação cruzada por dia, compara o KNN com e sem contexto (clima + flag de alagamento) com dois baselines (mediana histórica do trecho e tempo do ônibus anterior) e calcula o intervalo de 95% a partir dos vizinhos. Gráficos 01–08 em `resultados/`.

### 7. Estudo de caso dos alagamentos

```bash
python estudo_eventos.py
```

Compara o tempo de viagem em 22/09 nos trechos alagados com um dia normal e mede o erro dos modelos durante os alagamentos. Gráficos 10–11.

### 8. Mapas e animação

```bash
python mapas.py
```

Mapa da velocidade no pico da manhã com os alagamentos e animação em MP4 dos ônibus na manhã de 22/09 (requer `ffmpeg`). Gráficos 12–13.

### 9. Comboios e paradas longas

```bash
python comboios.py
python paradas_longas.py
```

`comboios.py` usa o horário interpolado de passagem em cada ponto de ônibus (tabela `passagens_parada`, gerada por `preparar_dados.py`) para comparar o intervalo real entre ônibus com o planejado (`frequencies.txt`) e marcar chegadas em comboio (intervalo < 25% do planejado). Gráficos 14–16, incluindo o diagrama espaço-tempo.

`paradas_longas.py` detecta ônibus parados por 3 min ou mais (duas leituras seguidas no mesmo lugar, tabela `leituras_viagem`) e separa terminal, ponto de ônibus e fora de ponto. Paradas curtas (20–60 s) não são mensuráveis com leituras a cada 3 min. Gráficos 17–19.

### 10. Intervalos nos pontos auditados (Figura 1 do artigo)

```bash
python intervalo_pontos.py
```

Refaz a Figura 1 nos mesmos 5 pontos, comparando o método do artigo (ônibus detectado a até 150 m do ponto) com a interpolação ao longo da linha. Com leituras a cada 3 min, o raio de 150 m detecta só 26–51% das passagens, o que infla o intervalo medido. Gráficos 20 (um por ponto) e 21 (resumo).

### 11. Duas coletas (setembro + novembro): KNN, Random Forest e RNA

A tabela `onibus_posicao` reúne a coleta 1 (16–23/09) e a coleta 2 (06–19/11). Na coleta 2 o horário do GPS não foi gravado, então `horario_captura_gps` recebe o horário da coleta (estimado ou do monitoramento). O Excel equivalente pode ser gerado com `python juntar_coletas.py data/planilha_coleta2.xlsx`.

```bash
python preparar_dados.py --completo   # trechos das duas coletas -> tempos_trecho_completo
python clima_completo.py              # Open-Meteo (centro + 5 regiões) -> clima_*_completo
python eventos_cge.py --completo      # alagamentos do CGE das duas coletas -> eventos_*_completo

python modelo_knn.py                  # cada modelo sozinho, na base set + nov
python modelo_random_forest.py
python modelo_rna.py
python modelos.py                     # os três lado a lado + gráficos 30–34
```

As tabelas com sufixo `_completo` não alteram as de setembro, usadas pelos passos 1–10. Cada arquivo de modelo define o seu `criar_modelo()` e a sua `GRADE` de hiperparâmetros. `base_completa.py` concentra a base set + nov e o protocolo comum: teste em 23/09 e 17–19/11, treino nos demais dias e hiperparâmetros escolhidos por validação cruzada agrupada por dia (3 grupos). Cada modelo é treinado sem contexto e com contexto (chuva/vento/temperatura do Open-Meteo, no centro e na região do trecho, e flag de alagamento do CGE) e comparado com a mediana histórica e com o tempo do ônibus anterior. Use `--so-setembro` para reproduzir o relatório parcial (teste em 23/09). As saídas ficam em `resultados/modelos/`: métricas, MAE por recorte (coleta, chuva, alagamento), hiperparâmetros, importância das variáveis e gráficos.
