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
