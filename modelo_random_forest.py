"""Random Forest para prever o tempo de percurso por trecho, em segundos."""

import argparse
from datetime import date

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import ParameterGrid

from modelo_knn import (
    DIA_TESTE,
    FEATURES_BASE,
    FEATURES_CONTEXTO,
    adicionar_historico,
    carregar,
    engine,
    metricas,
)
from base_completa import executar


ALVO = "tempo_percurso_s"
DIA_ALAGAMENTO = pd.Timestamp("2026-09-22")
COLUNA_ALAGAMENTO = "incidente_flag"
MIN_PASSAGENS_VALIDACAO = 1000  # Mesmo corte de validar_k().
SEMENTE = 42
GRADE = list(ParameterGrid({"max_features": [0.7, 1.0], "min_samples_leaf": [3, 10]}))
VARIANTES = {
    "Random Forest sem contexto": FEATURES_BASE,
    "Random Forest com contexto": FEATURES_CONTEXTO,
}
REFERENCIAS_RELATORIO = {
    "Mediana histórica": (85.2, 217.3, 14.5, 0.40),
    "Ônibus anterior": (83.3, 179.0, 16.1, 0.59),
    "KNN sem contexto": (74.1, 176.6, 13.6, 0.60),
    "KNN com contexto": (76.5, 178.3, 14.1, 0.60),
}
COLUNAS_METRICAS = ["MAE (s)", "RMSE (s)", "MAPE (%)", "R²"]


def criar_modelo(parametros):
    return RandomForestRegressor(
        n_estimators=150, random_state=SEMENTE, n_jobs=-1, **parametros
    )


def selecionar_parametros(treino):
    dias_treino = treino["dia"]
    if dias_treino.nunique() < 2:
        raise ValueError("São necessários pelo menos dois dias de treino para validar por dia.")
    dias_validacao = [
        dia for dia, total in dias_treino.value_counts().sort_index().items()
        if total >= MIN_PASSAGENS_VALIDACAO
    ]
    if not dias_validacao:
        raise ValueError("A validação do KNN exige pelo menos um dia com mil passagens.")

    erros = {nome: np.zeros((len(dias_validacao), len(GRADE))) for nome in VARIANTES}
    for linha, dia in enumerate(dias_validacao):
        mascara = dias_treino.eq(dia)
        ajuste_bruto = treino.loc[~mascara]
        ajuste = adicionar_historico(ajuste_bruto, ajuste_bruto)
        validacao = adicionar_historico(ajuste, treino.loc[mascara])
        if ajuste.empty or validacao.empty:
            raise ValueError(f"Faltam passagens com histórico para a validação de {dia.date()}.")
        for nome, variaveis in VARIANTES.items():
            x_ajuste, y_ajuste = ajuste[variaveis], ajuste[ALVO]
            x_val, y_val = validacao[variaveis], validacao[ALVO]
            for coluna, parametros in enumerate(GRADE):
                modelo = criar_modelo(parametros).fit(x_ajuste, y_ajuste)
                erros[nome][linha, coluna] = mean_absolute_error(y_val, modelo.predict(x_val))

    melhores = {}
    for nome, erros_por_dia in erros.items():
        mae_medio = erros_por_dia.mean(axis=0)
        indice = int(mae_medio.argmin())
        melhores[nome] = GRADE[indice]
        print(f"{nome}: MAE médio na validação = {mae_medio[indice]:.2f} s   {GRADE[indice]}")
    return melhores


def avaliar(treino_bruto, teste_bruto, coluna_alagamento=None):
    melhores = selecionar_parametros(treino_bruto)
    treino = adicionar_historico(treino_bruto, treino_bruto)
    teste = adicionar_historico(treino_bruto, teste_bruto)
    if treino.empty or teste.empty:
        raise ValueError("Faltam passagens com histórico no treino ou no dia de teste.")

    y_teste = teste[ALVO]
    print(f"Passagens avaliadas após aplicar o histórico do KNN: {len(teste)}")
    resultados = {
        "Mediana histórica": metricas(y_teste, teste["tempo_historico_s"]),
        "Ônibus anterior": metricas(y_teste, teste["tempo_onibus_anterior_s"]),
    }
    resultados_evento = {}
    for nome, variaveis in VARIANTES.items():
        x_teste = teste[variaveis]
        modelo = criar_modelo(melhores[nome]).fit(treino[variaveis], treino[ALVO])
        previsto = modelo.predict(x_teste)
        resultados[nome] = metricas(y_teste, previsto)

        if nome == "Random Forest com contexto":
            importancia = permutation_importance(
                modelo, x_teste, y_teste, scoring="neg_mean_absolute_error",
                n_repeats=5, random_state=SEMENTE,
            )
            ordenada = pd.Series(importancia.importances_mean, index=variaveis)
            print("\nAumento do MAE (s) ao embaralhar cada variável:")
            print(ordenada.sort_values(ascending=False).round(2).to_string())

        if coluna_alagamento:
            for valor, grupo in ((1, "com alagamento"), (0, "sem alagamento")):
                mascara = teste[coluna_alagamento].eq(valor).to_numpy()
                if mascara.any():
                    resultados_evento[f"{nome} | {grupo} (n={mascara.sum()})"] = metricas(
                        y_teste.iloc[mascara], previsto[mascara]
                    )

    if resultados_evento:
        positivos_treino = treino[coluna_alagamento].eq(1).sum()
        print(f"\nPassagens marcadas com alagamento no treino: {positivos_treino}")
        exibir_tabela("Desempenho por condição no dia do evento", resultados_evento)
    return resultados


def exibir_tabela(titulo, linhas):
    print(f"\n{titulo}")
    print(pd.DataFrame.from_dict(linhas, orient="index", columns=COLUNAS_METRICAS).round(2).to_string())


def gravar_contexto_postgres(dados):
    with engine.begin() as conexao:
        dados.to_sql(
            "tempos_trecho_contexto", conexao, if_exists="fail", index=False, chunksize=2000
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dia-teste", type=date.fromisoformat, help="Dia de teste em AAAA-MM-DD.")
    parser.add_argument("--estudo-alagamento", nargs="?", const=COLUNA_ALAGAMENTO, metavar="COLUNA_DA_FLAG")
    parser.add_argument("--so-setembro", action="store_true",
                        help="Só a coleta 1, como no relatório parcial (padrão: setembro + novembro).")
    parser.add_argument("--salvar-postgres", action="store_true")
    args = parser.parse_args()

    # Padrão: setembro + novembro. As outras opções continuam valendo para a coleta 1.
    if not (args.so_setembro or args.dia_teste or args.estudo_alagamento or args.salvar_postgres):
        executar("Random Forest", criar_modelo, GRADE)
        return

    # As mesmas junções do KNN também fornecem o ônibus anterior já concluído.
    dados = carregar()
    datas = dados["dia"]
    if dados["t_inicio"].isna().any():
        raise ValueError("Há passagens sem data em t_inicio.")
    dia_teste = DIA_ALAGAMENTO if args.estudo_alagamento else DIA_TESTE
    if args.dia_teste is not None:
        dia_teste = pd.Timestamp(args.dia_teste)

    if args.estudo_alagamento:
        treino = dados.loc[datas.ne(dia_teste)]  # Mesmos demais dias do estudo de evento.
    else:
        treino = dados.loc[datas.lt(dia_teste)]
    teste = dados.loc[datas.eq(dia_teste)]
    if treino.empty or teste.empty:
        parser.error("A base precisa conter o dia de teste e os dias de treino.")
    if args.estudo_alagamento and args.estudo_alagamento not in dados:
        parser.error("Use o nome original da coluna da flag de alagamento carregada pelo KNN.")

    print(f"Teste em {dia_teste.date()}: {len(treino)} passagens de treino, {len(teste)} de teste.")
    resultados = avaliar(treino, teste, args.estudo_alagamento)
    exibir_tabela("Métricas calculadas neste teste", resultados)
    if not args.estudo_alagamento and dia_teste == DIA_TESTE:
        exibir_tabela("Referências do relatório parcial para o teste de 23/09", REFERENCIAS_RELATORIO)
    if args.salvar_postgres:
        gravar_contexto_postgres(dados)
        print("Base com contexto gravada em tempos_trecho_contexto.")


if __name__ == "__main__":
    main()
