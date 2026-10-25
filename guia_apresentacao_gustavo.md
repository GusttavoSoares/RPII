# Guia das partes do Gustavo (slides 11 a 18)

Para entender o que está sendo dito em cada slide. Já está no escopo novo: só o KNN e as duas referências simples, sem Random Forest nem MLP.

---

## Antes de tudo: o vocabulário básico

- **Trecho:** cada linha de ônibus foi cortada em pedaços de cerca de 2 km. Um trecho leva em média **7,7 minutos** para ser percorrido.
- **Passagem:** um ônibus percorrendo um trecho uma vez. É a unidade que o modelo prevê: "quanto tempo esse ônibus vai levar neste trecho agora?". São cerca de 52 mil passagens no total.
- **Treino e teste:** o modelo aprende com as passagens de **16 a 22/09** (treino, 39.870 passagens) e é avaliado em **23/09** (teste, 12.622 passagens), um dia que ele nunca viu. Isso imita o uso real: aprender com o passado e prever o futuro.
- **Variáveis (features):** as informações que o modelo recebe sobre cada passagem:
  - horário do dia;
  - tempo típico do trecho naquele horário;
  - comprimento do trecho;
  - tempo que o ônibus anterior levou no mesmo trecho;
  - minutos desde que o ônibus anterior passou.
- **Contexto:** as variáveis extras de clima e eventos: chuva na hora, chuva acumulada em 3 h, temperatura, vento e a **flag de alagamento** (1 se havia um alagamento do CGE a até 300 m do trecho naquele horário, 0 se não).
- **KNN sem contexto / com contexto:** o mesmo algoritmo rodado duas vezes. "Sem contexto" usa só as variáveis básicas. "Com contexto" usa também clima e alagamento. A ideia é medir se o clima ajuda.

---

## Slide 11 · Escolha do número de vizinhos

**O que é o KNN.** Para prever uma passagem, o modelo procura no histórico as **K passagens mais parecidas** (os "vizinhos") e devolve a média do tempo delas. "Parecida" quer dizer números próximos nas variáveis: mesmo horário, tempo típico parecido, ônibus anterior com tempo parecido. Não tem nada a ver com vizinho no mapa.

**Padronização.** Antes de comparar, todas as variáveis são colocadas na mesma escala. Sem isso, o comprimento do trecho (≈ 2.000 metros) dominaria a comparação e a hora (0 a 23) quase não contaria.

**O gráfico** (03_curva_k):
- **eixo X:** o K testado (1, 3, 5, 10 … 300), em escala logarítmica, por isso os números não ficam igualmente espaçados;
- **eixo Y:** o erro médio (MAE, explicado no slide 12) em segundos;
- **K = 1:** erra cerca de 97 s, porque copia um único caso, e se aquele ônibus pegou um acidente a previsão herda isso;
- **K grande** (300): o erro volta a subir, porque o modelo precisa incluir casos pouco parecidos para completar 300 e a previsão fica genérica;
- **mínimo em K = 50, com cerca de 75 s.** Entre 30 e 150 a curva é quase plana, ou seja, qualquer valor nessa faixa funciona bem.

**Pesos uniformes × pela distância.** São dois jeitos de tirar a média dos vizinhos. Uniforme: todos contam igual. Pela distância: os mais parecidos contam mais. No gráfico as duas linhas praticamente se sobrepõem, então a escolha **não fez diferença**.

**Como o K foi escolhido (validação cruzada por dia).** O dia 23 não pode ser usado para escolher o K, senão o teste deixaria de ser "nunca visto". Por isso:
1. tira-se um dia do treino (por exemplo, 17/09);
2. treina-se com os outros dias e mede-se o erro no dia retirado;
3. repete-se para cada dia de treino e tira-se a média.

O gráfico mostra essa média. Separar por dia, e não por passagens aleatórias, evita que o modelo "cole" de ônibus do mesmo dia.

**Detalhe:** o gráfico é do KNN **com contexto** (melhor K = 50). O KNN **sem contexto** escolheu K = 150. As duas versões usaram pesos pela distância.

**Pergunta provável:** "Por que não usar K = 1?". Resposta: com um vizinho o modelo copia o acaso de um único ônibus, e a média de vários casos cancela esse acaso.

---

## Slide 12 · KNN contra as referências

**MAE (erro absoluto médio).** Para cada passagem do dia 23, mede-se o tamanho do erro (|real − previsto|) e tira-se a média. Exemplo: errou 60 s, 90 s e 30 s, então MAE = 60 s. "Absoluto" porque erros para mais e para menos não podem se cancelar. Quanto menor, melhor.

**As duas referências (baselines).** Não são algoritmos de aprendizado de máquina, são "chutes inteligentes" que servem de régua. Se o KNN não ganhar deles, não vale a pena.
- **Média histórica:** para cada trecho e cada hora, pega-se o tempo típico nos dias de treino e usa-se esse valor como previsão. Tecnicamente é a **mediana**, não a média, porque a mediana não se deixa puxar por um dia de trânsito absurdo. No gráfico está "Média histórica" e no artigo "Mediana histórica": é a mesma coisa.
- **Ônibus anterior:** "este ônibus vai levar o mesmo tempo que o anterior levou neste trecho". Se não passou nenhum ônibus na última hora, usa a mediana histórica.

**Os números** (04_comparacao_modelos):

| | MAE |
|---|---|
| Média histórica | 85 s |
| Ônibus anterior | 83 s |
| **KNN sem contexto** | **74 s** |
| KNN com contexto | 76 s |

- O KNN sem contexto erra **13% menos** que a média histórica ((85 − 74) / 85) e **11% menos** que o ônibus anterior.
- Em porcentagem do tempo do trecho, o erro médio é de **13,6%** (o MAPE), cerca de 1 min 14 s num trecho de 7,7 min.
- **Adicionar clima e alagamento não ajudou** (76 s contra 74 s). Isso é explicado no slide 17.

**Pergunta provável:** "13% é pouco?". Resposta: as referências já são boas, porque usam o histórico do próprio trecho, e o ganho se concentra nos horários de pico (slide 15), que é justamente quando importa.

---

## Slide 13 · Previsto × real

**O gráfico** (05_previsto_vs_real):
- **eixo X:** quanto tempo o ônibus realmente levou no trecho (dia 23);
- **eixo Y:** quanto o KNN previu;
- **linha tracejada:** "previsão perfeita" (previsto = real). Quanto mais perto dela, melhor;
- **hexágonos:** como são 12 mil pontos, eles foram agrupados em hexágonos. Quanto mais escuro, mais passagens naquele lugar. A escala de cor é logarítmica, cada tom equivale a cerca de 10 vezes mais passagens.

**Leitura:**
- A maior parte das passagens está na mancha escura entre 3 e 10 minutos, colada na diagonal. Nos casos comuns, o modelo acerta bem.
- **Acima de 15 minutos reais, os pontos ficam abaixo da diagonal:** o modelo prevê menos do que aconteceu, ou seja, **subestima atrasos extremos**.
- O motivo: o KNN tira a média de casos do histórico, e viagens muito lentas são raras. Os vizinhos de uma viagem extrema são, em geral, viagens normais. Esses extremos são exatamente os eventos de exceção (alagamento, acidente) que o projeto quer prever. É uma limitação a deixar clara.

---

## Slide 14 · Como são as previsões (intervalo de 95%)

**O gráfico** (07_serie_trecho): um trecho da linha **6000-10 ida**, entre os pontos Baltazarini e Elevatória Sabesp, ao longo de todo o dia 23.
- **pontos pretos:** o tempo real de cada ônibus;
- **linha azul:** a previsão do KNN, que sobe no pico da manhã (≈ 6h–9h), acompanhando os dados;
- **linha cinza tracejada:** a média histórica, que muda em degraus porque é um valor por hora;
- **faixa azul clara:** o intervalo de 95%.

**O que é o intervalo de 95%.** Além de um número ("6 minutos"), o modelo dá uma faixa ("entre 4 e 8 minutos"). Vem de graça no KNN: o modelo já tem os 50 vizinhos, então ordena os tempos deles e corta os 2,5% mais rápidos e os 2,5% mais lentos. O que sobra é a faixa.

**Resultado:** a faixa tem largura típica de **4,1 minutos** e conteve o tempo real em **90,8%** das vezes. O ideal seria 95%, então a faixa é um pouco estreita demais. Pela mesma razão do slide 13, casos extremos ficam fora dela.

**Por que isso importa:** para o passageiro, "chega entre 4 e 8 min" é mais honesto do que "chega em 6 min".

---

## Slide 15 · Quando o modelo erra

> A figura de importância das variáveis foi retirada (era do Random Forest). Este slide agora tem só o gráfico de erro por hora, e a fala precisa mudar.

**O gráfico** (06_erro_por_hora):
- **eixo X:** hora do dia (23/09);
- **eixo Y:** MAE naquela hora;
- **linhas:** média histórica, ônibus anterior, KNN sem contexto e KNN com contexto.

**Leitura:**
- O erro de todos sobe nos **picos (8h–9h e 17h–20h)**, quando o trânsito é mais variável.
- **É no pico que o KNN mais ganha:** às 8h, cerca de 100 s contra 127 s da média histórica. A média histórica só sabe o que é "normal" para aquela hora. O KNN olha também o ônibus anterior, então percebe que hoje está mais lento que o normal.
- Fora do pico, todos ficam próximos (≈ 40–60 s), porque o trânsito é previsível e qualquer método acerta.

**Fala sugerida:** "O erro é maior nos picos, e é justamente aí que o KNN mais ganha da média histórica, porque ele percebe pelo ônibus anterior que o dia está mais lento que o normal. Já o clima e o alagamento não melhoraram a previsão, e isso tem uma explicação."

---

## Slide 16 · Alagamento na Av. Santo Amaro

**O evento:** em 22/09, o CGE (Centro de Gerenciamento de Emergências da prefeitura) registrou um alagamento na Av. Santo Amaro, esquina com a Av. Roque Petroni Júnior, **das 6h28 às 10h20**, em cima do trajeto das linhas **607C-10 e 6450-10**.

**Gráfico da esquerda** (10_estudo_de_caso_alagamento):
- compara o tempo de viagem do dia 22 com o **normal**, que é a mediana dos outros dias no mesmo trecho e horário;
- **eixo Y:** quanto % acima do normal. 0 = dia normal, +20 = 20% mais lento;
- **linha vermelha:** trechos com alagamento. **Linha cinza:** os outros trechos das mesmas linhas;
- **faixa azul:** o período do alagamento;
- às 8h, os trechos alagados estavam **cerca de 20% mais lentos**, contra **cerca de 5%** no resto da linha. Depois que o alagamento acaba, a diferença some;
- os dados só começam por volta das 8h porque a coleta falhou no começo da manhã. Se perguntarem por que a linha começa tarde, é isso.

Isso mostra que **o alagamento tem efeito real e mensurável**, que é o argumento central do projeto.

**Gráfico da direita** (11_erro_durante_alagamento): treinando com os outros dias e prevendo o dia 22, compara o erro nas passagens sem e com alagamento.

| | Sem alagamento (10.660 passagens) | Com alagamento (258 passagens) |
|---|---|---|
| Média histórica | 74 s | 102 s (+38%) |
| KNN | 73 s | 95 s (+30%) |

- Durante o alagamento, os dois erram bem mais, e o KNN erra cerca de 30% a mais.
- O KNN sofre um pouco menos que a média histórica, porque o ônibus anterior "avisa" que o trecho está lento.

**Por que a flag de alagamento não ajudou:** os alagamentos do dia 21 caíram em horários em que a coleta estava parada. Por isso **nenhuma passagem do treino tinha flag = 1**: o modelo nunca viu um exemplo de alagamento para aprender o que ele causa. Com e sem a flag, o resultado foi idêntico.

---

## Slide 17 · Por que o contexto ainda não ajudou

1. **Semana só com garoa:** a chuva mais forte registrada foi de **4,5 mm/h**, que é chuva fraca. Sem chuva forte, não há efeito para aprender.
2. **Alagamentos todos num único dia:** e, como explicado no slide 16, nenhum entrou no treino.
3. **Apenas 5 dias de dados:** este é o ponto mais sutil. Com tão poucos dias, o padrão de chuva funciona como uma "impressão digital" do dia. Quando o modelo recebe a variável chuva, ele passa a buscar vizinhos **do mesmo dia** (que teve aquela chuva), em vez de aprender "chuva deixa o trânsito lento". Se aquele dia teve trânsito diferente por outro motivo, a previsão piora. O modelo **reconhece o dia, não o efeito**.
4. **Chuva por região:** para testar se o problema era medir a chuva num ponto só, a equipe usou a chuva de 5 regiões da cidade (a região mais próxima de cada trecho). O erro **piorou**, pelo mesmo motivo do item 3. Nesse experimento, com outra forma de validação (deixando um dia de fora):
   - sem clima: 68,2 s;
   - com chuva do centro: 71,3 s;
   - com chuva regional: 74,2 s;
   - nas horas com chuva, o efeito é maior: 69,3 → 76,7 → 105,0 s.

**A conclusão não é "clima não importa".** É: "com uma semana seca e 5 dias de dados, não dá para medir o efeito". Por isso o próximo passo é coletar várias semanas no período de chuvas.

---

## Slide 18 · Conclusão (os três)

- O KNN supera as referências simples: 13% menos erro que a média histórica, com o ganho concentrado nos picos.
- O alagamento tem efeito real (+20% no tempo dos trechos afetados) e faz todos os métodos errarem mais.
- O modelo ainda não consegue usar o clima, por falta de dados com chuva forte.
- Próximos passos:
  - coletar várias semanas no período chuvoso;
  - testar outros algoritmos (Random Forest, XGBoost, MLP, LSTM), que ficam para o próximo escopo;
  - usar as previsões para sugerir rotas alternativas.

---

## Perguntas que podem aparecer

- **"O que é KNN em uma frase?"** Prevê o tempo de um ônibus tirando a média do tempo das 50 situações mais parecidas do histórico.
- **"Por que KNN e não outro algoritmo?"** Porque é simples, fácil de explicar e dá o intervalo de incerteza de graça, a partir dos próprios vizinhos. Outros algoritmos estão previstos para a próxima etapa.
- **"Por que testar num dia só?"** Porque a coleta teve só 5 dias úteis aproveitáveis. Um dia inteiro (12 mil passagens) já dá uma boa estimativa, e a escolha do K usou validação cruzada nos outros dias.
- **"O modelo serve para prever alagamento?"** Ainda não. Ele mostra que o alagamento atrasa, mas não teve exemplos no treino para aprender esse efeito.
- **"O que é o MAPE de 13,6%?"** O erro médio em porcentagem do tempo do trecho: num trecho de 10 min, erra cerca de 1 min 20 s.
