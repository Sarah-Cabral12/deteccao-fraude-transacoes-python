# Deteção de Anomalias em Transações de Cartão de Crédito com Python

Projeto de portfólio para deteção de fraude em transações financeiras utilizando o conjunto de dados público `creditcard.csv`, com foco em desbalanceamento severo de classes, seleção de métricas adequadas, ajuste de limiar de decisão e explicabilidade com SHAP.

## 1. O Problema e Por Que o Desbalanceamento Muda a Avaliação

No conjunto de dados analisado, as transações são fortemente desbalanceadas (cerca de 99,83% normais e 0,17% fraudulentas). Em cenários assim, a acurácia engana: um modelo trivial que preveja sempre `0` (não fraude) atinge cerca de 99,8% de acurácia sem detetar qualquer fraude.

A avaliação concentra-se na classe `1` (fraude):
* Recall (revocação): proporção de fraudes reais identificadas.
* Precision (precisão): proporção das transações marcadas como fraude que são de facto fraudulentas.
* F1-score: média harmónica entre *precision* e *recall*.
* Curvas ROC-AUC e PR-AUC: a curva *Precision-Recall* (PR-AUC) é especialmente informativa quando a classe positiva é rara.

## 2. Preparação dos Dados e Pipeline

* Carregamento direto do dataset com `pandas.read_csv(url)`.
* Criação da variável `Amount_log = np.log1p(Amount)`.
* Divisão estratificada (`stratify=y`) entre treino e teste.
* Padronização numérica com `StandardScaler` encapsulada em `Pipeline` e `ColumnTransformer`.

## 3. Comparação Entre Modelos

| Modelo | Limiar | Precision (classe 1) | Recall (classe 1) | F1-score (classe 1) | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Regressão Logística (`class_weight="balanced"`) | 0,30 | 0,0272 | 0,9184 | 0,0528 | 0,97 | 0,72 |
| Random Forest (`class_weight="balanced"`) | 0,30 | 0,6746 | 0,8673 | 0,7589 | 0,96 | 0,83 |

## 4. Limiar de Decisão e Explicabilidade (SHAP)

* Escolha do limiar: `0,30` prioriza a captura de fraudes (alto *recall*), assumindo mais alertas para revisão manual.
* Leitura do SHAP: variáveis como `V12`, `V14`, `V4`, `V10`, `V3` e `V11` lideraram o impacto nas decisões, com contribuição complementar de `Amount_log` e `Amount`.

## 5. O Que Mudei em Relação ao Exemplo da Aula

* Encapsulamento do pré-processamento e do classificador em `Pipeline` com `ColumnTransformer`.
* Comparação explícita entre Regressão Logística e Random Forest com foco em PR-AUC e ajuste de limiar.
* Configuração otimizada para o Google Colab (`n_estimators=50`, `max_depth=12` e amostra reduzida no SHAP).

## 6. Estrutura do Repositório

```text
.
├── README.md
└── deteccao_fraude_transacoes_python.ipynb
