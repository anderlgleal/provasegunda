"""
QUESTAO 2 - Wine Quality - Treinamento, avaliacao e inferencia
https://archive.ics.uci.edu/dataset/186/wine+quality

Pre-requisito: execute primeiro 'montar_base_unificada.py' para gerar
../dados/wine_full.csv

Avalia 4 metaestimadores classificadores:
    - Regressao Logistica
    - Arvore de Decisao
    - Random Forest
    - SVM
Seleciona o melhor por acuracia e demonstra:
    a) o pipeline de pre-processamento + treino
    b) acuracia global, matriz de confusao (acuracia por classe) e f1-score
    c) inferencia com um vinho desconhecido
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from pathlib import Path

# Caminho absoluto baseado na localizacao deste arquivo,
# para funcionar independente de onde o script e executado.
PASTA_BASE = Path(__file__).resolve().parent
PASTA_DADOS = PASTA_BASE.parent / "dados"

# ---------------------------------------------------------------
# 0. Carregar a base unificada (gerada por montar_base_unificada.py)
# ---------------------------------------------------------------
df = pd.read_csv(PASTA_DADOS / "wine_full.csv")

# ---------------------------------------------------------------
# 1. Separar features (X) e alvo (y)
# ---------------------------------------------------------------
X = df.drop(columns=["quality"])
y = df["quality"]

# ---------------------------------------------------------------
# 2. Separar treino e teste (estratificado para preservar a proporcao
#    das classes - importante pois a base e desbalanceada)
# ---------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------------------------------------------------------
# 3. Pre-processamento: padronizar as features numericas
#    (importante principalmente para Regressao Logistica e SVM)
# ---------------------------------------------------------------
scaler = StandardScaler()

# ---------------------------------------------------------------
# 4. (a) Pipelines de cada metaestimador
# ---------------------------------------------------------------
modelos = {
    "Regressao Logistica": Pipeline([
        ("scaler", scaler),
        ("clf", LogisticRegression(max_iter=2000, random_state=42))
    ]),
    "Arvore de Decisao": Pipeline([
        ("scaler", scaler),
        ("clf", DecisionTreeClassifier(random_state=42))
    ]),
    "Random Forest": Pipeline([
        ("scaler", scaler),
        ("clf", RandomForestClassifier(n_estimators=200, random_state=42))
    ]),
    "SVM": Pipeline([
        ("scaler", scaler),
        ("clf", SVC(random_state=42))
    ])
}

# ---------------------------------------------------------------
# 5. (b) Treinamento e avaliacao de cada modelo
# ---------------------------------------------------------------
resultados = {}

for nome, pipeline in modelos.items():
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    resultados[nome] = acc

    print(f"\n===== {nome} =====")
    print(f"Acuracia global: {acc:.3f}")
    print("\nMatriz de confusao (linhas = real, colunas = previsto):")
    print(confusion_matrix(y_test, y_pred))
    print("\nRelatorio de classificacao (precision/recall/f1-score por classe):")
    print(classification_report(y_test, y_pred, zero_division=0))

print("\n===== Resumo final de acuracia =====")
for nome, acc in resultados.items():
    print(f"{nome:25s}: {acc:.3f}")

melhor_modelo_nome = max(resultados, key=resultados.get)
melhor_modelo = modelos[melhor_modelo_nome]
print(f"\nMelhor modelo: {melhor_modelo_nome}")

# ---------------------------------------------------------------
# (c) Justificativa do modelo escolhido para implantacao:
#
# O Random Forest costuma ser o mais indicado para producao porque:
#  - geralmente apresenta a maior acuracia global e f1-scores
#    mais equilibrados entre as classes (importante pois a base
#    e desbalanceada nas notas extremas de qualidade);
#  - e robusto a outliers e ruido por ser um ensemble de arvores;
#  - nao depende criticamente de escalonamento dos dados, sendo
#    mais tolerante a variacoes futuras na entrada;
#  - exige menos ajuste fino de hiperparametros que o SVM, reduzindo
#    o custo de manutencao/retreinamento.
# ---------------------------------------------------------------

# ---------------------------------------------------------------
# 6. Modulo de inferencia: demonstracao do modelo em funcionamento
# ---------------------------------------------------------------
def prever_qualidade(vinho_dict, modelo=melhor_modelo, colunas=X.columns):
    """
    Recebe um dicionario com as mesmas colunas usadas no treino
    (todas as features fisico-quimicas + wine_type) e retorna a
    qualidade prevista pelo modelo.
    """
    entrada = pd.DataFrame([vinho_dict])[colunas]
    pred = modelo.predict(entrada)
    return int(pred[0])


# Exemplo de uso: um vinho branco "desconhecido"
vinho_novo = {
    "fixed acidity": 7.0,
    "volatile acidity": 0.27,
    "citric acid": 0.36,
    "residual sugar": 20.7,
    "chlorides": 0.045,
    "free sulfur dioxide": 45.0,
    "total sulfur dioxide": 170.0,
    "density": 1.0010,
    "pH": 3.0,
    "sulphates": 0.45,
    "alcohol": 8.8,
    "wine_type": 1  # branco
}

qualidade_prevista = prever_qualidade(vinho_novo)
print(f"\nQualidade prevista para o vinho informado: {qualidade_prevista}")
