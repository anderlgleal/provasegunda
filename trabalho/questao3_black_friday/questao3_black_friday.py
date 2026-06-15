"""
QUESTAO 3 - Black Friday Sales Dataset
https://www.kaggle.com/datasets/noopurbhatt/retail-black-friday-sales-dataset

Tarefa: a partir das CIRCUNSTANCIAS de uma venda (dados do cliente, do
contexto da compra, etc.), o sistema indica:
    1) qual e a categoria do produto (product_category)
    2) qual e a forma de pagamento mais provavel (payment_method)
    3) qual e a faixa etaria mais provavel do comprador (age_group)

Para cada uma das 3 indicacoes, o sistema mostra:
    a) o pipeline (pre-processamento + treino)
    b) acuracia global, matriz de confusao (acuracia por classe),
       sensibilidade, especificidade e f1-score
    c) a inferencia, com o grau de certeza (probabilidade da classe
       prevista, vinda do predict_proba)

Antes de executar:
1. Baixe o CSV do dataset no link acima.
2. Coloque o arquivo na pasta ../dados/ e ajuste o nome em
   NOME_ARQUIVO, se necessario.

OBSERVACAO IMPORTANTE:
Como os nomes exatos das colunas podem variar um pouco de uma versao
para outra do dataset, este script faz uma normalizacao automatica dos
nomes de coluna (tudo em minusculas, espacos trocados por "_"). Se os
nomes dos alvos abaixo (TARGET_*) nao baterem com os nomes reais do seu
CSV, o script imprime a lista de colunas disponiveis para voce ajustar.
"""

import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# =================================================================
# 0. CONFIGURACAO - ajuste aqui se necessario
# =================================================================
PASTA_BASE = Path(__file__).resolve().parent
PASTA_DADOS = PASTA_BASE.parent / "dados"
NOME_ARQUIVO = "retail_black_friday_sales_100k.csv"

# Nomes (ja normalizados: minusculas, "_" no lugar de espaco) das colunas-alvo
TARGET_PRODUTO = "product_category"
TARGET_PAGAMENTO = "payment_method"
TARGET_FAIXA_ETARIA = "age_group"

# Colunas de identificacao que NAO devem entrar como feature
# (alta cardinalidade / nao representam "circunstancia" da venda)
COLUNAS_ID = ["transaction_id", "customer_id", "product_id"]


# =================================================================
# 1. Carregar e normalizar os dados
# =================================================================
df = pd.read_csv(PASTA_DADOS / NOME_ARQUIVO)

# Normaliza nomes das colunas: minusculas e espacos -> "_"
df.columns = (
    df.columns.str.strip()
              .str.lower()
              .str.replace(" ", "_")
              .str.replace("-", "_")
)

print("Colunas disponiveis no dataset apos normalizacao:")
print(list(df.columns))

ALVOS = {
    "Categoria do produto (product_category)": TARGET_PRODUTO,
    "Forma de pagamento (payment_method)": TARGET_PAGAMENTO,
    "Faixa etaria (age_group)": TARGET_FAIXA_ETARIA,
}

for nome_amigavel, coluna in ALVOS.items():
    if coluna not in df.columns:
        raise ValueError(
            f"A coluna alvo '{coluna}' ({nome_amigavel}) nao foi encontrada.\n"
            f"Ajuste a constante correspondente no topo do script para um "
            f"dos nomes acima."
        )

# Remover linhas com valores ausentes nos alvos (nao podemos treinar sem rotulo)
df = df.dropna(subset=list(ALVOS.values())).reset_index(drop=True)


# =================================================================
# 2. Funcoes auxiliares
# =================================================================
def montar_pipeline(X):
    """
    (a) Monta o pipeline de pre-processamento + classificador.

    - Colunas numericas: StandardScaler
    - Colunas categoricas: OneHotEncoder (uma coluna binaria por categoria)
    - Classificador: RandomForestClassifier
      (escolhido por lidar bem com features mistas (numericas + categoricas
       apos encoding), ser robusto a outliers e fornecer predict_proba,
       necessario para o "grau de certeza" pedido na questao)
    """
    colunas_numericas = X.select_dtypes(include=np.number).columns.tolist()
    colunas_categoricas = [c for c in X.columns if c not in colunas_numericas]

    pre_processador = ColumnTransformer(transformers=[
        ("num", StandardScaler(), colunas_numericas),
        ("cat", OneHotEncoder(handle_unknown="ignore"), colunas_categoricas),
    ])

    pipeline = Pipeline([
        ("pre", pre_processador),
        ("clf", RandomForestClassifier(
            n_estimators=100, max_depth=20, n_jobs=1, random_state=42
        ))
    ])

    return pipeline


def sensibilidade_especificidade(matriz, classes):
    """
    Calcula, para cada classe (estrategia one-vs-rest):
      - Sensibilidade (Recall)   = TP / (TP + FN)
      - Especificidade           = TN / (TN + FP)
    a partir da matriz de confusao multiclasse.
    """
    total = matriz.sum()
    linhas = []
    for i, classe in enumerate(classes):
        TP = matriz[i, i]
        FN = matriz[i, :].sum() - TP
        FP = matriz[:, i].sum() - TP
        TN = total - TP - FN - FP

        sensib = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        especif = TN / (TN + FP) if (TN + FP) > 0 else 0.0

        linhas.append({
            "classe": classe,
            "sensibilidade": round(sensib, 3),
            "especificidade": round(especif, 3),
        })
    return pd.DataFrame(linhas)


def treinar_e_avaliar(df, coluna_alvo, nome_amigavel):
    """
    Treina e avalia um classificador para a coluna_alvo informada.
    Retorna o pipeline treinado e a lista de colunas de feature usadas
    (necessario para a inferencia).
    """
    print("\n" + "=" * 70)
    print(f"MODELO: {nome_amigavel}")
    print("=" * 70)

    # ---------------------------------------------------------------
    # (a) Features = todas as colunas, exceto IDs e a propria coluna alvo
    #     (as demais colunas, incluindo os outros dois alvos, representam
    #      a "circunstancia" da venda)
    # ---------------------------------------------------------------
    colunas_excluidas = [c for c in COLUNAS_ID if c in df.columns] + [coluna_alvo]
    colunas_features = [c for c in df.columns if c not in colunas_excluidas]

    X = df[colunas_features]
    y = df[coluna_alvo]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = montar_pipeline(X)
    pipeline.fit(X_train, y_train)

    # ---------------------------------------------------------------
    # (b) Metricas: acuracia global, matriz de confusao, sensibilidade,
    #     especificidade e f1-score
    # ---------------------------------------------------------------
    y_pred = pipeline.predict(X_test)
    classes = pipeline.named_steps["clf"].classes_

    acc = accuracy_score(y_test, y_pred)
    print(f"\nAcuracia global: {acc:.3f}")

    matriz = confusion_matrix(y_test, y_pred, labels=classes)
    print("\nMatriz de confusao (linhas = real, colunas = previsto):")
    print(pd.DataFrame(matriz, index=classes, columns=classes))

    print("\nSensibilidade e especificidade por classe:")
    print(sensibilidade_especificidade(matriz, classes).to_string(index=False))

    print("\nRelatorio de classificacao (precision / recall / f1-score por classe):")
    print(classification_report(y_test, y_pred, labels=classes, zero_division=0))

    return pipeline, colunas_features


# =================================================================
# 3. Treinar os 3 modelos
# =================================================================
modelo_produto, features_produto = treinar_e_avaliar(
    df, TARGET_PRODUTO, "Categoria do produto (product_category)"
)
modelo_pagamento, features_pagamento = treinar_e_avaliar(
    df, TARGET_PAGAMENTO, "Forma de pagamento (payment_method)"
)
modelo_faixa_etaria, features_faixa_etaria = treinar_e_avaliar(
    df, TARGET_FAIXA_ETARIA, "Faixa etaria (age_group)"
)


# =================================================================
# 4. (c) Modulo de inferencia - sistema inteligente em funcionamento
# =================================================================
def prever_com_certeza(modelo, colunas_features, circunstancia):
    """
    Recebe um dicionario com os dados da "circunstancia" da venda,
    monta o DataFrame na ordem correta de colunas e retorna:
        (classe_prevista, grau_de_certeza)
    onde grau_de_certeza = probabilidade da classe prevista
    (vinda do predict_proba do RandomForest).
    """
    entrada = pd.DataFrame([circunstancia])

    # Garante que todas as colunas esperadas existam (preenche com NaN se faltar)
    for col in colunas_features:
        if col not in entrada.columns:
            entrada[col] = np.nan
    entrada = entrada[colunas_features]

    classe_prevista = modelo.predict(entrada)[0]
    probabilidades = modelo.predict_proba(entrada)[0]
    classes = modelo.named_steps["clf"].classes_
    grau_certeza = probabilidades[list(classes).index(classe_prevista)]

    return classe_prevista, grau_certeza


# ---------------------------------------------------------------
# Exemplo de uso: uma "circunstancia" de venda desconhecida.
# Inclui todas as colunas relevantes (inclusive os demais alvos),
# pois cada modelo usa os outros dois alvos como parte da
# "circunstancia" da venda.
# ---------------------------------------------------------------
circunstancia_exemplo = {
    "age_group": "26-35",
    "gender": "Male",
    "city": "San Francisco",
    "customer_segment": "Loyal",
    "product_category": "Footwear",
    "original_price": 153.73,
    "discount_pct": 35,
    "final_price": 99.92,
    "quantity": 1,
    "purchase_amount": 99.92,
    "payment_method": "Credit Card",
    "purchase_date": "2025-12-01",
    "purchase_hour": 0,
    "is_weekend": 0,
    "is_black_friday": 0,
}

print("\n" + "=" * 70)
print("DEMONSTRACAO DE INFERENCIA - circunstancia de venda desconhecida")
print("=" * 70)
print(circunstancia_exemplo)

categoria_prevista, certeza_categoria = prever_com_certeza(
    modelo_produto, features_produto, circunstancia_exemplo
)
print(f"\nCategoria do produto prevista : {categoria_prevista} "
      f"(grau de certeza: {certeza_categoria:.1%})")

pagamento_previsto, certeza_pagamento = prever_com_certeza(
    modelo_pagamento, features_pagamento, circunstancia_exemplo
)
print(f"Forma de pagamento prevista   : {pagamento_previsto} "
      f"(grau de certeza: {certeza_pagamento:.1%})")

faixa_etaria_prevista, certeza_faixa = prever_com_certeza(
    modelo_faixa_etaria, features_faixa_etaria, circunstancia_exemplo
)
print(f"Faixa etaria prevista          : {faixa_etaria_prevista} "
      f"(grau de certeza: {certeza_faixa:.1%})")
