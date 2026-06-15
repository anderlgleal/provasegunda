"""
QUESTAO 1 - Heart Failure Clinical Records
https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records

Tarefa: Treinar um sistema inteligente (KMeans) que recebe os dados de um
paciente desconhecido e indica a qual grupo (cluster) ele pertence / e mais
similar.

Antes de executar:
1. Baixe o arquivo "heart_failure_clinical_records_dataset.csv" no link acima.
2. Coloque o arquivo na pasta ../dados/ (ou ajuste o caminho abaixo).
"""

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from pathlib import Path

# Caminho absoluto baseado na localizacao deste arquivo,
# para funcionar independente de onde o script e executado.
PASTA_BASE = Path(__file__).resolve().parent
PASTA_DADOS = PASTA_BASE.parent / "dados"

# ---------------------------------------------------------------
# 1. Carregar a base
# ---------------------------------------------------------------
CAMINHO_DADOS = PASTA_DADOS / "heart_failure_clinical_records_dataset.csv"
df = pd.read_csv(CAMINHO_DADOS)

# ---------------------------------------------------------------
# 2. Definir as features usadas no agrupamento
#    -> removemos DEATH_EVENT pois e o desfecho do paciente,
#       nao e algo conhecido para um paciente novo.
# ---------------------------------------------------------------
features = [
    "age", "anaemia", "creatinine_phosphokinase", "diabetes",
    "ejection_fraction", "high_blood_pressure", "platelets",
    "serum_creatinine", "serum_sodium", "sex", "smoking", "time"
]
X = df[features]

# ---------------------------------------------------------------
# 3. Pre-processamento: padronizar TUDO (numericas e binarias)
#    Isso evita que variaveis continuas (ex: platelets) dominem
#    a distancia, e da peso justo as variaveis binarias (0/1).
# ---------------------------------------------------------------
scaler = StandardScaler()

# ---------------------------------------------------------------
# 4. Metaestimador: KMeans dentro de um Pipeline
# ---------------------------------------------------------------
pipeline = Pipeline([
    ("scaler", scaler),
    ("kmeans", KMeans(n_clusters=3, random_state=42, n_init=10))
])

pipeline.fit(X)

print("Tamanho de cada grupo encontrado:")
print(pd.Series(pipeline.named_steps["kmeans"].labels_).value_counts())

# ---------------------------------------------------------------
# 5. Inferencia: paciente desconhecido (novo)
# ---------------------------------------------------------------
novo_paciente = pd.DataFrame([{
    "age": 65,
    "anaemia": 0,
    "creatinine_phosphokinase": 250,
    "diabetes": 1,
    "ejection_fraction": 35,
    "high_blood_pressure": 1,
    "platelets": 260000,
    "serum_creatinine": 1.1,
    "serum_sodium": 137,
    "sex": 1,
    "smoking": 0,
    "time": 120
}])[features]

grupo = pipeline.predict(novo_paciente)
print(f"\nO paciente desconhecido pertence ao grupo: {grupo[0]}")
