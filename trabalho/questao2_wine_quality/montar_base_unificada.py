"""
QUESTAO 2 - Wine Quality - Montagem da base unificada
https://archive.ics.uci.edu/dataset/186/wine+quality

Une os arquivos de vinho tinto e vinho branco em um unico CSV,
adicionando a coluna 'wine_type' (0 = tinto, 1 = branco).

Antes de executar:
1. Baixe "winequality-red.csv" e "winequality-white.csv" no link acima.
2. Coloque os dois arquivos na pasta ../dados/.
3. Execute este script primeiro -> ele gera ../dados/wine_full.csv,
   usado pelo script de treinamento.
"""

import pandas as pd
from pathlib import Path

# Caminho absoluto baseado na localizacao deste arquivo,
# para funcionar independente de onde o script e executado.
PASTA_BASE = Path(__file__).resolve().parent
PASTA_DADOS = PASTA_BASE.parent / "dados"

CAMINHO_RED = PASTA_DADOS / "winequality-red.csv"
CAMINHO_WHITE = PASTA_DADOS / "winequality-white.csv"
CAMINHO_SAIDA = PASTA_DADOS / "wine_full.csv"

# 1. Carregar os dois arquivos (separador ';')
red = pd.read_csv(CAMINHO_RED, sep=";")
white = pd.read_csv(CAMINHO_WHITE, sep=";")

# 2. Marcar a origem de cada vinho (informacao util, nao usada como alvo)
red["wine_type"] = 0     # 0 = tinto
white["wine_type"] = 1   # 1 = branco

# 3. Unir tudo em um unico dataset
df = pd.concat([red, white], axis=0, ignore_index=True)

print("Formato final da base:", df.shape)
print("\nDistribuicao da coluna 'quality':")
print(df["quality"].value_counts().sort_index())

# 4. Salvar a base unificada
df.to_csv(CAMINHO_SAIDA, index=False)
print(f"\nArquivo unificado salvo em: {CAMINHO_SAIDA}")
