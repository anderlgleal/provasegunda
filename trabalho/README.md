# Trabalho - Sistemas Inteligentes

## Estrutura de pastas

```
trabalho/
├── questao1_heart_failure/
│   └── questao1_heart_failure.py
├── questao2_wine_quality/
│   ├── montar_base_unificada.py
│   └── treinar_e_avaliar.py
├── questao3_black_friday/
│   └── questao3_black_friday.py
└── dados/
    └── (coloque aqui os arquivos CSV baixados do UCI/Kaggle)
```

## Passo a passo

### Questão 1 - Heart Failure
1. Baixe `heart_failure_clinical_records_dataset.csv` em:
   https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records
2. Salve o arquivo dentro da pasta `dados/`.
3. Execute:
   ```
   cd questao1_heart_failure
   python questao1_heart_failure.py
   ```

### Questão 2 - Wine Quality
1. Baixe `winequality-red.csv` e `winequality-white.csv` em:
   https://archive.ics.uci.edu/dataset/186/wine+quality
2. Salve os dois arquivos dentro da pasta `dados/`.
3. Execute primeiro o script que une as duas bases:
   ```
   cd questao2_wine_quality
   python montar_base_unificada.py
   ```
   Isso vai gerar `dados/wine_full.csv`.
4. Depois execute o treinamento e avaliação:
   ```
   python treinar_e_avaliar.py
   ```

## Requisitos
```
pip install pandas scikit-learn
```

### Questão 3 - Black Friday Sales
1. Baixe o CSV em:
   https://www.kaggle.com/datasets/noopurbhatt/retail-black-friday-sales-dataset
   (é necessário ter uma conta gratuita no Kaggle).
2. Salve o arquivo dentro da pasta `dados/`.
3. Abra `questao3_black_friday/questao3_black_friday.py` e ajuste, se necessário,
   a constante `NOME_ARQUIVO` para o nome exato do arquivo baixado.
4. Rode o script uma vez. Ele imprime a lista de colunas do dataset (já
   normalizadas em minúsculas). Confira se as constantes `TARGET_PRODUTO`,
   `TARGET_PAGAMENTO` e `TARGET_FAIXA_ETARIA` (no topo do script) batem
   com os nomes reais. Ajuste se necessário e rode de novo.
5. Ajuste também o dicionário `circunstancia_exemplo` (final do script)
   com valores correspondentes às colunas reais do seu dataset, para
   testar a inferência.
6. Execute:
   ```
   cd questao3_black_friday
   python questao3_black_friday.py
   ```
