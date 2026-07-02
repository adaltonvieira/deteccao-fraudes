import pandas as pd

# Carrega o dataset de transacoes de cartao de credito
df = pd.read_csv("data/creditcard.csv")

print("=== Formato do dataset ===")
print(f"Linhas: {df.shape[0]:,} | Colunas: {df.shape[1]}")

print("\n=== Primeiras linhas ===")
print(df.head())

print("\n=== Colunas ===")
print(list(df.columns))

print("\n=== Distribuicao da classe (0=normal, 1=fraude) ===")
contagem = df["Class"].value_counts()
print(contagem)

total = len(df)
fraudes = int(contagem.get(1, 0))
normais = int(contagem.get(0, 0))
print(f"\nNormais: {normais:,} ({normais/total*100:.3f}%)")
print(f"Fraudes: {fraudes:,} ({fraudes/total*100:.3f}%)")
print(f"\nProporcao: 1 fraude para cada {normais//fraudes} transacoes normais")

print("\n=== Estatisticas do valor (Amount) ===")
print(df["Amount"].describe())
