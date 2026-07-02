import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

print("Carregando dados...")
df = pd.read_csv("data/creditcard.csv")
X = df.drop(columns=["Class"])
y = df["Class"].values
total_fraudes = int(y.sum())

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---- Metodo 1: Isolation Forest (ML) ----
print("Treinando Isolation Forest...")
iso = IsolationForest(n_estimators=100, contamination=y.mean(),
                      random_state=42, n_jobs=-1)
iso.fit(X_scaled)
score_iso = -iso.score_samples(X_scaled)

# ---- Metodo 2: Z-score estatistico ----
# Ideia: para cada transacao, medir o quanto ela se afasta da media
# em TODAS as features (em desvios-padrao). Somamos os afastamentos.
# Transacao muito "fora da curva" em varias features = score alto.
print("Calculando score estatistico (z-score)...")
score_zscore = np.abs(X_scaled).sum(axis=1)  # X_scaled ja esta em z-score

def avaliar(nome, score):
    resultado = pd.DataFrame({"score": score, "fraude_real": y})
    resultado = resultado.sort_values("score", ascending=False).reset_index(drop=True)
    print(f"\n=== {nome} ===")
    print(f"{'Top N':>8}  {'Fraudes':>8}  {'Recall':>8}  {'Precision':>10}")
    for n in [100, 300, 500, 1000, 5000]:
        topo = resultado.head(n)
        pegas = int(topo["fraude_real"].sum())
        print(f"{n:>8,}  {pegas:>8}  {pegas/total_fraudes:>7.1%}  {pegas/n:>9.1%}")

avaliar("Isolation Forest (ML)", score_iso)
avaliar("Z-score (estatistico)", score_zscore)
