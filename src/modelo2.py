import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

print("Carregando dados...")
df = pd.read_csv("data/creditcard.csv")
X = df.drop(columns=["Class"])
y = df["Class"].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Treinando Isolation Forest...")
modelo = IsolationForest(n_estimators=100, contamination=y.mean(),
                         random_state=42, n_jobs=-1)
modelo.fit(X_scaled)

# score_samples: quanto MENOR, mais anomala e a transacao.
# Invertemos o sinal para "score de anomalia": quanto MAIOR, mais suspeita.
score_anomalia = -modelo.score_samples(X_scaled)

# Junta score + rotulo real, ordena do mais suspeito para o menos
resultado = pd.DataFrame({"score": score_anomalia, "fraude_real": y})
resultado = resultado.sort_values("score", ascending=False).reset_index(drop=True)

total_fraudes = int(y.sum())
print(f"\nTotal de fraudes reais no dataset: {total_fraudes}")
print("\n=== Se investigassemos apenas as N transacoes mais suspeitas ===")
print(f"{'Top N':>8}  {'Fraudes pegas':>14}  {'Recall':>8}  {'Precision':>10}")
for n in [100, 200, 300, 500, 1000, 2000, 5000]:
    topo = resultado.head(n)
    fraudes_pegas = int(topo["fraude_real"].sum())
    recall = fraudes_pegas / total_fraudes
    precision = fraudes_pegas / n
    print(f"{n:>8,}  {fraudes_pegas:>14}  {recall:>7.1%}  {precision:>9.1%}")
