import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, auc

print("Carregando e preparando...")
df = pd.read_csv("data/creditcard.csv")
X = df.drop(columns=["Class"])
y = df["Class"].values
total_fraudes = int(y.sum())

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

iso = IsolationForest(n_estimators=100, contamination=y.mean(),
                      random_state=42, n_jobs=-1)
iso.fit(X_scaled)
score_iso = -iso.score_samples(X_scaled)
score_z = np.abs(X_scaled).sum(axis=1)

# ---- Grafico 1: curva "fraudes encontradas vs transacoes revisadas" ----
def curva_recall(score):
    ordem = np.argsort(-score)
    fraudes_acum = np.cumsum(y[ordem])
    return fraudes_acum / total_fraudes

n = len(y)
eixo_x = np.arange(1, n + 1) / n * 100  # % de transacoes revisadas
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(eixo_x, curva_recall(score_iso) * 100, label="Isolation Forest (ML)", color="#4C72B0")
ax.plot(eixo_x, curva_recall(score_z) * 100, label="Z-score (estatistico)", color="#C44E52")
ax.plot([0, 100], [0, 100], "--", color="gray", label="Aleatorio")
ax.set_xlim(0, 10)  # foca nos primeiros 10% (onde importa)
ax.set_xlabel("% das transacoes revisadas (mais suspeitas primeiro)")
ax.set_ylabel("% das fraudes encontradas (recall)")
ax.set_title("Fraudes encontradas vs esforco de revisao")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/3_curva_recall.png", dpi=120)
plt.close()
print("Salvo: outputs/3_curva_recall.png")

# ---- Grafico 2: curva ROC dos dois metodos ----
fig, ax = plt.subplots(figsize=(8, 7))
for nome, score, cor in [("Isolation Forest", score_iso, "#4C72B0"),
                         ("Z-score", score_z, "#C44E52")]:
    fpr, tpr, _ = roc_curve(y, score)
    ax.plot(fpr, tpr, label=f"{nome} (AUC={auc(fpr, tpr):.3f})", color=cor)
ax.plot([0, 1], [0, 1], "--", color="gray", label="Aleatorio (AUC=0.5)")
ax.set_xlabel("Taxa de falsos positivos")
ax.set_ylabel("Taxa de verdadeiros positivos")
ax.set_title("Curva ROC — comparacao dos metodos")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/4_roc.png", dpi=120)
plt.close()
print("Salvo: outputs/4_roc.png")
