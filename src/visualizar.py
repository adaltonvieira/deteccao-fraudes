import pandas as pd
import matplotlib
matplotlib.use("Agg")  # gera imagem sem precisar de tela
import matplotlib.pyplot as plt

df = pd.read_csv("data/creditcard.csv")

# ---- Grafico 1: desbalanceamento das classes ----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

contagem = df["Class"].value_counts().sort_index()
ax1.bar(["Normal (0)", "Fraude (1)"], contagem.values, color=["#4C72B0", "#C44E52"])
ax1.set_title("Contagem por classe (escala normal)")
ax1.set_ylabel("Numero de transacoes")
# anota os valores em cima das barras
for i, v in enumerate(contagem.values):
    ax1.text(i, v, f"{v:,}", ha="center", va="bottom")

# mesmo grafico em escala log, senao a barra de fraude "some"
ax2.bar(["Normal (0)", "Fraude (1)"], contagem.values, color=["#4C72B0", "#C44E52"])
ax2.set_yscale("log")
ax2.set_title("Contagem por classe (escala log)")
ax2.set_ylabel("Numero de transacoes (log)")

plt.tight_layout()
plt.savefig("outputs/1_desbalanceamento.png", dpi=120)
plt.close()
print("Salvo: outputs/1_desbalanceamento.png")

# ---- Grafico 2: distribuicao do valor (Amount), normal vs fraude ----
fig, ax = plt.subplots(figsize=(10, 5))
# limita a R$ 500 para o histograma ficar legivel (a maioria e valor baixo)
normais = df[df["Class"] == 0]["Amount"].clip(upper=500)
fraudes = df[df["Class"] == 1]["Amount"].clip(upper=500)
ax.hist(normais, bins=50, alpha=0.5, label="Normal", color="#4C72B0", density=True)
ax.hist(fraudes, bins=50, alpha=0.6, label="Fraude", color="#C44E52", density=True)
ax.set_title("Distribuicao do valor da transacao (ate R$ 500)")
ax.set_xlabel("Valor (Amount)")
ax.set_ylabel("Densidade")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/2_valores.png", dpi=120)
plt.close()
print("Salvo: outputs/2_valores.png")
