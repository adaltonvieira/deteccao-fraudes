import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

print("Carregando dados...")
df = pd.read_csv("data/creditcard.csv")

# X = features (tudo menos o rotulo). y = rotulo verdadeiro (so para AVALIAR depois).
X = df.drop(columns=["Class"])
y = df["Class"]

# Padroniza as escalas: Time e Amount tem valores bem maiores que V1..V28.
# StandardScaler deixa tudo na mesma escala (media 0, desvio 1).
print("Padronizando as escalas...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Proporcao de fraude no dataset (~0.0017). Passamos como 'contamination'
# para o modelo saber, aproximadamente, quantas anomalias esperar.
taxa_fraude = y.mean()
print(f"Taxa de fraude informada ao modelo (contamination): {taxa_fraude:.5f}")

print("Treinando Isolation Forest... (pode levar ~1 min)")
modelo = IsolationForest(
    n_estimators=100,      # numero de arvores
    contamination=taxa_fraude,
    random_state=42,
    n_jobs=-1,             # usa todos os nucleos do processador
)
modelo.fit(X_scaled)

# O modelo devolve -1 para anomalia e 1 para normal.
# Convertendo para o nosso padrao: 1 = fraude, 0 = normal.
pred = modelo.predict(X_scaled)
pred_fraude = pd.Series(pred).map({1: 0, -1: 1})

print("\n=== Matriz de confusao ===")
print("            Prev:Normal  Prev:Fraude")
cm = confusion_matrix(y, pred_fraude)
print(f"Real:Normal   {cm[0][0]:>10,}  {cm[0][1]:>10,}")
print(f"Real:Fraude   {cm[1][0]:>10,}  {cm[1][1]:>10,}")

print("\n=== Relatorio de classificacao ===")
print(classification_report(y, pred_fraude, target_names=["Normal", "Fraude"], digits=4))
