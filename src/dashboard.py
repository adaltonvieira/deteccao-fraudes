import sys
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

st.set_page_config(page_title="Deteccao de Fraudes", layout="wide")
st.title("Deteccao de Fraudes em Transacoes")
st.caption("Isolation Forest + Z-score no dataset de cartao de credito")

CSV = Path(__file__).resolve().parent.parent / "data" / "creditcard.csv"


@st.cache_data
def carregar():
    return pd.read_csv(CSV)


@st.cache_resource
def treinar(df):
    X = df.drop(columns=["Class"])
    y = df["Class"].values
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    iso = IsolationForest(n_estimators=100, contamination=y.mean(),
                          random_state=42, n_jobs=-1)
    iso.fit(Xs)
    score_iso = -iso.score_samples(Xs)
    score_z = np.abs(Xs).sum(axis=1)
    return score_iso, score_z, y


df = carregar()
score_iso, score_z, y = treinar(df)
total_fraudes = int(y.sum())

# Metricas gerais no topo
c1, c2, c3, c4 = st.columns(4)
c1.metric("Transacoes", f"{len(df):,}")
c2.metric("Fraudes reais", f"{total_fraudes}")
c3.metric("AUC Isolation Forest", f"{roc_auc_score(y, score_iso):.3f}")
c4.metric("AUC Z-score", f"{roc_auc_score(y, score_z):.3f}")

st.divider()

# Controles
metodo = st.radio("Metodo de deteccao", ["Z-score (estatistico)", "Isolation Forest (ML)"],
                  horizontal=True)
score = score_z if metodo.startswith("Z-score") else score_iso

n = st.slider("Quantas transacoes mais suspeitas investigar?",
              min_value=100, max_value=10000, value=500, step=100)

# Ranking das mais suspeitas
tabela = df.copy()
tabela["score_anomalia"] = score
tabela = tabela.sort_values("score_anomalia", ascending=False).head(n)

fraudes_pegas = int(tabela["Class"].sum())
recall = fraudes_pegas / total_fraudes
precision = fraudes_pegas / n

m1, m2, m3 = st.columns(3)
m1.metric("Fraudes encontradas", f"{fraudes_pegas} de {total_fraudes}")
m2.metric("Recall", f"{recall:.1%}")
m3.metric("Precision", f"{precision:.1%}")

st.caption(f"Investigando as {n:,} transacoes mais suspeitas "
           f"({n/len(df)*100:.1f}% do total), o metodo encontra {recall:.1%} das fraudes.")

st.subheader("Transacoes mais suspeitas")
mostrar = tabela[["Time", "Amount", "score_anomalia", "Class"]].copy()
mostrar = mostrar.rename(columns={"Class": "e_fraude"})
st.dataframe(mostrar, width="stretch", height=400)
