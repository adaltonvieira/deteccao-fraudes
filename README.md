# Deteccao de Fraudes em Transacoes de Cartao de Credito

Projeto de deteccao de anomalias (fraude) em transacoes financeiras, comparando uma abordagem estatistica simples (z-score) com um modelo de Machine Learning nao supervisionado (Isolation Forest). Inclui analise exploratoria, avaliacao com metricas adequadas a dados desbalanceados e um dashboard interativo.

## O problema

O dataset tem 284.807 transacoes, mas apenas 492 sao fraudes (0,173%) — 1 fraude a cada 577 transacoes. Esse desbalanceamento extremo torna a acuracia geral inutil como metrica (um modelo que dissesse "nada e fraude" teria 99,8% de acuracia e pegaria zero fraudes). Por isso o foco e recall e precision da classe rara.

## Metodos comparados

- Z-score (estatistico): soma dos afastamentos de cada transacao em relacao a media, em desvios-padrao.
- Isolation Forest (ML): modelo nao supervisionado que isola pontos anomalos.

## Principais resultados

- Ambos os metodos alcancam AUC ~0,95 (excelente; 0,5 seria aleatorio).
- Curiosamente, o z-score (AUC 0,952) superou levemente o Isolation Forest (AUC 0,945). Como as features V1..V28 ja passaram por PCA, o afastamento estatistico captura bem as anomalias — mostrando que nem sempre o modelo mais complexo e o melhor.
- Investigando apenas ~2% das transacoes (as mais suspeitas), encontra-se cerca de 70% das fraudes.
- Insight: varias fraudes tem valor R$ 0,00 ou R$ 0,01 — golpistas testam se o cartao esta ativo antes do golpe maior. O modelo detecta esse padrao.

## Estrutura

    deteccao-fraudes/
    ├── data/                # creditcard.csv (baixado a parte, ver abaixo)
    ├── outputs/             # graficos gerados
    ├── src/
    │   ├── explorar.py      # analise exploratoria
    │   ├── visualizar.py    # graficos do desbalanceamento e valores
    │   ├── modelo.py        # Isolation Forest + matriz de confusao
    │   ├── modelo2.py       # score de anomalia e analise por limiar
    │   ├── comparar.py      # Isolation Forest vs z-score
    │   ├── avaliar.py       # curvas de recall e ROC
    │   └── dashboard.py     # dashboard interativo (Streamlit)
    └── requirements.txt

## Como rodar

    git clone https://github.com/adaltonvieira/deteccao-fraudes.git
    cd deteccao-fraudes
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

Baixe o dataset (144 MB, nao incluido no repositorio):

    curl -L -o data/creditcard.csv "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"

Rode a analise e o dashboard:

    python src/comparar.py       # compara os dois metodos
    python src/avaliar.py        # gera os graficos
    streamlit run src/dashboard.py

## Tecnologias

Python, pandas, numpy, scikit-learn, matplotlib, Streamlit
