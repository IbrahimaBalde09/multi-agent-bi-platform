import streamlit as st
import pandas as pd
import plotly.express as px

from agents.sql_agent import run_sql
from agents.kpi_agent import calculate_kpis
from agents.report_agent import generate_report

st.set_page_config(page_title="Multi-Agent BI Platform", layout="wide")

st.title("Multi-Agent Business Intelligence Platform")

df = pd.read_csv("data/sales.csv")

st.subheader("Données de ventes")
st.dataframe(df)

st.subheader("KPIs")

kpis = calculate_kpis()

col1, col2, col3, col4 = st.columns(4)

col1.metric("CA total", f"{kpis['total_revenue']} €")
col2.metric("Quantité vendue", kpis["total_quantity"])
col3.metric("Meilleur produit", kpis["best_product"])
col4.metric("Meilleure région", kpis["best_region"])

st.subheader("Chiffre d'affaires par région")

revenue_by_region = df.groupby("region")["revenue"].sum().reset_index()
fig = px.bar(revenue_by_region, x="region", y="revenue")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Requête SQL personnalisée")

query = st.text_area(
    "Écris une requête SQL sur la table sales",
    "SELECT region, SUM(revenue) AS total_revenue FROM sales GROUP BY region"
)

if st.button("Exécuter SQL"):
    result = run_sql(query)
    st.dataframe(result)

st.subheader("Rapport IA")

if st.button("Générer le rapport"):
    with st.spinner("Génération du rapport IA en cours..."):
        try:
            report = generate_report(kpis)
            st.success("Rapport généré avec succès")
            st.write(report)
        except Exception as e:
            st.error("Erreur pendant la génération du rapport IA")
            st.exception(e)