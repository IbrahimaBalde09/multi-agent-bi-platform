from typing import TypedDict, Optional

from langgraph.graph import StateGraph, START, END

from agents.kpi_agent import calculate_kpis
from agents.kpi_analyst_agent import analyze_kpis
from agents.anomaly_agent import detect_anomalies
from agents.forecast_agent import forecast_sales
from agents.report_agent import generate_report


class BIState(TypedDict):
    kpis: Optional[dict]
    kpi_analysis: Optional[str]
    anomalies: Optional[str]
    forecast: Optional[str]
    final_report: Optional[str]


def kpi_node(state: BIState):
    kpis = calculate_kpis()
    return {"kpis": kpis}


def kpi_analysis_node(state: BIState):
    analysis = analyze_kpis(state["kpis"])
    return {"kpi_analysis": analysis}


def anomaly_node(state: BIState):
    anomalies = detect_anomalies()

    if anomalies.empty:
        result = "Aucune anomalie détectée."
    else:
        result = anomalies.to_string(index=False)

    return {"anomalies": result}


def forecast_node(state: BIState):
    forecast = forecast_sales()
    prediction = forecast["prediction"]

    return {
        "forecast": f"Prévision du prochain mois : {prediction} €"
    }


def report_node(state: BIState):
    kpis = state["kpis"]

    base_report = generate_report(kpis)

    final_report = f"""
# Rapport Multi-Agent BI

## Analyse KPI
{state["kpi_analysis"]}

## Détection d'anomalies
{state["anomalies"]}

## Prévision
{state["forecast"]}

## Rapport exécutif
{base_report}
"""

    return {"final_report": final_report}


def build_bi_graph():
    graph = StateGraph(BIState)

    graph.add_node("kpi_agent", kpi_node)
    graph.add_node("kpi_analyst_agent", kpi_analysis_node)
    graph.add_node("anomaly_agent", anomaly_node)
    graph.add_node("forecast_agent", forecast_node)
    graph.add_node("report_agent", report_node)

    graph.add_edge(START, "kpi_agent")
    graph.add_edge("kpi_agent", "kpi_analyst_agent")
    graph.add_edge("kpi_analyst_agent", "anomaly_agent")
    graph.add_edge("anomaly_agent", "forecast_agent")
    graph.add_edge("forecast_agent", "report_agent")
    graph.add_edge("report_agent", END)

    return graph.compile()


def run_multi_agent_analysis():
    app = build_bi_graph()

    result = app.invoke({
        "kpis": None,
        "kpi_analysis": None,
        "anomalies": None,
        "forecast": None,
        "final_report": None
    })

    return result["final_report"]