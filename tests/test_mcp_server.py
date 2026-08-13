"""Tests d'intégration du serveur MCP, via une vraie session client-serveur.

Ces tests démarrent réellement mcp_server/server.py en sous-processus et lui
parlent via le protocole MCP officiel (mcp_server.client.MCPBIClient), sans
aucun mock : ils garantissent que l'architecture MCP annoncée fonctionne
effectivement de bout en bout, pas seulement que le code compile.

Nécessitent le SDK mcp (voir requirements.txt, version épinglée à 1.9.4).
"""

from __future__ import annotations

import pytest

from mcp_server.client import MCPBIClient


@pytest.mark.integration
def test_list_tools_exposes_expected_tools(sample_sqlite_db):
    tool_names = {tool["name"] for tool in MCPBIClient.list_tools()}
    expected = {
        "profile_active_dataset",
        "get_kpis",
        "detect_dataset_anomalies",
        "forecast_dataset_metric",
        "run_readonly_sql",
        "validate_sql",
    }
    assert expected.issubset(tool_names)


@pytest.mark.integration
def test_get_kpis_via_mcp_matches_direct_call(sample_dataframe, sample_sqlite_db):
    from agents.kpi_agent import calculate_dynamic_kpis

    direct = calculate_dynamic_kpis(sample_dataframe)
    via_mcp = MCPBIClient.get_kpis(str(sample_sqlite_db))

    assert via_mcp["overview"]["row_count"] == direct["overview"]["row_count"]
    assert via_mcp["overview"]["column_count"] == direct["overview"]["column_count"]


@pytest.mark.integration
def test_detect_anomalies_via_mcp(sample_sqlite_db):
    result = MCPBIClient.detect_anomalies(str(sample_sqlite_db))
    assert result["applicable"] is True
    assert isinstance(result["anomaly_count"], int)


@pytest.mark.integration
def test_forecast_metric_via_mcp(sample_sqlite_db):
    result = MCPBIClient.forecast_metric(str(sample_sqlite_db))
    assert result["applicable"] is True
    assert result["trend"] in {"hausse", "baisse"}


@pytest.mark.integration
def test_run_sql_via_mcp_executes_readonly_query(sample_sqlite_db):
    result = MCPBIClient.run_sql(
        str(sample_sqlite_db),
        'SELECT "region", SUM("revenue") AS total FROM "dataset" GROUP BY "region"',
    )
    assert result["row_count"] == 4
    assert "region" in result["columns"]


@pytest.mark.integration
def test_run_sql_via_mcp_rejects_write_query(sample_sqlite_db):
    with pytest.raises(Exception):
        MCPBIClient.run_sql(str(sample_sqlite_db), "DELETE FROM dataset")


@pytest.mark.integration
def test_validate_sql_via_mcp_reports_invalid_column(sample_sqlite_db):
    result = MCPBIClient.call_tool(
        "validate_sql",
        database_path=str(sample_sqlite_db),
        query='SELECT "colonne_inexistante" FROM "dataset"',
        table_name="dataset",
    )
    assert result["valid"] is False
    assert result["error"] is not None
