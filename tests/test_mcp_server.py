"""Tests d'intégration du serveur MCP, via une vraie session client-serveur.

Ces tests démarrent réellement mcp_server/server.py en sous-processus et lui
parlent via le protocole MCP officiel (mcp_server.client.MCPBIClient), sans
aucun mock : ils garantissent que l'architecture MCP annoncée fonctionne
effectivement de bout en bout, pas seulement que le code compile.

Nécessitent le SDK mcp >= 1.30 (voir requirements.txt).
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
    from mcp_server.client import MCPToolError

    with pytest.raises(MCPToolError):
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


# --------------------------------------------------------- session persistante
@pytest.mark.integration
def test_persistent_session_serves_parallel_calls_on_one_process(sample_sqlite_db):
    from concurrent.futures import ThreadPoolExecutor

    from mcp_server.client import MCPSession

    db = str(sample_sqlite_db)
    with MCPSession() as session:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [
                pool.submit(session.get_kpis, db),
                pool.submit(session.detect_anomalies, db),
                pool.submit(session.forecast_metric, db),
                pool.submit(session.profile_dataset, db),
            ]
            kpis, anomalies, forecast, profile = (f.result() for f in futures)
        assert session.call_count == 4

    assert kpis["overview"]["row_count"] == 60
    assert anomalies["applicable"] is True
    assert "applicable" in forecast
    assert profile["row_count"] == 60


@pytest.mark.integration
def test_session_reports_tool_errors(sample_sqlite_db):
    from mcp_server.client import MCPSession, MCPToolError

    with MCPSession() as session, pytest.raises(MCPToolError):
        session.run_sql(str(sample_sqlite_db), 'DELETE FROM "dataset"')


def test_closed_session_refuses_calls():
    from mcp_server.client import MCPSession, MCPToolError

    with pytest.raises(MCPToolError, match="pas ouverte"):
        MCPSession().call_tool("get_kpis")
