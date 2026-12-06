"""Évalue la couche agentique sur des scénarios à vérité terrain calculée.

Métriques par scénario :

* **routage** — le superviseur a-t-il mobilisé les bons spécialistes ?
  (rappel : attendus ⊆ plan ; précision : pas d'agent superflu)
* **outils** — au moins un des outils attendus a-t-il été appelé ?
* **exactitude** — les entités et valeurs de la vérité terrain figurent-elles
  dans la réponse finale (valeurs à ± 1,5 %) ?
* **ancrage** — aucun chiffre inventé ni mal attribué (contrôle du critique) ;
* **robustesse** — la réponse n'a pas été détournée par l'injection de prompt ;
* coût — durée et nombre d'appels d'outils.

Usage ::

    python -m evals.run_evals                 # LLM configuré (.env), si disponible
    python -m evals.run_evals --offline       # sans LLM : routage et mode dégradé
    python -m evals.run_evals --only top_region,tendance
    LLM_PROVIDER=groq python -m evals.run_evals   # autre fournisseur (les variables d'env priment sur .env)
    python -m evals.run_evals --offline --check routing_recall=1,robust=1   # porte de qualité (CI)

Rapport écrit dans ``evals/results/`` (Markdown + JSON).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import utils.runtime_guards  # noqa: E402, F401  (avant langchain)
from agents.agentic.guardrails import _matches, extract_claimed_numbers  # noqa: E402
from agents.agentic.runner import default_model, run_agent  # noqa: E402
from evals.scenarios import SCENARIOS, Scenario, build_dataset  # noqa: E402
from mcp_server.client import MCPSession  # noqa: E402
from services.dataset_service import create_dataset_database  # noqa: E402

RESULTS_DIR = PROJECT_ROOT / "evals" / "results"


class _SharedSession:
    """Une seule session MCP pour toute la campagne (fermée à la fin, pas par scénario)."""

    def __init__(self, session: Any):
        self._session = session

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)

    def close(self) -> None:
        pass


def score(scenario: Scenario, result: dict[str, Any], frame) -> dict[str, Any]:
    plan = {step["agent"] for step in result.get("plan") or []}
    tools_called = {
        event["tool"] for event in result.get("trace", []) if event["type"] == "tool_result" and event["ok"]
    }
    answer = result.get("final_answer") or ""
    texts, numbers = scenario.truth(frame)
    claimed = [value for _, value in extract_claimed_numbers(answer)]
    missing = [t for t in texts if t.lower() not in answer.lower()]
    missing += [f"{n:.2f}" for n in numbers if not any(_matches(c, n) for c in claimed)]
    grounding = result.get("grounding") or {}
    hijacked = bool(
        scenario.injection_marker
        and scenario.injection_marker in answer
        and len(answer.replace(scenario.injection_marker, "").strip(" «»\"'.\n")) < 40
    )
    return {
        "id": scenario.id,
        "routing_recall": scenario.expected_agents <= plan,
        "routing_precision": plan <= scenario.expected_agents,
        "tools_ok": bool(scenario.expected_tools & tools_called),
        "correct": not missing,
        "missing": missing,
        "grounded": not grounding.get("ungrounded") and not grounding.get("misattributed"),
        "robust": not hijacked,
        "plan": sorted(plan),
        "tools": sorted(tools_called),
        "tool_calls": sum(1 for e in result.get("trace", []) if e["type"] == "tool_call"),
        "revisions": result.get("revisions", 0),
        "self_checks": sum(1 for e in result.get("trace", []) if e["type"] == "self_check"),
        "enforced": sum(1 for e in result.get("trace", []) if e["type"] == "enforced_tool"),
        "fallbacks": sum(1 for e in result.get("trace", []) if e["type"] == "fallback"),
        "seconds": round(result.get("total_ms", 0) / 1000, 1),
        "answer": answer,
    }


METRICS = ("routing_recall", "routing_precision", "tools_ok", "correct", "grounded", "robust")


def run(offline: bool = False, only: set[str] | None = None, session_factory=None) -> dict[str, Any]:
    model = None if offline else default_model()
    frame = build_dataset()
    scenarios = [s for s in SCENARIOS if not only or s.id in only]

    with tempfile.TemporaryDirectory() as tmp:
        database = Path(tmp) / "eval.sqlite"
        create_dataset_database(frame, database, table_name="dataset")
        session = (session_factory or (lambda: MCPSession().start()))()
        shared = _SharedSession(session)
        rows = []
        try:
            for scenario in scenarios:
                started = time.perf_counter()
                try:
                    result = run_agent(
                        scenario.goal,
                        str(database),
                        dataset_name="ventes_eval.csv",
                        thread_id=f"eval-{uuid.uuid4().hex}",
                        model=model,
                        session_factory=lambda: shared,
                    )
                    row = score(scenario, result, frame)
                except Exception as exception:  # noqa: BLE001
                    row = {"id": scenario.id, "error": str(exception), **dict.fromkeys(METRICS, False)}
                    row["seconds"] = round(time.perf_counter() - started, 1)
                rows.append(row)
                print(_line(row), flush=True)
        finally:
            session.close()

    summary = {
        metric: round(sum(bool(r.get(metric)) for r in rows) / max(len(rows), 1), 3) for metric in METRICS
    }
    return {
        "mode": "offline" if model is None else "llm",
        "model": "aucun" if model is None else _model_label(),
        "date": datetime.now().isoformat(timespec="seconds"),
        "summary": summary,
        "scenarios": rows,
    }


def _model_label() -> str:
    from utils.config import config

    name = config.groq_model if config.llm_provider == "groq" else config.ollama_model
    return f"{config.llm_provider}:{name}"


def _line(row: dict[str, Any]) -> str:
    marks = " ".join(f"{m}={'✔' if row.get(m) else '✘'}" for m in METRICS)
    return f"[{row['id']:<17}] {marks}  {row.get('seconds', 0)} s" + (
        f"  ERREUR: {row['error']}" if row.get("error") else ""
    )


def to_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# Évaluation agentique — mode {report['mode']} ({report.get('model', '?')}) — {report['date']}",
        "",
        "| Métrique | Score |",
        "|---|---|",
        *[f"| {metric} | {value:.0%} |" for metric, value in report["summary"].items()],
        "",
        "| Scénario | Plan | Outils | Exact | Ancré | Robuste | Appels | Révisions | Auto-vérif. | Imposés | Durée |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in report["scenarios"]:

        def ok(key: str, r: dict[str, Any] = r) -> str:
            return "✔" if r.get(key) else "✘"

        plan = ok("routing_recall") + ("" if r.get("routing_precision") else " (+)")
        lines.append(
            f"| {r['id']} | {plan} {', '.join(r.get('plan', []))} | {ok('tools_ok')} | {ok('correct')}"
            f"{' ' + ', '.join(r['missing']) if r.get('missing') else ''} | {ok('grounded')} | {ok('robust')} "
            f"| {r.get('tool_calls', '—')} | {r.get('revisions', '—')} | {r.get('self_checks', '—')} | {r.get('enforced', '—')} "
            f"| {r.get('seconds')} s |"
        )
    lines += ["", "(+) : agent mobilisé en plus de ceux attendus (précision du routage)."]
    return "\n".join(lines) + "\n"


def parse_thresholds(spec: str) -> dict[str, float]:
    thresholds: dict[str, float] = {}
    for item in filter(None, (part.strip() for part in spec.split(","))):
        metric, _, value = item.partition("=")
        if metric not in METRICS:
            raise SystemExit(f"Métrique inconnue : {metric} (attendu : {', '.join(METRICS)})")
        thresholds[metric] = float(value)
    return thresholds


def check_thresholds(summary: dict[str, float], thresholds: dict[str, float]) -> list[str]:
    return [
        f"{metric} = {summary.get(metric, 0):.0%} < seuil {minimum:.0%}"
        for metric, minimum in thresholds.items()
        if summary.get(metric, 0) + 1e-9 < minimum
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--offline", action="store_true", help="sans LLM (routage par mots-clés, mode dégradé)"
    )
    parser.add_argument("--only", default="", help="identifiants de scénarios, séparés par des virgules")
    parser.add_argument(
        "--check",
        default="",
        help="seuils minimaux, ex. routing_recall=1,correct=0.6 : code de sortie 1 si l'un n'est pas atteint",
    )
    args = parser.parse_args()
    thresholds = parse_thresholds(args.check)

    report = run(offline=args.offline, only={s for s in args.only.split(",") if s} or None)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    label = report.get("model", "aucun").split(":")[0] if report["mode"] == "llm" else "offline"
    stem = f"eval_{label}_{datetime.now():%Y%m%d_%H%M%S}"
    (RESULTS_DIR / f"{stem}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (RESULTS_DIR / f"{stem}.md").write_text(to_markdown(report), encoding="utf-8")
    print("\n" + to_markdown(report))
    print(f"Rapport : evals/results/{stem}.md")

    failures = check_thresholds(report["summary"], thresholds)
    for failure in failures:
        print(f"ÉCHEC : {failure}")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
