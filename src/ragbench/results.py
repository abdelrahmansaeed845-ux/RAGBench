import json
from pathlib import Path

import pandas as pd

RUNS_DIR = Path("runs")

METRICS = ["answer_relevancy", "faithfulness", "contextual_relevancy", "correctness"]

RANKED = [
    "answer_relevancy",
    "faithfulness",
    "contextual_relevancy_answerable",
    "correctness",
]

CONFIG_FIELDS = [
    "chunk_size",
    "chunk_overlap",
    "top_k",
    "embedding_model",
    "agent_model",
    "judge_model",
]


def _read_jsonl(path: Path) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return pd.DataFrame(rows)


def list_runs() -> list[str]:
    """Names of the runs that have a config and scores."""
    if not RUNS_DIR.exists():
        return []
    return [
        folder.name
        for folder in sorted(RUNS_DIR.iterdir())
        if (folder / "config.json").exists() and (folder / "scores.jsonl").exists()
    ]


def load_config_json(run: str) -> dict:
    with open(RUNS_DIR / run / "config.json", "r", encoding="utf-8") as f:
        return json.load(f)


def load_scores(run: str) -> pd.DataFrame:
    """One row per question, with the four scores (None becomes NaN)."""
    df = _read_jsonl(RUNS_DIR / run / "scores.jsonl")
    for metric in METRICS:
        if metric in df.columns:
            df[metric] = pd.to_numeric(df[metric], errors="coerce")
        else:
            df[metric] = float("nan")
    return df


def load_answers(run: str) -> pd.DataFrame:
    """One row per question: the answer and the retrieved chunks."""
    return _read_jsonl(RUNS_DIR / run / "results.jsonl")


def load_summary() -> pd.DataFrame:
    """One row per run: its settings and the average of each metric."""
    rows = []
    for run in list_runs():
        config = load_config_json(run)
        scores = load_scores(run)

        row = {"run": run}
        for field in CONFIG_FIELDS:
            row[field] = config.get(field)
        for metric in METRICS:
            row[metric] = scores[metric].mean()

        answerable = scores[scores["type"] != "not_in_paper"]
        row["contextual_relevancy_answerable"] = answerable["contextual_relevancy"].mean()
        row["rows_scored"] = int(scores[METRICS].notna().all(axis=1).sum())
        row["rows_total"] = len(scores)
        rows.append(row)
    return pd.DataFrame(rows)


def per_type(run: str) -> pd.DataFrame:
    """Average scores for each question type, with the number of questions."""
    scores = load_scores(run)
    table = scores.groupby("type")[METRICS].mean()
    table["n"] = scores.groupby("type").size()
    return table.reset_index()


def best_per_metric(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in RANKED:
        column = summary[metric].dropna()
        if column.empty:
            continue
        best_index = column.idxmax()
        rows.append(
            {
                "metric": metric,
                "best_run": summary.loc[best_index, "run"],
                "score": summary.loc[best_index, metric],
            }
        )
    return pd.DataFrame(rows)


def config_diff(summary: pd.DataFrame, run: str, reference: str) -> dict:
    """Settings that differ: {field: (reference value, run value)}."""
    a = summary[summary["run"] == run].iloc[0]
    b = summary[summary["run"] == reference].iloc[0]
    return {f: (b[f], a[f]) for f in CONFIG_FIELDS if a[f] != b[f]}