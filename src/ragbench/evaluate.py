import json
import os
import time
from pathlib import Path

from deepeval.metrics import AnswerRelevancyMetric, ContextualRelevancyMetric, FaithfulnessMetric, GEval

from deepeval.test_case import LLMTestCase, SingleTurnParams

from ragbench.judge import JudgeModel

METRIC_NAMES = ["answer_relevancy", "faithfulness", "contextual_relevancy", "correctness"]


def build_metrics(model_name: str, threshold: float = 0.7) -> dict:
    def judge(env_name: str) -> JudgeModel:
        return JudgeModel(model_name, api_key=os.getenv(env_name))

    return {
        "answer_relevancy": AnswerRelevancyMetric(model=judge("GROQ_API_KEY_ANSWER_RELEVANCY"), threshold=threshold),
        "faithfulness": FaithfulnessMetric(model=judge("GROQ_API_KEY_FAITHFULNESS"), threshold=threshold),
        "contextual_relevancy": ContextualRelevancyMetric(model=judge("GROQ_API_KEY_CONTEXTUAL_RELEVANCY"), threshold=threshold),
        "correctness": GEval(
            name="Correctness",
            evaluation_steps=[
                "Identify the key facts in the expected output.",
                "Check that the actual output contains these key facts and does not contradict them.",
                "Do NOT penalize additional details in the actual output, unless they contradict the expected output.",
                "Penalize missing key facts, contradictions, and claims that turn a partial statement into a universal one (for example 'most' becoming 'all').",
            ],
            evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT,],
            model=judge("GROQ_API_KEY_CORRECTNESS"),
            threshold=threshold,
        ),
    }

def _is_rate_limit(error: Exception) -> bool:
    text = str(error).lower()
    return "429" in text or "rate limit" in text or "rate_limit" in text

def _measure_with_retry(metric, case, retries: int = 3, backoff: int = 60):
    """Returns (score, reason, error). Waits and retries when Groq says rate limit."""
    for attempt in range(1, retries + 1):
        try:
            metric.measure(case)
            return metric.score, metric.reason, None
        except Exception as error:
            if _is_rate_limit(error) and attempt < retries:
                print(f"   rate limit, waiting {backoff}s (try {attempt}/{retries})")
                time.sleep(backoff)
                continue
            return None, None, str(error)

def _is_complete(record: dict) -> bool:
    return all(record.get(name) is not None for name in METRIC_NAMES)

def run_evaluation(results_path: str | Path, model_name: str, limit: int | None = None, wait_seconds: int = 30,
    retry_missing: bool = False,on_progress=None,) -> Path:
    """Score every row of results.jsonl and save scores.jsonl in the same folder.

    limit=2          -> only the first 2 rows (for testing)
    retry_missing    -> keep rows that already have all 4 scores, re-score the rest
    on_progress      -> optional function called as on_progress(done, total)
    """
    results_path = Path(results_path)
    output_path = results_path.parent / "scores.jsonl"
    temp_path = results_path.parent / "scores.tmp"

    with open(results_path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    rows = rows[:limit]  # limit=None keeps all rows

    done: dict[int, dict] = {}
    if retry_missing and output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    if _is_complete(record):
                        done[record["id"]] = record

    metrics = build_metrics(model_name)

    with open(temp_path, "w", encoding="utf-8") as out:
        for index, row in enumerate(rows, start=1):
            if row["id"] in done:
                out.write(json.dumps(done[row["id"]], ensure_ascii=False, default=str) + "\n")
                out.flush()
                if on_progress:
                    on_progress(index, len(rows))
                continue

            print(f"[{index}/{len(rows)}] id={row['id']} {row['question']}")

            case = LLMTestCase(
                input=row["question"],
                actual_output=row["answer"],
                expected_output=row["expected_answer"],
                retrieval_context=row["context_texts"],
            )

            record = {"id": row["id"], "type": row["type"], "question": row["question"]}
            for name, metric in metrics.items():
                score, reason, error = _measure_with_retry(metric, case)
                record[name] = score
                if error is None:
                    record[f"{name}_reason"] = reason
                else:
                    print(f"   {name} failed: {error}")
                    record[f"{name}_error"] = error

            out.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            out.flush()
            if on_progress:
                on_progress(index, len(rows))

            if index < len(rows):
                time.sleep(wait_seconds)

    temp_path.replace(output_path)
    return output_path