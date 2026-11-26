import json
from pathlib import Path

from ragbench.agent import ask
from ragbench.config import load_config
from ragbench.loader import chunk_documents, extract_pages
from ragbench.vectorstore import build_vector_store


def load_dataset(path: str | Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]

def save_run(config, records: list[dict]) -> Path:
    run_dir = Path("runs") / config.name
    run_dir.mkdir(parents=True, exist_ok=True)

    with open(run_dir / "config.json", "w", encoding="utf-8") as file:
        json.dump(config.to_dict(), file, indent=4, ensure_ascii=False)

    with open(run_dir / "results.jsonl", "w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    return run_dir

def run_questions(config_path: str | Path, limit: int | None = None, on_progress=None):
    """Ask the evaluation questions and save the answers.

    limit        -> only the first N questions (for testing), None = all
    on_progress  -> optional function called as on_progress(done, total)
    Returns (run_dir, config).
    """
    config = load_config(config_path)
    chunks = chunk_documents(extract_pages(config.pdf_path), config)
    store = build_vector_store(chunks=chunks, config=config)
    dataset = load_dataset(config.eval_dataset_path)[:limit]

    records = []
    for index, row in enumerate(dataset, start=1):
        result = ask(row["question"], store, config)
        records.append(
            {
                "id": row["id"],
                "type": row["type"],
                "question": row["question"],
                "expected_answer": row["expected_answer"],
                "answer": result.answer,
                "sources": result.sources,
                "context_texts": result.context_texts,
            }
        )
        if on_progress:
            on_progress(index, len(dataset))

    run_dir = save_run(config, records)
    return run_dir, config