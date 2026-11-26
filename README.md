# RAGBench

**A lab for measuring a RAG pipeline, not just building one.**

RAGBench answers a question that most RAG projects skip: *is the pipeline actually good, and which setting made it better?* You choose the settings in a web form, RAGBench builds the pipeline, asks 20 evaluation questions about a research paper, scores every answer with four DeepEval metrics, and shows the results in a dashboard where you can compare experiments side by side.

## What is RAGBench

A normal RAG project ends with a chatbot that answers questions. RAGBench starts there and adds the missing part: **measurement**.

1. **Build:** a PDF is split into chunks, embedded locally, and stored in a vector store. For each question the top-k chunks are retrieved and an LLM answers from them.
2. **Evaluate:** a separate, larger LLM acts as a judge and scores each answer on four metrics.
3. **Compare:** every experiment is saved as its own run, and the dashboard shows which settings improved which metric.

```
PDF -> chunks -> embeddings -> vector store
                                   |
question -> top-k chunks -> agent model -> answer + retrieved chunks
                                   |
        DeepEval judge (4 metrics) -> scores.jsonl per run
                                   |
             Streamlit: run form + comparison dashboard
```

## What makes it different

| Typical RAG demo | RAGBench |
|---|---|
| Shows answers, with no measurement | Scores every answer with four metrics that cover retrieval, generation, and ground truth |
| Settings changed by editing code | Every experiment is a config file, created from a form with validation |
| Scores saved apart from the settings | Each run saves its exact config next to its scores, so they cannot drift apart |
| The LLM may write the "sources" it used | The model writes only the answer. The retrieved chunks come straight from the vector store, so faithfulness and relevancy judge what the retriever really returned |
| One average score | Scores per question type (`direct`, `multi`, `paraphrase`, `not_in_paper`) and per question, with the judge's written reason |
| The judge is used as it is | The judge was checked against the data and corrected before any comparison (see below) |
| Small score changes reported as wins | Judge noise was measured, and the dashboard lists a change as a finding only when it is 0.05 or more |
| Needs a paid OpenAI key | Runs on Groq and local FastEmbed embeddings |
| Breaks on the first rate limit | Retries on rate-limit errors, saves each row as it is scored, and can re-score only the rows that failed |

## Metrics

| Metric | Question it answers | Uses |
|---|---|---|
| Answer relevancy | Does the answer address the question? | question, answer |
| Faithfulness | Is the answer supported by the retrieved chunks? | answer, chunks |
| Contextual relevancy | Are the retrieved chunks useful for the question? | question, chunks |
| Correctness | Does the answer match the expected answer? | answer, expected answer |

## Experiment design

| Setting | Editable in the UI | Default |
|---|---|---|
| Chunk size | yes | 1000 |
| Chunk overlap | yes | 200 |
| Top-k | yes | 3 |
| Temperature | yes | 0.0 |
| Agent model (Groq) | fixed | openai/gpt-oss-20b |
| Judge model (Groq) | fixed | openai/gpt-oss-120b |
| Embedding model (FastEmbed) | fixed | BAAI/bge-base-en-v1.5 |

The models are fixed on purpose, so any score difference comes from the settings that were changed. The judge is a larger model than the agent, to avoid a model grading its own answers.

**Evaluation set:** 20 questions written from the paper, each with an expected answer: 12 `direct`, 3 `multi` (the answer needs several parts of the paper), 2 `paraphrase` (different words from the paper), and 3 `not_in_paper` (the correct answer is that the paper does not say).

## Results

### Baseline (chunk 1000, overlap 200, top-k 3)

| Metric | Score |
|---|---|
| Answer relevancy | 1.00 |
| Faithfulness | 1.00 |
| Contextual relevancy | 0.21 |
| Correctness | 0.94 |

By question type:

| Type | n | Answer rel. | Faithfulness | Context rel. | Correctness |
|---|---|---|---|---|---|
| direct | 12 | 1.00 | 1.00 | 0.17 | 0.93 |
| multi | 3 | 1.00 | 1.00 | 0.41 | 1.00 |
| paraphrase | 2 | 1.00 | 1.00 | 0.20 | 0.85 |
| not_in_paper | 3 | 1.00 | 1.00 | 0.00 | 1.00 |

**What the baseline shows:** the pipeline answers well, but it retrieves a lot of text that is not about the question. The paper is only about 7 chunks long, so with 1000-character chunks the model reads a large part of it for every question. Answer relevancy and faithfulness are at 1.00, so they cannot separate experiments yet. Contextual relevancy and correctness are the metrics that can move.
For `not_in_paper` questions a contextual relevancy near 0 is expected, because no chunk can be relevant. The dashboard ranks contextual relevancy without those rows.

### Experiments

| Run | Change vs baseline | Context rel. (answerable) | Correctness |
|---|---|---|---|
| baseline | none | 0.22 | 0.94 |
| chunk_400 | chunk size 400, overlap 80 | Not run yet | Not run yet |
| top_k_4 | top-k 4 | Not run yet | Not run yet |

**Hypotheses to test:** smaller chunks should raise contextual relevancy and cost fewer judge tokens, but may lower correctness on `multi` questions. A larger top-k should lower contextual relevancy and leave correctness about the same.

**Findings:** Not run yet.

## Design decisions worth knowing

- **Problems found by checking the data, not the code.** The first chunking version produced no overlap, because the splitter cut at paragraph boundaries and every paragraph was longer than the overlap. Pages are now joined with spaces, so the overlap works. Chunk ids are deterministic (the position in the list), so the same config always gives the same ids.
- **The correctness judge was changed once, before comparing experiments.** The first version marked correct answers as wrong when they added true details that the expected answer did not contain. Its criteria now allow extra details but penalize missing facts, contradictions, and overgeneralizing ("most" becoming "all"). On the same 20 answers, correctness went from 0.81 to 0.94. That is a change in the judge, not in the pipeline, so scores from the old judge are not comparable with the new ones. All runs in the comparison use the new judge.
- **Judge noise is real.** The same row scored 0.11 and then 0.15 on contextual relevancy with temperature 0, so small differences are not treated as results.
- **Rate limits.** Scoring waits between rows, retries a metric when Groq returns a rate-limit error, saves each row as soon as it is scored, and can re-score only the rows that failed (`retry_missing=True`).

## Getting started

Requirements: Python 3.12+, [uv](https://docs.astral.sh/uv/), and a free Groq API key.

```bash
uv sync
```

Create a `.env` file in the project root:

```
GROQ_API_KEY=your_key_here
```

Start the app:

```bash
python -m streamlit run app.py
```

Run an experiment without the UI:

```python
from ragbench.runner import run_questions
from ragbench.evaluate import run_evaluation

run_dir, config = run_questions("configs/baseline.yaml")
run_evaluation(run_dir / "results.jsonl", config.judge_model)
```

A full run (20 questions, 4 metrics each) takes about 10 minutes because of the delay between rows that keeps it under the Groq rate limit.

## Project structure

```
configs/            one YAML per experiment
data/               the PDF and eval_dataset.jsonl
runs/<name>/        config.json, results.jsonl, scores.jsonl
src/ragbench/
  config.py         experiment settings with validation
  loader.py         PDF -> pages -> chunks
  vectorstore.py    FastEmbed embeddings + in-memory vector store
  agent.py          retrieve, build the prompt, call the model
  runner.py         run all questions and save the results
  judge.py          Groq model wrapped for DeepEval
  evaluate.py       the four metrics, retries, saving scores
  results.py        reads all runs for the dashboard
app.py              Streamlit run form and dashboard
```

## Limitations

- Twenty questions about one short paper is a small evaluation set. Groups such as `multi` (3 questions) and `paraphrase` (2) are too small for firm conclusions.
- Scores come from an LLM judge and vary slightly between scorings.
- The paper is short, so retrieval is easier to get right by accident than on a long document.
- Only one document, one agent model, and one embedding model are tested.

## Next steps

- A larger, multi-document evaluation set.
- Compare embedding models and a reranker.
- Join pages before chunking so sentences that cross a page boundary are not cut.
- Add more run settings to the UI, such as choosing the PDF.