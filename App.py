import re
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import yaml

from ragbench import results as R
from ragbench.config import ExperimentConfig

CONFIGS_DIR = Path("configs")
DEFAULTS = ExperimentConfig(name="default")  # the fixed models come from here

LABELS = {
    "answer_relevancy": "Answer relevancy",
    "faithfulness": "Faithfulness",
    "contextual_relevancy": "Contextual relevancy",
    "contextual_relevancy_answerable": "Context relevancy (answerable)",
    "correctness": "Correctness",
}

CSS = """
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 1.5rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg,#4338ca 0%,#7c3aed 55%,#db2777 100%);
       color:#fff; padding:28px 32px; border-radius:16px; margin-bottom:18px;}
.hero h1 {margin:0; font-size:2.1rem; color:#fff; padding:0;}
.hero p {margin:6px 0 14px; opacity:.92; font-size:1.02rem;}
.badge {display:inline-block; background:rgba(255,255,255,.18); padding:3px 11px;
        border-radius:999px; font-size:.78rem; margin-right:6px;}
.kpi {border:1px solid rgba(128,128,128,.25); border-radius:14px; padding:16px 18px;
      background:rgba(128,128,128,.06);}
.kpi-label {font-size:.76rem; text-transform:uppercase; letter-spacing:.05em; opacity:.7;}
.kpi-value {font-size:1.9rem; font-weight:700; line-height:1.25;}
.kpi-sub {font-size:.82rem; opacity:.7;}
.finding {border-left:4px solid #7c3aed; padding:8px 14px; margin:6px 0;
          background:rgba(124,58,237,.07); border-radius:0 8px 8px 0;}
.finding.good {border-color:#16a34a; background:rgba(22,163,74,.09);}
.finding.bad {border-color:#dc2626; background:rgba(220,38,38,.09);}
button[data-baseweb="tab"] {font-size:1rem; font-weight:600;}
</style>
"""


def kpi(label: str, value: str, sub: str = "") -> str:
    return (
        f'<div class="kpi"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div><div class="kpi-sub">{sub}</div></div>'
    )


# ----------------------------------------------------------------------------
# Run experiment tab
# ----------------------------------------------------------------------------
def run_tab() -> None:
    if "flash" in st.session_state:
        st.success(st.session_state.pop("flash"))

    left, right = st.columns([3, 2], gap="large")

    with left:
        with st.container(border=True):
            st.subheader("New experiment")
            with st.form("run_form"):
                name = st.text_input("Experiment name", value="chunk_400")

                c1, c2 = st.columns(2)
                chunk_size = c1.number_input("Chunk size", 100, 5000, DEFAULTS.chunk_size, step=100)
                chunk_overlap = c2.number_input("Chunk overlap", 0, 2000, DEFAULTS.chunk_overlap, step=20)
                top_k = c1.number_input("Top-k (chunks retrieved)", 1, 20, DEFAULTS.top_k)
                temperature = c2.number_input("Temperature", 0.0, 2.0, DEFAULTS.temperature, step=0.1)

                st.markdown("**Models (fixed)**")
                m1, m2, m3 = st.columns(3)
                m1.text_input("Agent model (Groq)", value=DEFAULTS.agent_model, disabled=True)
                m2.text_input("Judge model (Groq)", value=DEFAULTS.judge_model, disabled=True)
                m3.text_input("Embedding model", value=DEFAULTS.embedding_model, disabled=True)

                limit = st.number_input("Questions to run (0 = all 20)", 0, 100, 0)
                overwrite = st.checkbox("Overwrite the run if the name already exists")
                submitted = st.form_submit_button("Run experiment", type="primary")

    with right:
        with st.container(border=True):
            st.subheader("How it works")
            st.markdown(
                "1. Your settings become a config file.\n"
                "2. The paper is split into chunks and embedded.\n"
                "3. Each question retrieves the top-k chunks and the agent answers.\n"
                "4. The judge scores every answer with four metrics.\n"
                "5. The run appears in the **Dashboard** tab."
            )
            st.caption(
                "The models are fixed on purpose: every score difference then comes "
                "from the settings you change, and not from a different model."
            )
            st.caption("A full run takes about 10 minutes because of the Groq rate limit. Test with 2 questions first.")

    if not submitted:
        return

    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        st.error("The name can only contain letters, numbers, - and _.")
        return
    try:
        config = ExperimentConfig(
            name=name,
            chunk_size=int(chunk_size),
            chunk_overlap=int(chunk_overlap),
            top_k=int(top_k),
            temperature=float(temperature),
            embedding_model=DEFAULTS.embedding_model,
            agent_model=DEFAULTS.agent_model,
            judge_model=DEFAULTS.judge_model,
        )
    except ValueError as error:  # the checks from config.py
        st.error(str(error))
        return
    if (R.RUNS_DIR / name).exists() and not overwrite:
        st.error(f"A run named '{name}' already exists. Pick another name or tick overwrite.")
        return

    CONFIGS_DIR.mkdir(exist_ok=True)
    config_path = CONFIGS_DIR / f"{name}.yaml"
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config.to_dict(), f, sort_keys=False, allow_unicode=True)

    try:  # imported here so the dashboard works even if a heavy package fails
        from ragbench.evaluate import run_evaluation
        from ragbench.runner import run_questions
    except Exception as error:
        st.error(f"Could not load the pipeline: {error}")
        return

    bar = st.progress(0.0, text="Starting...")

    def on_answer(done: int, total: int) -> None:
        bar.progress(0.5 * done / total, text=f"Asking questions {done}/{total}")

    def on_score(done: int, total: int) -> None:
        bar.progress(0.5 + 0.5 * done / total, text=f"Scoring answers {done}/{total}")

    try:
        run_dir, cfg = run_questions(str(config_path), limit=int(limit) or None, on_progress=on_answer)
        run_evaluation(run_dir / "results.jsonl", cfg.judge_model, on_progress=on_score)
    except Exception as error:
        st.error(f"The run failed: {error}")
        return

    st.session_state["flash"] = f"Run '{name}' is done. Open the Dashboard tab to see it."
    st.rerun()


# ----------------------------------------------------------------------------
# Dashboard helpers
# ----------------------------------------------------------------------------
def best(summary: pd.DataFrame, metric: str) -> tuple[str, str]:
    column = summary[metric].dropna()
    if column.empty:
        return "n/a", ""
    run = summary.loc[column.idxmax(), "run"]
    return f"{column.max():.2f}", f"run: {run}"


def build_deltas(summary: pd.DataFrame, reference: str) -> pd.DataFrame:
    indexed = summary.set_index("run")
    rows = []
    for run in indexed.index:
        if run == reference:
            continue
        diff = R.config_diff(summary, run, reference)
        change = ", ".join(f"{k} {old}→{new}" for k, (old, new) in diff.items()) or "no setting change"
        for metric in R.RANKED:
            rows.append(
                {
                    "run": run,
                    "metric": LABELS[metric],
                    "delta": indexed.loc[run, metric] - indexed.loc[reference, metric],
                    "change": change,
                }
            )
    return pd.DataFrame(rows)


def findings_html(deltas: pd.DataFrame, threshold: float = 0.05) -> str:
    big = deltas[deltas["delta"].abs() >= threshold].copy()
    if big.empty:
        return (
            f'<div class="finding">No metric moved by {threshold:.2f} or more, '
            "which is within the noise level of the judge.</div>"
        )
    big["size"] = big["delta"].abs()
    html = ""
    for _, r in big.sort_values("size", ascending=False).head(6).iterrows():
        css = "good" if r["delta"] > 0 else "bad"
        verb = "rose" if r["delta"] > 0 else "fell"
        html += (
            f'<div class="finding {css}"><b>{r["run"]}</b>: {r["metric"].lower()} '
            f'{verb} by {abs(r["delta"]):.2f} ({r["change"]})</div>'
        )
    return html


def metric_chart(summary: pd.DataFrame) -> alt.Chart:
    long = summary.melt(id_vars="run", value_vars=R.RANKED, var_name="metric", value_name="score")
    long["metric"] = long["metric"].map(LABELS)
    return (
        alt.Chart(long)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
        .encode(
            y=alt.Y("run:N", title=None),
            x=alt.X("score:Q", title=None, scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("run:N", legend=None, scale=alt.Scale(scheme="set2")),
            column=alt.Column("metric:N", title=None, header=alt.Header(labelFontSize=13)),
            tooltip=["run", "metric", alt.Tooltip("score:Q", format=".3f")],
        )
        .properties(width=150, height=max(80, 38 * summary["run"].nunique()))
    )


def delta_chart(deltas: pd.DataFrame) -> alt.Chart:
    return (
        alt.Chart(deltas)
        .mark_bar()
        .encode(
            y=alt.Y("run:N", title=None),
            x=alt.X("delta:Q", title=None),
            color=alt.condition(alt.datum.delta > 0, alt.value("#16a34a"), alt.value("#dc2626")),
            column=alt.Column("metric:N", title=None, header=alt.Header(labelFontSize=13)),
            tooltip=["run", "metric", alt.Tooltip("delta:Q", format="+.3f"), "change"],
        )
        .properties(width=150, height=max(60, 36 * deltas["run"].nunique()))
    )


def heatmap(table: pd.DataFrame) -> alt.Chart:
    long = table.melt(id_vars=["type", "n"], value_vars=R.METRICS, var_name="metric", value_name="score")
    long["metric"] = long["metric"].map(LABELS)
    base = alt.Chart(long).encode(
        x=alt.X("metric:N", title=None, sort=[LABELS[m] for m in R.METRICS], axis=alt.Axis(labelAngle=0)),
        y=alt.Y("type:N", title=None),
    )
    rect = base.mark_rect().encode(
        color=alt.Color("score:Q", scale=alt.Scale(domain=[0, 1], scheme="blues"), legend=None),
        tooltip=["type", "metric", alt.Tooltip("score:Q", format=".3f"), "n"],
    )
    text = base.mark_text(fontSize=15).encode(
        text=alt.Text("score:Q", format=".2f"),
        color=alt.condition(alt.datum.score > 0.55, alt.value("white"), alt.value("black")),
    )
    return (rect + text).properties(height=210, width="container")


def show_answer(run: str, question_id: int) -> None:
    answers, scores = R.load_answers(run), R.load_scores(run)
    a = answers[answers["id"] == question_id]
    s = scores[scores["id"] == question_id]
    with st.container(border=True):
        st.markdown(f"**{run}**")
        if a.empty or s.empty:
            st.info("This run has no result for this question.")
            return
        a, s = a.iloc[0], s.iloc[0]
        st.write(a["answer"])

        columns = st.columns(len(R.METRICS))
        for column, metric in zip(columns, R.METRICS):
            value = s[metric]
            column.metric(LABELS[metric], "n/a" if pd.isna(value) else f"{value:.2f}")

        with st.expander("Judge reasons"):
            for metric in R.METRICS:
                reason = s.get(f"{metric}_reason")
                if isinstance(reason, str):
                    st.markdown(f"**{LABELS[metric]}**: {reason}")
        chunks = a["context_texts"]
        with st.expander(f"Retrieved chunks ({len(chunks)})"):
            for number, text in enumerate(chunks, start=1):
                st.markdown(f"**Chunk {number}**")
                st.write(text)


# ----------------------------------------------------------------------------
# Dashboard tab
# ----------------------------------------------------------------------------
def dashboard_tab() -> None:
    summary = R.load_summary()
    if summary.empty:
        st.info("No scored runs yet. Run an experiment in the first tab.")
        return
    runs = list(summary["run"])

    top_left, top_right = st.columns([3, 1])
    top_left.markdown("### Experiment dashboard")
    reference = top_right.selectbox(
        "Reference run", runs, index=runs.index("baseline") if "baseline" in runs else 0
    )

    incomplete = summary[summary["rows_scored"] < summary["rows_total"]]
    if not incomplete.empty:
        st.warning(
            f"Missing scores in: {', '.join(incomplete['run'])}. Their averages use fewer rows "
            "(re-run the scoring with retry_missing=True)."
        )

    cards = st.columns(4)
    cards[0].markdown(kpi("Runs compared", str(len(runs)), f"reference: {reference}"), unsafe_allow_html=True)
    for card, metric in zip(cards[1:], ["correctness", "contextual_relevancy_answerable", "faithfulness"]):
        value, sub = best(summary, metric)
        card.markdown(kpi(f"Best {LABELS[metric].lower()}", value, sub), unsafe_allow_html=True)

    deltas = build_deltas(summary, reference)
    st.markdown("#### Key findings")
    if deltas.empty:
        st.info("Run a second experiment to see what a setting change does.")
    else:
        st.markdown(findings_html(deltas), unsafe_allow_html=True)
        st.caption(
            "Judge scores vary a little between scorings (the same row scored 0.11 and then 0.15 "
            "in our tests), so only changes of 0.05 or more are listed."
        )

    overview, types, explorer = st.tabs(["Overview", "Question types", "Question explorer"])

    with overview:
        st.markdown("#### Leaderboard")
        sort_by = st.selectbox("Sort by", R.RANKED, format_func=lambda m: LABELS[m], index=3)
        table = summary.sort_values(sort_by, ascending=False)[
            ["run", "chunk_size", "chunk_overlap", "top_k"] + R.RANKED
        ]
        st.dataframe(
            table,
            hide_index=True,
            column_config={
                m: st.column_config.ProgressColumn(LABELS[m], min_value=0.0, max_value=1.0, format="%.2f")
                for m in R.RANKED
            },
        )
        st.caption("Context relevancy leaves out the not_in_paper questions: no chunk can be relevant to them.")

        st.markdown("#### Metrics by run")
        st.altair_chart(metric_chart(summary))

        if not deltas.empty:
            st.markdown(f"#### Change compared with {reference}")
            st.altair_chart(delta_chart(deltas))

    with types:
        run_for_type = st.selectbox("Run", runs, key="type_run")
        per_type = R.per_type(run_for_type)
        st.altair_chart(heatmap(per_type))
        st.dataframe(per_type[["type", "n"]], hide_index=True)
        st.caption("Groups with only 2 or 3 questions are noisy: one question moves the average a lot.")

    with explorer:
        pivot = None
        for run in runs:
            scores = R.load_scores(run)[["id", "type", "question", "correctness"]].rename(
                columns={"correctness": run}
            )
            pivot = scores if pivot is None else pivot.merge(scores[["id", run]], on="id", how="outer")
        st.markdown("#### Correctness per question")
        st.dataframe(
            pivot,
            hide_index=True,
            column_config={
                run: st.column_config.ProgressColumn(run, min_value=0.0, max_value=1.0, format="%.2f")
                for run in runs
            },
        )

        st.markdown("#### Compare answers")
        labels = {int(r["id"]): f"{int(r['id'])}. {r['question']}" for _, r in pivot.iterrows()}
        question_id = st.selectbox("Question", list(labels), format_func=lambda i: labels[i])
        answers = R.load_answers(runs[0])
        expected = answers.loc[answers["id"] == question_id, "expected_answer"]
        if not expected.empty:
            st.info(f"**Expected answer:** {expected.iloc[0]}")

        col_a, col_b = st.columns(2)
        run_a = col_a.selectbox("Run A", runs, key="run_a")
        run_b = col_b.selectbox("Run B", runs, index=min(1, len(runs) - 1), key="run_b")
        with col_a:
            show_answer(run_a, question_id)
        with col_b:
            show_answer(run_b, question_id)


# ----------------------------------------------------------------------------
st.set_page_config(page_title="RAGBench", page_icon="🐧", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    '<div class="hero"><h1>RAGBench</h1>'
    "<p>Run a RAG experiment on a research paper, score it with DeepEval, "
    "and see which settings really improve it.</p>"
    '<span class="badge">Groq</span><span class="badge">FastEmbed</span>'
    '<span class="badge">DeepEval</span><span class="badge">Streamlit</span></div>',
    unsafe_allow_html=True,
)

tab_run, tab_dashboard = st.tabs(["Run experiment", "Dashboard"])
with tab_run:
    run_tab()
with tab_dashboard:
    dashboard_tab()