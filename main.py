from ragbench.config import load_config
from ragbench.runner import run_questions
from ragbench.evaluate import run_evaluation

run_dir, config = run_questions('configs/baseline.yaml')
run_evaluation(run_dir / 'results.jsonl', config.judge_model)