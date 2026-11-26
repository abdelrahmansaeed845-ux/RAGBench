from dataclasses import dataclass, asdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]

@dataclass(frozen=True)
class ExperimentConfig:
    name:str

    # Chunks
    chunk_size:int = 1000
    chunk_overlap:int = 200

    # Retrieval
    top_k:int = 3
    embedding_model:str = 'BAAI/bge-base-en-v1.5'

    # Models
    agent_model:str = 'openai/gpt-oss-20b'
    judge_model:str = 'openai/gpt-oss-120b'
    temperature:float = 0.0

    # Data
    pdf_path: str = 'data/Penguins_ACL.pdf'
    eval_dataset_path: str = 'data/eval_dataset.jsonl'

    def __post_init__(self):            
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f'chunk_overlap ({self.chunk_overlap}) must be smaller than chunk_size ({self.chunk_size})'
            )
        if self.top_k < 1:
            raise ValueError(f'top_k must be at least 1, got {self.top_k}')
        if not 0 <= self.temperature <= 2:
            raise ValueError(f'temperature must be between 0 and 2, got {self.temperature}')
        
    def to_dict(self) -> dict:
        return asdict(self)

def load_config(path: str | Path)-> ExperimentConfig:
    with open(path, 'r', encoding='utf-8') as f:
        raw = yaml.safe_load(f)
    return ExperimentConfig(**raw)