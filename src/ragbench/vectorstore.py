from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_community.vectorstores import InMemoryVectorStore
from langchain_core.documents import Document

from src.ragbench.config import ExperimentConfig

from typing import List

def build_vector_store(chunks: List[Document], config: ExperimentConfig)-> InMemoryVectorStore:

    if not chunks:
        raise ValueError("No chunks provided.")

    embedding_model = FastEmbedEmbeddings(model_name= config.embedding_model)
    store = InMemoryVectorStore(embedding= embedding_model)
    store.add_documents(chunks)

    return store
