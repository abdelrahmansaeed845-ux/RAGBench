from langchain_core.documents import Document
from pydantic import BaseModel


class RAGResult(BaseModel):
    question: str
    answer: str
    contexts: list[Document]

    @property
    def context_texts(self) -> list[str]:
        """Chunk texts only. DeepEval uses this."""
        return [d.page_content for d in self.contexts]

    @property
    def sources(self) -> list[dict]:
        """Where each chunk came from. For debugging and the dashboard."""
        return [
            {
                "chunk_id": d.metadata.get("chunk_id"),
                "file": d.metadata.get("file"),
                "page_number": d.metadata.get("page_number"),
                "score": d.metadata.get("score"),
            }
            for d in self.contexts
        ]