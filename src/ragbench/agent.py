import os
from dotenv import load_dotenv

from langchain_core.vectorstores import InMemoryVectorStore
from langchain_groq import ChatGroq

from ragbench.config import ExperimentConfig
from ragbench.objects import RAGResult
from ragbench.prompts import SYSTEM_PROMPT

load_dotenv()


def ask(question: str, store: InMemoryVectorStore, config: ExperimentConfig) -> RAGResult:
    retrieved = store.similarity_search_with_score(query=question, k=config.top_k)

    contexts = []
    for doc, score in retrieved:
        doc.metadata["score"] = score
        contexts.append(doc)

    context_text = "\n\n".join(
        f"[{doc.metadata.get('file', 'unknown file')}, "
        f"page {doc.metadata.get('page_number', 'unknown')}]\n"
        f"{doc.page_content}"
        for doc in contexts
    )

    llm = ChatGroq(
        model=config.agent_model,
        temperature=config.temperature,
        max_retries=2,
        api_key= os.getenv('GROQ__API_KEY_AGENT')
    )
    response = llm.invoke([
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": f"Question: {question}\n\nPassages:\n{context_text}"
        }
    ])

    return RAGResult(question=question, answer=response.content, contexts=contexts)