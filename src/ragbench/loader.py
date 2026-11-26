from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from ragbench.config import ExperimentConfig
from typing import List
import pymupdf
import re
import uuid

def extract_pages(path: str | Path) -> List[Document]:
    path = Path(path)
    pages: List[Document] = []

    with pymupdf.open(path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            texts = []
            for block in page.get_text("blocks", sort=True):
                if block[6] != 0:
                    continue
                text = re.sub(r"\s+", " ", block[4]).strip()
                if text:
                    texts.append(text)

            if texts:
                pages.append(
                    Document(
                        page_content=" ".join(texts),
                        metadata={"file": path.name, "page_number": page_number},
                    )
                )
    return pages

def chunk_documents(docs: list[Document], config: ExperimentConfig) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size= config.chunk_size,
        chunk_overlap = config.chunk_overlap
    )
    chunks = splitter.split_documents(docs)

    for chuk_id, chunk in enumerate(chunks, start=1):
        chunk.metadata["chunk_id"] = chuk_id

    return chunks