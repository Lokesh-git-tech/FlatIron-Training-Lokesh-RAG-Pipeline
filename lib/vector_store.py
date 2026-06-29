from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

import json

from lib.config import (
    DATA_PATH,
    CHROMA_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
)


def build_embeddings():
    """
    Create the embedding model.
    """

    return OllamaEmbeddings(
        model=EMBEDDING_MODEL
    )


def build_vector_store():
    """
    Build or load the Chroma vector store.
    """

    embeddings = build_embeddings()

    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings,
    )


def load_documents():
    """
    Load runbook chunks from JSON.
    """

    with open(DATA_PATH, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    documents = []

    for chunk in chunks:

        metadata = chunk.copy()

        text = metadata.pop("text")

        documents.append(
            Document(
                page_content=text,
                metadata=metadata,
            )
        )

    return documents


def retrieve_context(
    question,
    vector_store=None,
    top_k=3,
):
    """
    Retrieve the most relevant documents.
    """

    if question is None:
        raise ValueError("Question cannot be blank.")

    question = question.strip()

    if question == "":
        raise ValueError("Question cannot be blank.")

    if vector_store is None:
        vector_store = build_vector_store()

    return vector_store.similarity_search_with_score(
        question,
        k=top_k,
    )