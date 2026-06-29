CHAIN_EXPRESSION = "ChatPromptTemplate | ChatOllama | StrOutputParser"

COMPONENTS = {
    "vector_store": "Chroma",
    "retrieval_method": "similarity_search_with_score",
    "prompt_template": "ChatPromptTemplate",
    "chat_model": "ChatOllama",
    "output_parser": "StrOutputParser",
}

FALLBACK_ANSWER = (
    "I do not have enough approved runbook context to answer that question safely."
)


def format_sources(scored_documents):
    """
    Convert scored LangChain documents into source metadata.
    """

    sources = []

    for document, distance in scored_documents:

        metadata = document.metadata

        sources.append(
            {
                "source_id": metadata.get("source_id", "unknown"),
                "title": metadata.get("title", "Untitled"),
                "category": metadata.get("category", "Uncategorized"),
                "section": metadata.get("section", "Unspecified"),
                "chunk_id": metadata.get("chunk_id", "unknown"),
                "distance": round(distance, 4),
            }
        )

    return sources


def format_langchain_debug(
    scored_documents,
    context,
    top_k,
    fallback,
):
    return {
        "chain_expression": CHAIN_EXPRESSION,
        "components": COMPONENTS,
        "retrieved_count": len(scored_documents),
        "retrieved_chunk_ids": [
            document.metadata.get("chunk_id", "unknown")
            for document, distance in scored_documents
        ],
        "top_k": top_k,
        "context_characters": len(context),
        "fallback": fallback,
        "score_type": "Chroma distance; lower usually means closer in this lesson setup",
    }


def format_success_response(
    answer,
    sources,
    langchain,
):
    return {
        "answer": answer.strip(),
        "sources": sources,
        "langchain": langchain,
    }


def format_fallback_response(langchain):
    return {
        "answer": FALLBACK_ANSWER,
        "sources": [],
        "langchain": langchain,
    }


def format_error_response(error, message):
    return {
        "error": error,
        "message": message,
    }