import lib.prompt_templates as prompt_templates
import langchain_core.output_parsers

try:
    from langchain_ollama import ChatOllama
except ImportError:
    from langchain_community.chat_models import ChatOllama

from lib.vector_store import retrieve_context
from lib.response_formatter import (
    format_sources,
    format_success_response,
    format_fallback_response,
    format_langchain_debug,
)


class LangChainServiceError(Exception):
    pass


def build_chat_model():
    """
    Create the chat model.
    """

    return ChatOllama(
        model="llama3.2",
        temperature=0,
    )


def build_chain():
    """
    Build the LangChain pipeline.
    """

    prompt = prompt_templates.build_rag_prompt()

    model = build_chat_model()

    parser = langchain_core.output_parsers.StrOutputParser()

    return prompt | model | parser


def has_usable_context(scored_documents):
    """
    Return True if at least one retrieved document contains text.
    """

    if not scored_documents:
        return False

    for document, distance in scored_documents:

        if document.page_content.strip():
            return True

    return False


def format_context(scored_documents):
    """
    Convert scored documents into one context string.
    """

    sections = []

    for index, (document, distance) in enumerate(scored_documents, start=1):

        metadata = document.metadata

        section = (
            f"[Context {index}]\n"
            f"Source ID: {metadata.get('source_id', 'unknown')}\n"
            f"Title: {metadata.get('title', 'Untitled')}\n"
            f"Category: {metadata.get('category', 'Uncategorized')}\n"
            f"Section: {metadata.get('section', 'Unspecified')}\n"
            f"Chunk ID: {metadata.get('chunk_id', 'unknown')}\n"
            f"Distance: {distance:.4f}\n\n"
            f"{document.page_content}"
        )

        sections.append(section)

    return "\n\n".join(sections)


def answer_question(
    question,
    vector_store=None,
    chain=None,
    top_k=3,
):
    """
    Complete LangChain RAG workflow.
    """

    try:

        question = question.strip()

        scored_documents = retrieve_context(
            question,
            vector_store=vector_store,
            top_k=top_k,
        )

        if not has_usable_context(scored_documents):

            debug = format_langchain_debug(
                scored_documents=[],
                context="",
                top_k=top_k,
                fallback=True,
            )

            return format_fallback_response(debug)

        context = format_context(scored_documents)

        if chain is None:
            chain = build_chain()

        answer = chain.invoke(
            {
                "context": context,
                "question": question,
            }
        )

        if not answer or not answer.strip():
            raise LangChainServiceError("Model returned an empty answer.")

        sources = format_sources(scored_documents)

        debug = format_langchain_debug(
            scored_documents=scored_documents,
            context=context,
            top_k=top_k,
            fallback=False,
        )

        return format_success_response(
            answer.strip(),
            sources,
            debug,
        )

    except LangChainServiceError:
        raise

    except Exception as exc:
        raise LangChainServiceError(str(exc))