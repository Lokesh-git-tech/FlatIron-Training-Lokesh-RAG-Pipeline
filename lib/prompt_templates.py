from langchain_core.prompts import ChatPromptTemplate


def build_rag_prompt():
    """
    Build the prompt template used by the RAG pipeline.
    """

    template = """
You are an internal reliability assistant.

Use only the approved retrieved context below.

Do not invent facts, procedures, company policies, or unsupported answers.

If the approved context does not contain enough information,
say that you do not have enough approved information.

Context:
{context}

Question:
{question}

Answer Requirements:
- Answer only from the approved context.
- Be concise.
- Do not guess.
- Mention source IDs when useful.
"""

    prompt = ChatPromptTemplate.from_template(template)

    return prompt