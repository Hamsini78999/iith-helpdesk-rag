"""
Step 2: the RAG pipeline.
    question -> retrieve top chunks from ChromaDB -> drop weak matches
             -> if nothing relevant: "not found" (no LLM call, no guessing)
             -> else: LLM answers ONLY from those chunks, and we show the source pages
"""
import os
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_core.prompts import ChatPromptTemplate

import config

NOT_FOUND = "Sorry, I could not find this in the IITH documents I have. Please check with the Academic Office / OCS."

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are the IIT Hyderabad student helpdesk assistant. Answer ONLY using the context below. "
     "If the context does not contain the answer, reply exactly: NOT_FOUND. "
     "Do not use outside knowledge. Keep answers short and clear (bullet points are fine).\n\n"
     "Context:\n{context}"),
    ("human", "{question}"),
])


@lru_cache
def get_embeddings():
    return FastEmbedEmbeddings(model_name=config.EMBED_MODEL)


@lru_cache
def get_db():
    return Chroma(collection_name=config.COLLECTION, embedding_function=get_embeddings(),
                  persist_directory=config.DB_DIR)


@lru_cache
def get_llm():
    from langchain_groq import ChatGroq
    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("Set the GROQ_API_KEY environment variable (free key at console.groq.com).")
    return ChatGroq(model=config.LLM_MODEL, temperature=0)


def retrieve(question: str):
    hits = get_db().similarity_search_with_relevance_scores(question, k=config.TOP_K)
    return [(doc, score) for doc, score in hits if score >= config.MIN_RELEVANCE]


def answer(question: str) -> dict:
    hits = retrieve(question)
    if not hits:
        return {"answer": NOT_FOUND, "sources": [], "found": False}

    context = "\n\n---\n\n".join(
        f"[{d.metadata['source']}, page {d.metadata.get('page', 0) + 1}]\n{d.page_content}"
        for d, _ in hits)
    reply = get_llm().invoke(PROMPT.format_messages(context=context, question=question)).content.strip()

    if "NOT_FOUND" in reply:
        return {"answer": NOT_FOUND, "sources": [], "found": False}

    sources, seen = [], set()
    for d, score in hits:
        key = (d.metadata["source"], d.metadata.get("page", 0) + 1)
        if key not in seen:
            seen.add(key)
            sources.append({"file": key[0], "page": key[1], "score": round(score, 3),
                            "snippet": d.page_content[:300]})
    return {"answer": reply, "sources": sources, "found": True}


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "What is the minimum attendance required?"
    print(answer(q))
