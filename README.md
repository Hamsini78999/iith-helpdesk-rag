# IITH Student Helpdesk Chatbot using RAG

A GenAI chatbot that answers questions about IIT Hyderabad academic and placement rules using
Retrieval-Augmented Generation (LangChain + ChromaDB + an LLM). Every answer cites its source page,
and if the documents don't contain the answer it says **"not found" instead of guessing**.

**Live demo:** https://iith-rag-chatbot-hamsini.streamlit.app

## Results
Tested on **FILL** real student questions (FILL in-scope + FILL out-of-scope) → **FILL% correct**
(`python evaluate.py`, answers manually checked against the source PDFs — see `results/eval_results.csv`).

## How it works
```
PDFs ──► PyPDFLoader ──► 800-char chunks (150 overlap) ──► bge-small embeddings ──► ChromaDB
                                                                                    │
question ──► embed ──► top-4 similar chunks ──► drop chunks with similarity < 0.35 ─┘
         ──► none left?  → "not found" (LLM is never called)
         ──► else LLM (Groq, temperature 0) answers ONLY from those chunks → answer + source pages
```
Two guards against hallucination: (1) a similarity threshold before the LLM, (2) the prompt forces
the LLM to reply `NOT_FOUND` when the context doesn't cover the question.

## Documents used
- FILL (e.g. UG Academic Regulations / Handbook, IITH)
- FILL (e.g. OCS placement policy)

## Run it
```bash
pip install -r requirements.txt
export GROQ_API_KEY=your_key        # Windows: set GROQ_API_KEY=your_key
python ingest.py                    # builds chroma_db/ from data/*.pdf
streamlit run app.py
python evaluate.py                  # accuracy on eval_questions.csv
```
