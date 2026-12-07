import os

DATA_DIR = "data"            # put the IITH PDFs here
DB_DIR = "chroma_db/chroma_db"   # vector database is saved here
COLLECTION = "iith_helpdesk"

# Free, small embedding model (runs on CPU, no API key needed)
EMBED_MODEL = "BAAI/bge-small-en-v1.5"

# LLM via Groq (free API key: https://console.groq.com/keys)
# If this model ever stops working, pick any "Production" model from
# https://console.groq.com/docs/models and paste its ID here.
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 4
# Chunks less similar than this are ignored. If the bot says "not found" too
# often, lower it (e.g. 0.25); if it answers off-topic questions, raise it.
MIN_RELEVANCE = 0.35
