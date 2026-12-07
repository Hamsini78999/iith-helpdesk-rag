"""
Step 1: read every PDF in data/, split into chunks, embed, store in ChromaDB.

Run once (and again whenever you add PDFs):   python ingest.py
"""
import glob
import os
import shutil

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config
from rag import get_embeddings
from langchain_chroma import Chroma


def main():
    pdfs = sorted(glob.glob(os.path.join(config.DATA_DIR, "*.pdf")))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {config.DATA_DIR}/ - download the IITH rule documents first.")

    docs = []
    for path in pdfs:
        pages = PyPDFLoader(path).load()          # one Document per page, metadata has 'page'
        for p in pages:
            p.metadata["source"] = os.path.basename(path)
        docs.extend(pages)
        print(f"Loaded {len(pages):3d} pages from {os.path.basename(path)}")

    splitter = RecursiveCharacterTextSplitter(chunk_size=config.CHUNK_SIZE,
                                              chunk_overlap=config.CHUNK_OVERLAP)
    chunks = [c for c in splitter.split_documents(docs) if c.page_content.strip()]
    print(f"Split into {len(chunks)} chunks")

    if os.path.exists(config.DB_DIR):
        shutil.rmtree(config.DB_DIR)                # rebuild from scratch
    Chroma.from_documents(chunks, get_embeddings(), collection_name=config.COLLECTION,
                          persist_directory=config.DB_DIR,
                          collection_metadata={"hnsw:space": "cosine"})
    print(f"Saved vector DB to {config.DB_DIR}/")


if __name__ == "__main__":
    main()
