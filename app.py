"""Streamlit chat UI.   Run: streamlit run app.py"""
import os

import streamlit as st

st.set_page_config(page_title="IITH Student Helpdesk", page_icon="🎓")

# On Streamlit Cloud, the key comes from the app's Secrets settings
try:
    if "GROQ_API_KEY" in st.secrets:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
except Exception:
    pass  # running locally without a secrets file -> uses the environment variable

import config  # noqa: E402
from rag import answer  # noqa: E402  (import after the key is set)

# Build the vector DB only if it's missing, and only once even if several people open the app
@st.cache_resource(show_spinner="Building the document index (first run only)...")
def build_index_once():
    if not os.path.exists(config.DB_DIR):
        import ingest
        ingest.main()
    return True

build_index_once()

st.title("🎓 IITH Student Helpdesk Chatbot")
st.caption("Answers questions on IIT Hyderabad academic & placement rules using RAG "
           "(LangChain + ChromaDB + LLM). Every answer shows its source page; "
           "if the documents don't cover it, the bot says so instead of guessing.")

with st.sidebar:
    st.subheader("Try asking")
    for q in ["What is the minimum attendance requirement?",
              "How many credits are needed to graduate?",
              "Can I sit for placements if I have a backlog?",
              "What is the rule for dropping a course?"]:
        st.markdown(f"- {q}")

if "chat" not in st.session_state:
    st.session_state.chat = []

for msg in st.session_state.chat:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if q := st.chat_input("Ask about IITH academic or placement rules..."):
    st.session_state.chat.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        with st.spinner("Searching the documents..."):
            res = answer(q)
        text = res["answer"]
        if res["sources"]:
            text += "\n\n**Sources:** " + ", ".join(f"{s['file']} (p. {s['page']})" for s in res["sources"])
        st.markdown(text)
        for s in res["sources"]:
            with st.expander(f"📄 {s['file']} — page {s['page']}  (similarity {s['score']})"):
                st.write(s["snippet"] + "...")
    st.session_state.chat.append({"role": "assistant", "content": text})
