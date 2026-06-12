import os
import streamlit as st
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
import ollama
import pypdf

# ── PAGE CONFIG ───────────────────────────────────────────────────────────
st.set_page_config(page_title="RAG Assistant", page_icon="🧠", layout="centered")
st.title("🧠 RAG Assistant")
st.caption("Chat with your documents — 100% local, no API keys")

# ── HELPERS ───────────────────────────────────────────────────────────────

def load_documents(docs_path="./docs"):
    documents = []
    for filename in os.listdir(docs_path):
        full_path = os.path.join(docs_path, filename)
        if filename.endswith((".txt", ".md")):
            with open(full_path, "r", encoding="utf-8") as f:
                documents.append({"text": f.read(), "source": filename})
        elif filename.endswith(".pdf"):
            reader = pypdf.PdfReader(full_path)
            text = "\n".join(p.extract_text() or "" for p in reader.pages)
            documents.append({"text": text, "source": filename})
    return documents


def chunk_text(text, source, chunk_size=500, overlap=100):
    chunks, start = [], 0
    while start < len(text):
        chunks.append({"text": text[start:start + chunk_size], "source": source})
        start += chunk_size - overlap
    return chunks


def get_chroma_client():
    """Return a single EphemeralClient stored in session state."""
    if "chroma_client" not in st.session_state:
        st.session_state.chroma_client = chromadb.EphemeralClient()
    return st.session_state.chroma_client


def build_vectorstore(documents):
    embedding_fn = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    client = get_chroma_client()

    # Wipe existing collection so uploads always get a fresh index
    try:
        client.delete_collection("rag_docs")
    except Exception:
        pass

    collection = client.create_collection("rag_docs", embedding_function=embedding_fn)

    all_chunks = [chunk for doc in documents for chunk in chunk_text(doc["text"], doc["source"])]

    if all_chunks:
        collection.add(
            documents=[c["text"] for c in all_chunks],
            metadatas=[{"source": c["source"]} for c in all_chunks],
            ids=[f"chunk_{i}" for i in range(len(all_chunks))],
        )

    return collection


def retrieve(collection, question, k=3):
    results = collection.query(query_texts=[question], n_results=k)
    return results["documents"][0], [m["source"] for m in results["metadatas"][0]]


def ask(collection, question, chat_history):
    chunks, sources = retrieve(collection, question)
    context = "\n\n".join(chunks)

    messages = chat_history + [
        {
            "role": "user",
            "content": (
                "Answer using ONLY the context below. "
                "If the answer isn't there, say 'I don't know based on the documents.'\n\n"
                f"Context:\n{context}\n\n"
                f"Question: {question}"
            ),
        }
    ]

    response = ollama.chat(model="llama3.2", messages=messages)
    return response["message"]["content"], list(set(sources))


# ── SIDEBAR — FILE UPLOAD ─────────────────────────────────────────────────

st.sidebar.header("📂 Your Documents")
uploaded_files = st.sidebar.file_uploader(
    "Upload .txt, .md, or .pdf files",
    type=["txt", "md", "pdf"],
    accept_multiple_files=True,
)

if uploaded_files:
    os.makedirs("./docs", exist_ok=True)
    for f in uploaded_files:
        with open(f"./docs/{f.name}", "wb") as out:
            out.write(f.getbuffer())
    st.sidebar.success(f"✅ {len(uploaded_files)} file(s) ready")

    # Clear stale session so vectorstore rebuilds with new files
    for key in ("collection", "messages", "chat_history"):
        st.session_state.pop(key, None)

# ── BUILD VECTORSTORE (once per session or after new upload) ──────────────

if "collection" not in st.session_state:
    docs_exist = os.path.exists("./docs") and any(
        f.endswith((".txt", ".md", ".pdf")) for f in os.listdir("./docs")
    )
    if docs_exist:
        with st.spinner("Indexing your documents..."):
            docs = load_documents()
            st.session_state.collection = build_vectorstore(docs)
            st.session_state.chat_history = []
            st.session_state.messages = []
        st.sidebar.info(f"📚 {len(docs)} document(s) indexed")
    else:
        st.info("👈 Upload documents from the sidebar to get started.")
        st.stop()

# ── CHAT UI ───────────────────────────────────────────────────────────────

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg:
            st.caption(f"📄 Sources: {', '.join(msg['sources'])}")

if question := st.chat_input("Ask something about your documents..."):
    # Show user message
    with st.chat_message("user"):
        st.markdown(question)
    st.session_state.messages.append({"role": "user", "content": question})

    # Generate and show answer
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer, sources = ask(
                st.session_state.collection,
                question,
                st.session_state.chat_history,
            )
        st.markdown(answer)
        st.caption(f"📄 Sources: {', '.join(sources)}")

    # Persist to history
    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
    st.session_state.chat_history.append({"role": "user", "content": question})
    st.session_state.chat_history.append({"role": "assistant", "content": answer})