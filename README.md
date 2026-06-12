# RAG Assistant

A local document chatbot. Upload your PDFs, notes, or text files and ask questions across all of them. No API keys, no cloud, everything runs on your machine.

Built this to actually understand how RAG works end to end, not just call a library and move on.

---

## What it does

- Upload multiple documents through a web UI
- Ask questions in plain English and get answers grounded in your documents
- Every answer shows which file it came from
- Conversation memory so follow-up questions work naturally
- Runs fully offline once the embedding model is downloaded

## How it works

There are two phases.

**Indexing** — your documents get split into 500-character chunks, each chunk gets converted into a vector (a list of numbers that captures its meaning) using a local embedding model, and those vectors get stored in ChromaDB on your machine.

**Querying** — when you ask a question, it gets embedded the same way, ChromaDB finds the 3 most similar chunks, and those chunks get passed to a local LLM along with your question. The model answers using only what's in your documents.

No hallucination from training data. If the answer isn't in your documents, it says so.

## Stack

| Component | Tool | Why |
|---|---|---|
| UI | Streamlit | fastest way to get a working web interface |
| LLM | Ollama + Llama 3.2 | runs locally, no API cost |
| Embeddings | all-MiniLM-L6-v2 | small, fast, free |
| Vector DB | ChromaDB | no setup, runs in memory |
| PDF parsing | pypdf | lightweight, no dependencies |

Zero LangChain. Wrote the chunking, retrieval, and memory logic from scratch so I actually understood what was happening.

## Setup

**Requirements:** Python 3.10+, [Ollama](https://ollama.com) installed

```bash
# Clone and set up environment
git clone https://github.com/yourusername/rag-assistant
cd rag-assistant
python -m venv venv
source venv/Scripts/activate  # Windows Git Bash
# source venv/bin/activate    # Mac/Linux

# Install dependencies
pip install -r requirements.txt

# Pull the local LLM (one time, ~2GB)
ollama pull llama3.2

# Run
streamlit run app.py
```

Then open the browser tab that appears, upload a document from the sidebar, and start asking questions.

## What I learned

- How vector similarity search actually works — your question and your documents live in the same mathematical space, retrieval is just finding nearest neighbors
- Why chunking strategy matters — chunk too large and retrieval gets noisy, chunk too small and you lose context
- How conversation memory works without a framework — just appending to a message list and passing it with every request
- Why retrieval quality depends on how you phrase your question, not just what's in the document

## Project structure

```
rag-assistant/
├── app.py            # full application
├── requirements.txt
├── README.md
└── docs/             # put your documents here (gitignored)
```
