# DocuMind
Ask questions about a PDF with a local LLM (RAG). No paid API.

`PDF → pages → chunks → MiniLM embeddings → FAISS → top 4 → Ollama → cited answer`

## Run (Windows)
1. Install Python 3.10+ and Ollama (ollama.com), then: `ollama pull llama3.2:3b`
2. `python -m venv venv` then `venv\Scripts\activate`
3. `pip install -r requirements.txt`
4. `python app.py`, open http://127.0.0.1:5000

The first run downloads the embedding model. Test: `pip install reportlab`, `python test_rag.py`

## Limits
One PDF at a time, held in memory, for one local user. No OCR. Citations come from the model, so check them against the pages shown.
