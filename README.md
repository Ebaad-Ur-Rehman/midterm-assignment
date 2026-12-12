# Chat with Your Documents (PDF Q&A Bot)

A RAG chatbot: upload PDFs, ask questions, get answers that cite the **file and page**.

**Stack:** Gradio (UI) · Groq (LLM) · Gemini `gemini-embedding-001` (embeddings) · Pinecone (vector DB)

## Run it (Windows / PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env      # then paste your 3 API keys into .env
python app.py               # opens at http://127.0.0.1:7860
```

Set `GRADIO_SHARE=1` in `.env` to get a temporary public link for demos.

## How it works

| Step | What happens | Course module |
|------|--------------|---------------|
| 1 | Each PDF is read page by page (`pypdf`) and split into ~1000-character overlapping chunks. Every chunk remembers its file and page. | 7 |
| 2 | Chunks are embedded with Gemini and stored in Pinecone (one namespace per user session). | 5, 6 |
| 3 | A question is rewritten into a standalone query using the chat history (so "what about the second one?" works). | 9 |
| 4 | Top 8 chunks are retrieved, then an LLM re-ranks them and keeps the best 4. Optionally filter by document. | 7, 9 |
| 5 | The chunks are injected into a prompt that tells the model to answer only from them and cite `[file.pdf, p.N]`. | 3, 8 |

The UI shows the streamed answer, a sources line, and a panel with the exact passages used.

## Files

- `app.py` — Gradio interface
- `rag_core.py` — the whole RAG pipeline
- `.env.example` — template for API keys (keep your real `.env` out of GitHub)

## Limitations

- Scanned PDFs (images only) have no text to extract; OCR is not included.
- Page numbers are the PDF's physical page numbers, not the numbers printed on the pages.
- Free-tier API rate limits can slow down large PDFs; indexing retries automatically.