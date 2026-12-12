"""Gradio UI for "Chat with Your Documents" (PDF Q&A bot). Run with:  python app.py"""
import os
import uuid

import gradio as gr

import rag_core as rag

SOURCES_MARK = "\n\n---\n📄 **Sources:** "


def _as_text(content) -> str:
    """Chatbot message content is normally a string, but be tolerant of content-part lists."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content)


def _prior_turns(history: list[dict]) -> list[tuple[str, str]]:
    """Turn chatbot messages into [(role, text)], dropping the sources footer."""
    turns = []
    for m in history:
        text = _as_text(m["content"]).split(SOURCES_MARK)[0].strip()
        if text and not text.startswith("🔎"):
            turns.append((m["role"], text))
    return turns


# --------------------------------------------------------------------------- #
# Event handlers
# --------------------------------------------------------------------------- #
def index_documents(files, state, progress=gr.Progress()):
    if not files:
        return state, "⚠️ Choose at least one PDF first.", gr.update()
    state = state or {"ns": uuid.uuid4().hex, "docs": []}
    paths = [getattr(f, "name", f) for f in files]
    try:
        summary = rag.ingest_pdfs(paths, state["ns"], on_progress=lambda frac, msg: progress(frac, desc=msg))
    except Exception as exc:
        return state, f"⚠️ Indexing failed: {exc}", gr.update()

    lines = []
    for name, info in summary.items():
        if info["chunks"] == 0:
            lines.append(f"⚠️ **{name}** — no selectable text found (scanned PDF?)")
        else:
            lines.append(f"✅ **{name}** — {info['pages']} pages, {info['chunks']} chunks")
            if name not in state["docs"]:
                state["docs"].append(name)
    status = "\n\n".join(lines) + "\n\nReady — ask a question!"
    return state, status, gr.update(choices=state["docs"], value=state["docs"])


def chat(message, history, state, use_rewrite, use_rerank, selected):
    history = list(history or [])
    if not message or not message.strip():
        yield history, "", gr.update()
        return
    if not state or not state["docs"]:
        history += [
            {"role": "user", "content": message},
            {"role": "assistant", "content": "Please upload and index a PDF first (left panel)."},
        ]
        yield history, "", gr.update()
        return

    prior = _prior_turns(history)
    history += [
        {"role": "user", "content": message},
        {"role": "assistant", "content": "🔎 Searching your documents..."},
    ]
    yield history, "", gr.update()

    try:
        # None = search all documents; otherwise only the ticked ones
        sources = selected if selected and len(selected) < len(state["docs"]) else None
        standalone, hits = rag.search(
            message, prior, state["ns"], sources=sources,
            use_rewrite=use_rewrite, use_rerank=use_rerank,
        )
        passages = rag.format_passages(hits)
        if standalone != message:
            passages = f"*Search query used:* `{standalone}`\n\n" + passages
        if not hits:
            history[-1]["content"] = "I couldn't find anything in the selected documents."
            yield history, "", passages
            return

        answer = ""
        for piece in rag.stream_answer(standalone, hits):
            answer += piece
            history[-1]["content"] = answer
            yield history, "", passages
        # history[-1]["content"] = answer + SOURCES_MARK + rag.format_sources(hits)
        text = answer.lower().replace("’", "'")
        if "couldn't find" in text or "could not find" in text:
            history[-1]["content"] = answer          # refusal: no Sources footer
        else:
            history[-1]["content"] = answer + SOURCES_MARK + rag.format_sources(hits)
        yield history, "", passages
    except Exception as exc:
        history[-1]["content"] = f"⚠️ Something went wrong: {exc}"
        yield history, "", gr.update()


def clear_all(state):
    if state:
        rag.clear_namespace(state["ns"])
    return None, [], "No documents indexed yet.", gr.update(choices=[], value=[]), "", None


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #
def make_chatbot():
    try:
        return gr.Chatbot(type="messages", height=520, label="Conversation")
    except TypeError:  # newer Gradio versions only use the "messages" format and drop this argument
        return gr.Chatbot(height=520, label="Conversation")


with gr.Blocks(title="Chat with Your Documents") as demo:
    state = gr.State(None)  # per-user: {"ns": pinecone namespace, "docs": [file names]}

    gr.Markdown(
        "# 📚 Chat with Your Documents\n"
        "Upload PDFs (papers, manuals, contracts), then ask questions. "
        "Every answer cites the file and page it came from."
    )
    with gr.Row():
        with gr.Column(scale=1):
            files = gr.File(label="Upload PDFs", file_count="multiple", file_types=[".pdf"])
            index_btn = gr.Button("Index documents", variant="primary")
            status = gr.Markdown("No documents indexed yet.")
            doc_filter = gr.CheckboxGroup(label="Search in these documents", choices=[], value=[])
            with gr.Accordion("Advanced retrieval", open=False):
                use_rewrite = gr.Checkbox(value=True, label="Query rewriting (understands follow-up questions)")
                use_rerank = gr.Checkbox(value=True, label="LLM re-ranking (better passage selection)")
            clear_btn = gr.Button("Clear documents and chat")
        with gr.Column(scale=2):
            chatbot = make_chatbot()
            with gr.Row():
                box = gr.Textbox(placeholder="Ask a question about your documents...",
                                 show_label=False, scale=5)
                ask_btn = gr.Button("Ask", variant="primary", scale=1)
            with gr.Accordion("Retrieved passages (what the answer was based on)", open=False):
                passages_md = gr.Markdown()

    index_btn.click(index_documents, [files, state], [state, status, doc_filter])
    chat_inputs = [box, chatbot, state, use_rewrite, use_rerank, doc_filter]
    chat_outputs = [chatbot, box, passages_md]
    box.submit(chat, chat_inputs, chat_outputs)
    ask_btn.click(chat, chat_inputs, chat_outputs)
    clear_btn.click(clear_all, [state], [state, chatbot, status, doc_filter, passages_md, files])


if __name__ == "__main__":
    missing = rag.missing_keys()
    if missing:
        print(f"WARNING: missing in .env: {', '.join(missing)}")
    demo.launch(share=os.getenv("GRADIO_SHARE") == "1")