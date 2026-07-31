"""Streamlit UI for the Upwork API Support Bot.

Run from the project root:  streamlit run app.py
"""
from __future__ import annotations

import html
import time

import streamlit as st
from openai import APIConnectionError, APIError, RateLimitError

from src import llm, rag
from src.config import CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL, LLM_MODEL, TOP_K

st.set_page_config(
    page_title="Upwork API Support Bot",
    page_icon="📘",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading vector store...")
def get_vectorstore():
    return rag.load_vectorstore()


EXAMPLE_QUESTIONS = [
    "What is the rate limit for the Upwork API?",
    "How long is an OAuth access token valid for?",
    "Can I use a Client Credentials Grant to access a user's private contract details?",
    "Who can create subscriptions on the Upwork API?",
]


def init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None


def apply_custom_css() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(135deg, #07111f 0%, #111827 45%, #0f172a 100%);
        }
        .block-container {
            padding-top: 0.8rem;
            padding-bottom: 2rem;
            max-width: 1240px;
        }
        [data-testid="stSidebar"] {
            background: rgba(2, 8, 23, 0.94);
            border-right: 1px solid rgba(148, 163, 184, 0.18);
        }
        .hero-card {
            background: linear-gradient(135deg, rgba(37, 99, 235, 0.24), rgba(6, 182, 212, 0.16));
            border: 1px solid rgba(125, 211, 252, 0.32);
            border-radius: 24px;
            padding: 1.3rem 1.4rem;
            margin-bottom: 1rem;
            box-shadow: 0 20px 50px rgba(2, 8, 23, 0.28);
        }
        .pill {
            display: inline-block;
            padding: 0.32rem 0.7rem;
            margin: 0.2rem 0.35rem 0.2rem 0;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.08);
            color: #e2e8f0;
            font-size: 0.82rem;
            border: 1px solid rgba(148, 163, 184, 0.2);
        }
        .demo-banner {
            background: linear-gradient(90deg, rgba(16, 185, 129, 0.18), rgba(59, 130, 246, 0.14));
            border: 1px solid rgba(110, 231, 183, 0.25);
            border-radius: 18px;
            padding: 0.95rem 1rem;
            margin-bottom: 0.9rem;
            color: #f8fafc;
        }
        .info-card {
            background: rgba(15, 23, 42, 0.76);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 16px;
            padding: 0.95rem 1rem;
            min-height: 140px;
            margin-bottom: 0.6rem;
        }
        .chat-bubble-user {
            background: linear-gradient(135deg, #2563eb, #3b82f6);
            color: white;
            padding: 0.85rem 1rem;
            border-radius: 16px 16px 4px 16px;
            margin: 0.45rem 0 0.25rem 0;
            box-shadow: 0 8px 24px rgba(37, 99, 235, 0.24);
        }
        .chat-bubble-assistant {
            background: rgba(255, 255, 255, 0.06);
            color: #f8fafc;
            padding: 0.85rem 1rem;
            border-radius: 16px 16px 16px 4px;
            margin: 0.45rem 0 0.25rem 0;
            border: 1px solid rgba(148, 163, 184, 0.2);
        }
        div[data-testid="stExpander"] details {
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.18);
            padding: 0.25rem 0.4rem;
        }
        div[data-testid="stButton"] > button {
            border-radius: 999px;
            border: 1px solid rgba(148, 163, 184, 0.24);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    st.markdown(
        """
        <div class="hero-card">
            <div style="display:flex; flex-wrap:wrap; gap:0.6rem; align-items:center; margin-bottom:0.4rem;">
                <span class="pill">Grounded answers</span>
                <span class="pill">Official docs only</span>
                <span class="pill">Live reasoning trace</span>
            </div>
            <h1 style="margin:0 0 0.3rem 0; font-size: 2rem;">Upwork API Support Assistant</h1>
            <p style="margin:0; color:#cbd5e1; font-size: 1rem;">A polished RAG demo that answers developer questions from the indexed Upwork API documentation with clear, source-backed responses.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_demo_overview() -> None:
    st.markdown(
        """
        <div class="demo-banner">
            <strong>Presentation-ready flow:</strong> the bot ingests documentation, retrieves the most relevant context, and generates grounded answers in real time.
        </div>
        """,
        unsafe_allow_html=True,
    )

    cols = st.columns(3, gap="medium")
    cards = [
        ("📚", "1. Ingest docs", "The project loads the official Upwork API documentation into a vector store for semantic retrieval."),
        ("🔎", "2. Retrieve context", "Relevant chunks are pulled from the indexed docs before the model answers the question."),
        ("🤖", "3. Generate answer", "The assistant responds with grounded text and shows the retrieved sources used for the answer."),
    ]
    for col, (icon, title, body) in zip(cols, cards):
        with col:
            st.markdown(
                f"<div class='info-card'><div style='font-size:1.35rem; margin-bottom:0.25rem;'>{icon}</div><h4 style='margin:0.15rem 0 0.25rem 0;'>{title}</h4><p style='margin:0; color:#cbd5e1;'>{body}</p></div>",
                unsafe_allow_html=True,
            )


def render_chat_message(role: str, content: str, metadata: dict | None = None) -> None:
    bubble_class = "chat-bubble-user" if role == "user" else "chat-bubble-assistant"
    escaped_content = html.escape(content).replace("\n", "<br>")
    st.markdown(
        f"<div class='{bubble_class}'><strong>{'You' if role == 'user' else 'Assistant'}</strong><br>{escaped_content}</div>",
        unsafe_allow_html=True,
    )
    if metadata:
        if role == "assistant":
            st.caption(
                f"⏱ {metadata['latency']:.2f} s · top-{len(metadata['chunks'])} retrieval"
            )
        else:
            st.caption("Sent")


def render_sources(chunks) -> None:
    with st.expander(f"Sources ({len(chunks)} retrieved chunks)"):
        for i, chunk in enumerate(chunks, 1):
            page = chunk.metadata.get("page", "?")
            st.markdown(f"**Chunk {i}** · `page {page}`")
            st.code(chunk.page_content, language="text")


def render_empty_state() -> None:
    render_demo_overview()

    col_a, col_b = st.columns([1.1, 0.9], gap="large")
    with col_a:
        st.markdown(
            """
            <div class='info-card'>
                <h4 style='margin-top:0;'>What you can ask</h4>
                <ul style='margin:0.25rem 0 0 1rem; color:#cbd5e1; line-height:1.7;'>
                    <li>OAuth and token validity</li>
                    <li>Rate limits and scopes</li>
                    <li>Subscription and contract rules</li>
                    <li>Endpoint behavior and policy details</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_b:
        st.markdown(
            """
            <div class='info-card'>
                <h4 style='margin-top:0;'>Demo tips</h4>
                <ul style='margin:0.25rem 0 0 1rem; color:#cbd5e1; line-height:1.7;'>
                    <li>Ask specific questions for stronger retrieval</li>
                    <li>The bot answers only from the indexed docs</li>
                    <li>Use the sidebar prompts to showcase examples quickly</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


def answer_question(question: str, vectorstore) -> None:
    """Retrieve, stream the LLM answer, and append to chat history."""
    render_chat_message("user", question)
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("assistant"):
        with st.status("Thinking...", expanded=True) as status:
            st.write(f"🔎 **Searching docs** for: _{question}_")
            chunks = rag.retrieve(question, vectorstore)

            st.write(f"📄 **Retrieved top-{len(chunks)} chunks:**")
            for i, c in enumerate(chunks, 1):
                page = c.metadata.get("page", "?")
                preview = c.page_content.strip().replace("\n", " ")[:140]
                st.markdown(f"  {i}. `page {page}` — {preview}…")

            st.write("🤖 **Generating grounded answer** (streaming)...")
            status.update(label="Reasoning over retrieved context", state="running")

        placeholder = st.empty()
        try:
            start = time.perf_counter()
            buffer = ""
            for delta in llm.stream_answer(question, chunks):
                buffer += delta
                placeholder.markdown(buffer + "▌")
            elapsed = time.perf_counter() - start
            placeholder.markdown(buffer)
        except (APIConnectionError, RateLimitError, APIError) as exc:
            placeholder.error(f"LLM API call failed: {exc}")
            return
        except RuntimeError as exc:
            placeholder.error(str(exc))
            return

        st.caption(f"⏱ {elapsed:.2f} s · top-{len(chunks)} retrieval · streamed")
        render_sources(chunks)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": buffer,
            "latency": elapsed,
            "chunks": chunks,
        }
    )


# ---------- App ----------

apply_custom_css()
init_state()

with st.sidebar:
    st.header("📘 Upwork API Bot")
    st.write(
        "A retrieval-augmented assistant that answers developer questions about the "
        "Upwork API using only the official documentation."
    )

    st.markdown(
        f"<div class='pill'>Embeddings: {EMBEDDING_MODEL.split('/')[-1]}</div>"
        f"<div class='pill'>LLM: {LLM_MODEL.split('/')[-1]}</div>"
        f"<div class='pill'>Chunking: {CHUNK_SIZE} / {CHUNK_OVERLAP}</div>"
        f"<div class='pill'>Retrieval: top-{TOP_K}</div>",
        unsafe_allow_html=True,
    )

    st.subheader("Try a question")
    for i, q in enumerate(EXAMPLE_QUESTIONS):
        if st.button(q, key=f"ex_{i}", use_container_width=True):
            st.session_state.pending_question = q
            st.rerun()

    st.divider()
    if st.button("🗑 Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_question = None
        st.rerun()

render_header()

try:
    vectorstore = get_vectorstore()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

if not st.session_state.messages:
    render_empty_state()

for msg in st.session_state.messages:
    render_chat_message(msg["role"], msg["content"], metadata=msg if msg["role"] == "assistant" else None)
    if msg["role"] == "assistant":
        render_sources(msg["chunks"])

question = st.chat_input("Ask about OAuth, endpoints, scopes, rate limits...")
if st.session_state.pending_question:
    question = st.session_state.pending_question
    st.session_state.pending_question = None

if question and question.strip():
    answer_question(question.strip(), vectorstore)
