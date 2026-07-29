"""Academic RAG Teaching & Research Assistant.

Streamlit application for uploading academic documents, indexing them with
Gemini embeddings in MySQL, and answering questions with cited retrieved
context using Gemini Flash.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import mysql.connector
import numpy as np
import streamlit as st
from docx import Document as DocxDocument
from dotenv import load_dotenv
from google import genai
from mysql.connector import Error
from pypdf import PdfReader

APP_TITLE = "Academic RAG Teaching & Research Assistant"
SUPPORTED_TYPES = {"pdf", "docx", "txt"}
DEFAULT_CHUNK_SIZE = 1200
DEFAULT_CHUNK_OVERLAP = 180
TOP_K_DEFAULT = 6
ENV_FILE_CANDIDATES = (".env", ".env.example", ".venv/.env", ".venv/.env.example")

ACADEMIC_ACTIONS = [
    "Summarize chapter", "Explain concept", "Generate lecture notes", "Generate MCQs",
    "Generate viva questions", "Create assignment questions", "Extract formulas",
    "Explain algorithms", "Extract references", "Summarize research paper",
    "Compare two research papers", "Find definitions", "Find important points",
    "Generate quiz", "Generate presentation outline", "Generate lab experiment summary",
    "Generate programming exercises",
]

@dataclass
class RetrievedChunk:
    document_id: int
    title: str
    file_name: str
    chunk_index: int
    content: str
    similarity: float


def load_environment_files() -> list[Path]:
    """Load local dotenv files, including common beginner locations.

    The application prefers real environment variables, then values from .env, and
    finally .env.example files. Supporting .venv/.env.example keeps the app
    usable when users place the sample file inside their virtual environment.
    """
    loaded: list[Path] = []
    for relative_path in ENV_FILE_CANDIDATES:
        path = Path(relative_path)
        if path.exists():
            load_dotenv(path, override=False)
            loaded.append(path)
    return loaded


def get_env(name: str, default: str = "") -> str:
    env_value = os.getenv(name)
    if env_value is not None:
        return env_value
    try:
        secret_value = st.secrets.get(name)
    except (AttributeError, FileNotFoundError, KeyError):
        secret_value = None
    return str(secret_value) if secret_value is not None else default


def require_google_api_key() -> str | None:
    api_key = get_env("GOOGLE_API_KEY").strip()
    if api_key and not api_key.startswith("your_"):
        return api_key
    st.error(
        "Google Gemini API key is missing. Add GOOGLE_API_KEY to a .env file "
        "in the project root, Streamlit secrets, your shell environment, or "
        ".venv/.env.example, then rerun the app."
    )
    return None


def mysql_config() -> dict[str, Any]:
    return {
        "host": get_env("MYSQL_HOST", "localhost"),
        "port": int(get_env("MYSQL_PORT", "3306")),
        "user": get_env("MYSQL_USER", "root"),
        "password": get_env("MYSQL_PASSWORD", ""),
        "database": get_env("MYSQL_DATABASE", "academic_rag"),
        "charset": "utf8mb4",
        "collation": "utf8mb4_unicode_ci",
    }


def connect_db(database: bool = True):
    cfg = mysql_config()
    if not database:
        cfg.pop("database", None)
    return mysql.connector.connect(**cfg)


def initialize_database() -> None:
    cfg = mysql_config()
    server_cfg = cfg.copy(); db_name = server_cfg.pop("database")
    with mysql.connector.connect(**server_cfg) as conn:
        cur = conn.cursor()
        cur.execute(f"CREATE DATABASE IF NOT EXISTS `{db_name}` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
        conn.commit()
    with connect_db() as conn:
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id INT AUTO_INCREMENT PRIMARY KEY,
                title VARCHAR(255) NOT NULL,
                file_name VARCHAR(255) NOT NULL,
                file_type VARCHAR(16) NOT NULL,
                file_hash CHAR(64) NOT NULL UNIQUE,
                upload_date DATETIME NOT NULL,
                total_chars INT NOT NULL DEFAULT 0,
                chunk_count INT NOT NULL DEFAULT 0
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id INT AUTO_INCREMENT PRIMARY KEY,
                document_id INT NOT NULL,
                chunk_index INT NOT NULL,
                content MEDIUMTEXT NOT NULL,
                embedding JSON NOT NULL,
                created_at DATETIME NOT NULL,
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE,
                INDEX idx_document_chunk (document_id, chunk_index)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS chat_history (
                id INT AUTO_INCREMENT PRIMARY KEY,
                role VARCHAR(32) NOT NULL,
                content MEDIUMTEXT NOT NULL,
                created_at DATETIME NOT NULL
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """)
        conn.commit()


def genai_client() -> genai.Client | None:
    api_key = require_google_api_key()
    if not api_key:
        return None
    return genai.Client(api_key=api_key)


def embed_text(text: str) -> list[float]:
    model = get_env("GEMINI_EMBEDDING_MODEL", "text-embedding-004")
    client = genai_client()
    if client is None:
        raise RuntimeError("GOOGLE_API_KEY is required before documents can be processed.")
    response = client.models.embed_content(model=model, contents=text)
    embedding = response.embeddings[0].values
    return [float(v) for v in embedding]


def generate_answer(question: str, chunks: list[RetrievedChunk]) -> str:
    context = "\n\n".join(
        f"[Source {i}: {c.file_name}, chunk {c.chunk_index + 1}]\n{c.content}"
        for i, c in enumerate(chunks, start=1)
    )
    prompt = f"""
You are a professional AI-powered Faculty Teaching and Research Assistant.
Answer ONLY from the retrieved context. Never use unsupported outside knowledge.
If the answer is unavailable, reply exactly: The answer is not available in the uploaded documents.
Always cite sources inline using [Source N]. Preserve useful Markdown, tables, code blocks, and LaTeX.

Retrieved context:
{context}

Question or academic task:
{question}
"""
    model = get_env("GEMINI_FLASH_MODEL", "gemini-1.5-flash")
    client = genai_client()
    if client is None:
        return "The answer is not available in the uploaded documents."
    response = client.models.generate_content(model=model, contents=prompt)
    return response.text or "The answer is not available in the uploaded documents."


def extract_text(uploaded_file) -> str:
    suffix = Path(uploaded_file.name).suffix.lower().lstrip(".")
    data = uploaded_file.getvalue()
    if suffix == "txt":
        return data.decode("utf-8", errors="ignore")
    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{suffix}") as tmp:
        tmp.write(data); tmp_path = tmp.name
    try:
        if suffix == "pdf":
            return "\n".join(page.extract_text() or "" for page in PdfReader(tmp_path).pages)
        if suffix == "docx":
            doc = DocxDocument(tmp_path)
            return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    finally:
        os.unlink(tmp_path)
    raise ValueError(f"Unsupported file type: {suffix}")


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    clean = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    chunks: list[str] = []
    start = 0
    while start < len(clean):
        end = min(start + size, len(clean))
        chunks.append(clean[start:end])
        if end == len(clean): break
        start = max(0, end - overlap)
    return chunks


def save_document(uploaded_file, text: str, chunks: list[str]) -> int:
    file_hash = hashlib.sha256(uploaded_file.getvalue()).hexdigest()
    with connect_db() as conn:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO documents (title,file_name,file_type,file_hash,upload_date,total_chars,chunk_count) VALUES (%s,%s,%s,%s,%s,%s,%s)",
            (Path(uploaded_file.name).stem, uploaded_file.name, Path(uploaded_file.name).suffix.lstrip('.').lower(), file_hash, datetime.utcnow(), len(text), len(chunks)),
        )
        doc_id = cur.lastrowid
        for index, chunk in enumerate(chunks):
            cur.execute(
                "INSERT INTO chunks (document_id,chunk_index,content,embedding,created_at) VALUES (%s,%s,%s,%s,%s)",
                (doc_id, index, chunk, json.dumps(embed_text(chunk)), datetime.utcnow()),
            )
        conn.commit()
        return int(doc_id)


def fetch_documents() -> list[dict[str, Any]]:
    with connect_db() as conn:
        cur = conn.cursor(dictionary=True)
        cur.execute("SELECT * FROM documents ORDER BY upload_date DESC")
        return list(cur.fetchall())


def delete_document(doc_id: int) -> None:
    with connect_db() as conn:
        cur = conn.cursor(); cur.execute("DELETE FROM documents WHERE id=%s", (doc_id,)); conn.commit()


def retrieve(question: str, scope: str, selected_doc: int | None, top_k: int) -> list[RetrievedChunk]:
    q_embedding = np.array(embed_text(question), dtype=np.float32)
    with connect_db() as conn:
        cur = conn.cursor(dictionary=True)
        sql = """
            SELECT c.document_id, d.title, d.file_name, c.chunk_index, c.content, c.embedding
            FROM chunks c JOIN documents d ON d.id = c.document_id
        """
        params: tuple[Any, ...] = ()
        if scope == "Selected Document" and selected_doc:
            sql += " WHERE c.document_id=%s"; params = (selected_doc,)
        cur.execute(sql, params)
        rows = cur.fetchall()
    scored: list[RetrievedChunk] = []
    for row in rows:
        emb = np.array(json.loads(row["embedding"]), dtype=np.float32)
        similarity = float(np.dot(q_embedding, emb) / (np.linalg.norm(q_embedding) * np.linalg.norm(emb) + 1e-9))
        scored.append(RetrievedChunk(row["document_id"], row["title"], row["file_name"], row["chunk_index"], row["content"], similarity))
    return sorted(scored, key=lambda c: c.similarity, reverse=True)[:top_k]


def answer_from_documents(prompt: str, scope: str, selected_doc: int | None, top_k: int, db_ready: bool) -> tuple[str, list[RetrievedChunk]]:
    """Retrieve relevant chunks and generate a grounded answer for a chat or tool prompt."""
    chunks = retrieve(prompt, scope, selected_doc, top_k) if db_ready else []
    if not chunks:
        return "The answer is not available in the uploaded documents.", chunks
    return generate_answer(prompt, chunks), chunks


def render_assistant_response(prompt: str, scope: str, selected_doc: int | None, top_k: int, db_ready: bool) -> None:
    """Run the RAG pipeline, render the answer, and store it in chat history."""
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Thinking with retrieved sources..."):
            answer, chunks = answer_from_documents(prompt, scope, selected_doc, top_k, db_ready)
        st.markdown(answer)
        with st.expander("Retrieved citations"):
            for i, chunk in enumerate(chunks, start=1):
                st.write(
                    f"Source {i}: {chunk.file_name}, chunk {chunk.chunk_index + 1}, "
                    f"similarity {chunk.similarity:.3f}"
                )
    st.session_state.messages.append({"role": "assistant", "content": answer})


def inject_css() -> None:
    st.markdown("""
    <style>
    .main .block-container {max-width: 1180px; padding-top: 1.5rem;}
    .rag-card {border: 1px solid #e7eaf0; border-radius: 18px; padding: 1rem; background: linear-gradient(180deg,#ffffff,#f8fafc); box-shadow: 0 8px 28px rgba(15,23,42,.06);}
    .status-dot {height: .7rem; width: .7rem; background: #22c55e; border-radius: 50%; display: inline-block; margin-right: .35rem;}
    .small-muted {color:#64748b; font-size:.9rem;}
    </style>
    """, unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="🎓", layout="wide")
    inject_css()
    loaded_env_files = load_environment_files()
    if "messages" not in st.session_state:
        st.session_state.messages = []
    try:
        initialize_database()
        db_ready = True
    except Error as exc:
        db_ready = False
        st.error(f"MySQL connection failed: {exc}")

    with st.sidebar:
        st.markdown("# 🎓 Academic RAG")
        st.markdown('<span class="status-dot"></span>Faculty-ready document assistant', unsafe_allow_html=True)
        if loaded_env_files:
            st.caption("Loaded config: " + ", ".join(str(path) for path in loaded_env_files))
        else:
            st.caption("No .env file found; using environment variables or Streamlit secrets.")
        st.divider()
        st.subheader("Upload documents")
        size = st.slider("Chunk size", 600, 2400, DEFAULT_CHUNK_SIZE, 100)
        overlap = st.slider("Chunk overlap", 50, 400, DEFAULT_CHUNK_OVERLAP, 10)
        uploaded = st.file_uploader("PDF, DOCX, or TXT", type=list(SUPPORTED_TYPES), accept_multiple_files=True)
        google_ready = bool(require_google_api_key())
        if st.button("Process uploads", use_container_width=True, disabled=not db_ready or not uploaded or not google_ready):
            progress = st.progress(0, text="Starting ingestion...")
            for i, file in enumerate(uploaded, start=1):
                with st.status(f"Indexing {file.name}", expanded=True):
                    text = extract_text(file)
                    chunks = chunk_text(text, size, overlap)
                    save_document(file, text, chunks)
                    st.write(f"Stored {len(chunks)} searchable chunks.")
                progress.progress(i / len(uploaded), text=f"Processed {i}/{len(uploaded)} documents")
            st.success("Upload complete. Refreshing knowledge base.")
            st.rerun()

        docs = fetch_documents() if db_ready else []
        st.subheader("Knowledge base")
        c1, c2 = st.columns(2)
        c1.metric("Documents", len(docs)); c2.metric("Chunks", sum(d["chunk_count"] for d in docs))
        if st.button("Refresh document list", use_container_width=True): st.rerun()
        scope = st.radio("Search scope", ["Entire Knowledge Base", "Selected Document"], horizontal=False)
        doc_labels = {f'{d["title"]} ({d["chunk_count"]} chunks)': d["id"] for d in docs}
        selected_label = st.selectbox("Selected document", list(doc_labels.keys()), disabled=not docs)
        selected_doc = doc_labels.get(selected_label) if selected_label else None
        top_k = st.slider("Retrieved sources", 3, 12, TOP_K_DEFAULT)
        with st.expander("Document management", expanded=True):
            for d in docs:
                st.markdown(f"**{d['file_name']}**  \n<span class='small-muted'>{d['file_type'].upper()} • {d['chunk_count']} chunks • {d['upload_date']}</span>", unsafe_allow_html=True)
                if st.button("Delete", key=f"delete-{d['id']}"):
                    delete_document(d["id"]); st.rerun()

    st.title("🎓 AI-Powered Teaching & Research Assistant")
    st.caption("Ask questions from uploaded lecture notes, research papers, regulations, lab manuals, textbooks, reports, PDFs, DOCX, and TXT files.")
    tab_chat, tab_actions, tab_sources, tab_settings = st.tabs(["Chat", "Academic tools", "Sources", "Settings"])

    with tab_chat:
        left, right = st.columns([3, 1])
        with right:
            if st.button("Clear chat", use_container_width=True):
                st.session_state.messages = []; st.rerun()
            st.info(f"Scope: {scope}\n\nTop sources: {top_k}")
        with left:
            for msg in st.session_state.messages:
                with st.chat_message(msg["role"]): st.markdown(msg["content"])
            pending_prompt = st.session_state.pop("pending_prompt", None)
            prompt = pending_prompt or st.chat_input("Ask from your uploaded academic documents...")
            if prompt:
                render_assistant_response(prompt, scope, selected_doc, top_k, db_ready)

    with tab_actions:
        st.markdown("### Academic quick actions")
        st.caption("Choose an action and optionally add a topic, chapter, paper title, or instructions. The app will run the RAG pipeline automatically; you do not need to copy and paste the prompt.")
        action_detail = st.text_input("Optional focus", placeholder="Example: Unit 2 neural networks, Chapter 4, or Paper A vs Paper B")
        cols = st.columns(3)
        for idx, action in enumerate(ACADEMIC_ACTIONS):
            if cols[idx % 3].button(action, use_container_width=True):
                detail = f" Focus on: {action_detail}." if action_detail else ""
                st.session_state.pending_prompt = f"{action} using the uploaded documents.{detail}"
                st.success(f"Running: {action}. Open the Chat tab to view the answer.")
                st.rerun()

    with tab_sources:
        st.markdown("### Document statistics and metadata")
        if docs: st.dataframe(docs, use_container_width=True, hide_index=True)
        else: st.warning("Upload documents to build your searchable academic knowledge base.")

    with tab_settings:
        st.markdown("### Provider settings")
        st.write("Current implementation uses Google Gemini embeddings and Gemini Flash. The provider abstraction is ready for later Groq, OpenAI, and Ollama integrations.")
        st.code("GOOGLE_API_KEY, GEMINI_EMBEDDING_MODEL, GEMINI_FLASH_MODEL, MYSQL_*", language="bash")
        st.info("Recommended: copy .env.example to .env in the project root. For your current setup, .venv/.env.example is also loaded for compatibility.")

if __name__ == "__main__":
    main()
