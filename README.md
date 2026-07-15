# Academic RAG Teaching & Research Assistant

A professional Streamlit Retrieval-Augmented Generation (RAG) application for universities. Faculty, researchers, and students can upload academic documents and ask questions that are answered only from the uploaded knowledge base with citations.

## Features

- Upload and index PDF, DOCX, and TXT documents.
- Query one selected document or the entire knowledge base.
- Google Gemini embeddings and Gemini Flash answer generation.
- MySQL persistence for document metadata, chunks, embeddings, and chat history.
- Source-grounded prompt that refuses to answer when content is unavailable.
- Streamlit interface with chat, sidebar document management, tabs, cards, metrics, progress, settings, and academic quick actions.
- Academic workflows: summaries, MCQs, viva questions, assignments, formulas, algorithms, references, quizzes, lecture notes, lab summaries, and more.

## Setup

1. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Create a MySQL database:

```sql
CREATE DATABASE academic_rag CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
```

3. Configure environment variables. Copy `.env.example` to `.env` or set the same values in your shell.

4. Run the app:

```bash
streamlit run app.py
```

The application creates the required MySQL tables automatically on startup.

## Notes

- Answers are generated only from retrieved document chunks.
- If retrieved context does not contain the answer, the assistant is instructed to say: `The answer is not available in the uploaded documents.`
- Embeddings are stored as JSON arrays in MySQL for portability. For large deployments, use a vector database or MySQL vector-capable extension.
