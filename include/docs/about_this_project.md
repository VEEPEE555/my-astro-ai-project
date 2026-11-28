# About this RAG project

This project is a local retrieval-augmented generation (RAG) stack orchestrated by Apache Airflow.
It replaces an earlier n8n workflow.

## Components

- **Ollama** runs the language models locally. `llama3.2` generates answers and
  `nomic-embed-text` creates 768-dimensional embeddings.
- **Qdrant** is the vector database. Document chunks are stored in the `rag_docs` collection.
- **Postgres** stores ingestion metadata (`rag_documents`) and a log of questions and answers (`rag_queries`).
- **Open WebUI** is the chat interface. A custom pipe function queries Qdrant and Ollama directly.
- **Airflow** orchestrates ingestion with the `rag_ingest` DAG and batch questions with the `rag_query` DAG.

## How to add documents

Drop `.md`, `.txt` or `.pdf` files into `include/docs/` and trigger the `rag_ingest` DAG.
Unchanged files are skipped, changed files are re-embedded, and deleted files are purged.
