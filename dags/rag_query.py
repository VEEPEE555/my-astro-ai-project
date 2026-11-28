"""
## RAG query

Answers a question using the `rag_docs` Qdrant collection and a local Ollama chat model.

1. `retrieve` - embed the question and fetch the top-k most similar chunks from Qdrant.
2. `generate` - ask the chat model to answer using only those chunks.
3. `log_answer` - store question, answer and sources in Postgres `rag_queries`.

Trigger with config, e.g. `{"question": "What is our refund policy?", "top_k": 4}`.
Good for testing, batch Q&A and evaluation; interactive chat goes through Open WebUI.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow.sdk import Param, dag, task

from include.rag.common import POSTGRES_CONN_ID

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions using ONLY the provided context. "
    "If the answer is not in the context, say you don't know. "
    "Cite sources as [source] after the sentences that use them."
)


@dag(
    dag_id="rag_query",
    schedule=None,
    start_date=datetime(2025, 1, 1),
    catchup=False,
    doc_md=__doc__,
    tags=["rag", "ollama", "qdrant"],
    params={
        "question": Param("What documents do you have?", type="string", minLength=3),
        "top_k": Param(4, type="integer", minimum=1, maximum=20),
        "min_score": Param(0.3, type="number", minimum=0, maximum=1, description="Drop chunks below this cosine similarity."),
    },
    default_args={
        "owner": "rag",
        "retries": 1,
        "retry_delay": timedelta(seconds=15),
    },
)
def rag_query():
    @task
    def retrieve(params: dict) -> list[dict]:
        from include.rag.common import embed, get_config, qdrant_client

        cfg = get_config()
        vector = embed([params["question"]], cfg.embed_model, kind="query")[0]
        hits = qdrant_client().query_points(
            collection_name=cfg.collection,
            query=vector,
            limit=int(params["top_k"]),
            score_threshold=float(params["min_score"]),
            with_payload=True,
        ).points

        results = [
            {
                "source": h.payload["source"],
                "chunk_index": h.payload["chunk_index"],
                "score": round(h.score, 4),
                "text": h.payload["text"],
            }
            for h in hits
        ]
        for r in results:
            print(f"{r['score']:.3f}  {r['source']}#{r['chunk_index']}")
        return results

    @task(execution_timeout=timedelta(minutes=10))
    def generate(params: dict, chunks: list[dict]) -> dict:
        from include.rag.common import chat, get_config

        cfg = get_config()
        question = params["question"]
        if not chunks:
            answer = "I couldn't find anything relevant in the ingested documents."
        else:
            context = "\n\n---\n\n".join(f"[{c['source']}]\n{c['text']}" for c in chunks)
            answer = chat(
                cfg.chat_model,
                SYSTEM_PROMPT,
                f"Context:\n{context}\n\nQuestion: {question}",
            )
        print(f"Q: {question}\n\nA: {answer}")
        return {
            "question": question,
            "answer": answer,
            "chat_model": cfg.chat_model,
            "sources": [{k: c[k] for k in ("source", "chunk_index", "score")} for c in chunks],
        }

    @task
    def log_answer(result: dict, run_id: str) -> None:
        import json

        from airflow.providers.postgres.hooks.postgres import PostgresHook

        PostgresHook(postgres_conn_id=POSTGRES_CONN_ID).run(
            """
            INSERT INTO rag_queries (question, answer, sources, chat_model, dag_run_id)
            VALUES (%s, %s, %s::jsonb, %s, %s)
            """,
            parameters=(
                result["question"],
                result["answer"],
                json.dumps(result["sources"]),
                result["chat_model"],
                run_id,
            ),
        )

    log_answer(generate(chunks=retrieve()))


rag_query()
