"""
## RAG ingestion

Loads documents from `include/docs/` (.md, .txt, .pdf), chunks them, embeds the chunks
with a local Ollama embedding model and upserts them into a Qdrant collection.

- Only new or changed files are re-embedded (SHA-256 tracked in Postgres `rag_documents`).
- Files removed from the folder are purged from Qdrant and Postgres.
- Point IDs are deterministic (file + chunk index), so reruns are idempotent.
- Emits the `rag_docs_collection` Asset when finished.

Trigger manually after dropping files into `include/docs/`. Set `force_reingest=true`
to re-embed everything (e.g. after changing the embedding model or chunk size).
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow.sdk import Asset, Param, dag, task

from include.rag.common import POSTGRES_CONN_ID, RAG_ASSET_NAME

rag_asset = Asset(name=RAG_ASSET_NAME)


@dag(
    dag_id="rag_ingest",
    schedule=None,
    start_date=datetime(2025, 1, 1),
    catchup=False,
    max_active_runs=1,
    doc_md=__doc__,
    tags=["rag", "ollama", "qdrant"],
    params={
        "force_reingest": Param(False, type="boolean", description="Re-embed all files, even unchanged ones."),
    },
    default_args={
        "owner": "rag",
        "retries": 2,
        "retry_delay": timedelta(seconds=30),
    },
)
def rag_ingest():
    @task
    def setup_stores() -> dict:
        """Create Postgres tables and the Qdrant collection if they don't exist."""
        from airflow.providers.postgres.hooks.postgres import PostgresHook
        from qdrant_client import models

        from include.rag.common import embed, get_config, qdrant_client

        cfg = get_config()

        PostgresHook(postgres_conn_id=POSTGRES_CONN_ID).run(
            """
            CREATE TABLE IF NOT EXISTS rag_documents (
                source       TEXT PRIMARY KEY,
                sha256       TEXT NOT NULL,
                chunks       INTEGER NOT NULL,
                embed_model  TEXT NOT NULL,
                ingested_at  TIMESTAMPTZ NOT NULL DEFAULT now()
            );
            CREATE TABLE IF NOT EXISTS rag_queries (
                id          BIGSERIAL PRIMARY KEY,
                question    TEXT NOT NULL,
                answer      TEXT,
                sources     JSONB,
                chat_model  TEXT,
                dag_run_id  TEXT,
                created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
            );
            """
        )

        # Probe the embedding model for its vector size (768 for nomic-embed-text)
        dim = len(embed(["dimension probe"], cfg.embed_model)[0])

        client = qdrant_client()
        if not client.collection_exists(cfg.collection):
            client.create_collection(
                collection_name=cfg.collection,
                vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
            )
            client.create_payload_index(
                collection_name=cfg.collection,
                field_name="source",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
        else:
            existing = client.get_collection(cfg.collection).config.params.vectors.size
            if existing != dim:
                raise ValueError(
                    f"Collection '{cfg.collection}' has vector size {existing}, but model "
                    f"'{cfg.embed_model}' produces {dim}. Use a new rag_collection Variable "
                    "or delete the collection."
                )
        return {"collection": cfg.collection, "dim": dim}

    @task
    def plan_ingest(params: dict) -> list[dict]:
        """Return the files that are new or changed since the last ingest."""
        from airflow.providers.postgres.hooks.postgres import PostgresHook

        from include.rag.common import get_config, scan_docs

        on_disk = scan_docs(get_config().docs_dir)
        ingested = dict(
            PostgresHook(postgres_conn_id=POSTGRES_CONN_ID).get_records(
                "SELECT source, sha256 FROM rag_documents"
            )
        )

        force = bool(params.get("force_reingest"))
        changed = [
            {"source": src, "sha256": sha}
            for src, sha in on_disk.items()
            if force or ingested.get(src) != sha
        ]
        print(f"{len(on_disk)} files on disk, {len(changed)} to ingest")
        return changed

    @task(max_active_tis_per_dag=2, execution_timeout=timedelta(minutes=30))
    def ingest_doc(doc: dict) -> dict:
        """Chunk, embed and upsert one file. Replaces any previous chunks for that file."""
        from pathlib import Path

        from airflow.providers.postgres.hooks.postgres import PostgresHook
        from qdrant_client import models

        from include.rag.common import (
            chunk_text,
            embed,
            extract_text,
            get_config,
            point_id,
            qdrant_client,
        )

        cfg = get_config()
        source = doc["source"]
        text = extract_text(Path(cfg.docs_dir) / source)
        chunks = chunk_text(text, cfg.chunk_size, cfg.chunk_overlap)
        print(f"{source}: {len(text)} chars -> {len(chunks)} chunks")

        client = qdrant_client()
        # Drop old chunks first so a shrinking file doesn't leave stale points behind
        client.delete(
            collection_name=cfg.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))]
                )
            ),
            wait=True,
        )

        if chunks:
            vectors = embed(chunks, cfg.embed_model, kind="document")
            points = [
                models.PointStruct(
                    id=point_id(source, i),
                    vector=vec,
                    payload={
                        "source": source,
                        "chunk_index": i,
                        "text": chunk,
                        "sha256": doc["sha256"],
                    },
                )
                for i, (chunk, vec) in enumerate(zip(chunks, vectors))
            ]
            for start in range(0, len(points), 128):
                client.upsert(cfg.collection, points=points[start : start + 128], wait=True)

        PostgresHook(postgres_conn_id=POSTGRES_CONN_ID).run(
            """
            INSERT INTO rag_documents (source, sha256, chunks, embed_model, ingested_at)
            VALUES (%s, %s, %s, %s, now())
            ON CONFLICT (source) DO UPDATE
              SET sha256 = EXCLUDED.sha256,
                  chunks = EXCLUDED.chunks,
                  embed_model = EXCLUDED.embed_model,
                  ingested_at = now()
            """,
            parameters=(source, doc["sha256"], len(chunks), cfg.embed_model),
        )
        return {"source": source, "chunks": len(chunks)}

    @task
    def purge_deleted() -> int:
        """Remove chunks and metadata for files no longer in the docs folder."""
        from airflow.providers.postgres.hooks.postgres import PostgresHook
        from qdrant_client import models

        from include.rag.common import get_config, qdrant_client, scan_docs

        cfg = get_config()
        on_disk = scan_docs(cfg.docs_dir)
        hook = PostgresHook(postgres_conn_id=POSTGRES_CONN_ID)
        deleted = [src for (src,) in hook.get_records("SELECT source FROM rag_documents") if src not in on_disk]
        if not deleted:
            print("Nothing to purge")
            return 0
        qdrant_client().delete(
            collection_name=cfg.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[models.FieldCondition(key="source", match=models.MatchAny(any=deleted))]
                )
            ),
            wait=True,
        )
        hook.run("DELETE FROM rag_documents WHERE source = ANY(%s)", parameters=(deleted,))
        print(f"Purged {len(deleted)} files: {deleted}")
        return len(deleted)

    @task(outlets=[rag_asset], trigger_rule="none_failed")
    def report() -> dict:
        """Summarize the collection state and emit the Asset event."""
        from airflow.providers.postgres.hooks.postgres import PostgresHook

        from include.rag.common import get_config, qdrant_client

        cfg = get_config()
        files, chunks = PostgresHook(postgres_conn_id=POSTGRES_CONN_ID).get_first(
            "SELECT count(*), coalesce(sum(chunks), 0) FROM rag_documents"
        )
        points = qdrant_client().count(cfg.collection, exact=True).count
        summary = {"collection": cfg.collection, "files": files, "chunks_in_pg": chunks, "points_in_qdrant": points}
        print(summary)
        return summary

    stores = setup_stores()
    plan = plan_ingest()
    ingested = ingest_doc.expand(doc=plan)
    purged = purge_deleted()

    stores >> [plan, purged]
    [ingested, purged] >> report()


rag_ingest()
