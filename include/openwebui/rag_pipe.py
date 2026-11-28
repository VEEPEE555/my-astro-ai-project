"""
title: RAG (Qdrant + Ollama)
description: Answers chat messages from the rag_docs Qdrant collection populated by the Airflow rag_ingest DAG.
version: 0.1.0
requirements: requests

Paste this into Open WebUI > Admin Panel > Functions > (+) New Function.
It appears as a model called "RAG (Qdrant + Ollama)" in the model picker.
This file is NOT an Airflow DAG; it lives in include/ so it's versioned with the project.
"""

import json
from typing import Generator, Iterator, Union

import requests
from pydantic import BaseModel, Field


class Pipe:
    class Valves(BaseModel):
        # Container names resolve because Open WebUI, Ollama and Qdrant share the
        # ai-learning_default Docker network. Use http://host.docker.internal:<port> otherwise.
        OLLAMA_URL: str = Field(default="http://ollama:11434")
        QDRANT_URL: str = Field(default="http://qdrant:6333")
        COLLECTION: str = Field(default="rag_docs")
        EMBED_MODEL: str = Field(default="nomic-embed-text")
        CHAT_MODEL: str = Field(default="llama3.2")
        TOP_K: int = Field(default=4)
        MIN_SCORE: float = Field(default=0.3)
        SHOW_SOURCES: bool = Field(default=True)

    def __init__(self):
        self.valves = self.Valves()

    def pipes(self):
        return [{"id": "rag", "name": "RAG (Qdrant + Ollama)"}]

    def _embed(self, text: str) -> list:
        prefix = "search_query: " if self.valves.EMBED_MODEL.startswith("nomic-embed-text") else ""
        r = requests.post(
            f"{self.valves.OLLAMA_URL}/api/embed",
            json={"model": self.valves.EMBED_MODEL, "input": [prefix + text]},
            timeout=120,
        )
        r.raise_for_status()
        return r.json()["embeddings"][0]

    def _search(self, vector: list) -> list:
        r = requests.post(
            f"{self.valves.QDRANT_URL}/collections/{self.valves.COLLECTION}/points/query",
            json={
                "query": vector,
                "limit": self.valves.TOP_K,
                "score_threshold": self.valves.MIN_SCORE,
                "with_payload": True,
            },
            timeout=60,
        )
        r.raise_for_status()
        return r.json()["result"]["points"]

    def pipe(self, body: dict) -> Union[str, Generator, Iterator]:
        messages = body.get("messages", [])
        question = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
        if isinstance(question, list):  # multimodal message format
            question = " ".join(p.get("text", "") for p in question if p.get("type") == "text")
        if not question:
            return "Please ask a question."

        try:
            hits = self._search(self._embed(question))
        except Exception as e:  # surface infra problems in the chat instead of a blank reply
            return f"Retrieval failed: {e}"

        context = "\n\n---\n\n".join(f"[{h['payload']['source']}]\n{h['payload']['text']}" for h in hits)
        system = (
            "You are a helpful assistant that answers using ONLY the provided context. "
            "If the answer is not in the context, say you don't know. "
            "Cite sources as [source].\n\nContext:\n" + (context or "(no relevant documents found)")
        )
        # Keep the conversation history so follow-up questions work
        chat_messages = [{"role": "system", "content": system}] + [
            m for m in messages if m.get("role") in ("user", "assistant")
        ]

        sources = sorted({h["payload"]["source"] for h in hits})
        stream = body.get("stream", True)

        r = requests.post(
            f"{self.valves.OLLAMA_URL}/api/chat",
            json={"model": self.valves.CHAT_MODEL, "messages": chat_messages, "stream": stream},
            stream=stream,
            timeout=600,
        )
        r.raise_for_status()

        footer = ""
        if self.valves.SHOW_SOURCES and sources:
            footer = "\n\n**Sources:** " + ", ".join(f"`{s}`" for s in sources)

        if not stream:
            return r.json()["message"]["content"] + footer

        def gen():
            for line in r.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                yield chunk.get("message", {}).get("content", "")
                if chunk.get("done"):
                    break
            if footer:
                yield footer

        return gen()
