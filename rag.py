"""
rag.py — Memoria conversacional con FAISS

Cada conversación se embeddea y se indexa. En cada interacción del chat,
buscamos las N conversaciones más similares al historial actual y las
inyectamos en el system prompt como "recuerdos" del personaje.
"""

import json
import os
import pickle
import re
from pathlib import Path
from typing import List, Dict, Optional

import numpy as np

from config import CONVERSATIONS_DIR

EMBEDDING_DIM = 384  # all-MiniLM-L6-v2

class ConversationMemory:
    def __init__(self, index_path: str = None):
        self.index_path = index_path or os.path.join(CONVERSATIONS_DIR, "faiss_index.pkl")
        self.conversations_path = os.path.join(CONVERSATIONS_DIR, "conversations.jsonl")
        os.makedirs(CONVERSATIONS_DIR, exist_ok=True)

        self.embeddings: List[np.ndarray] = []
        self.conversations: List[Dict] = []
        self.load_index()

        self._encoder = None

    @property
    def encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer
            self._encoder = SentenceTransformer("all-MiniLM-L6-v2")
        return self._encoder

    def _flatten_conversation(self, messages: List[Dict]) -> str:
        parts = []
        for m in messages:
            role = m.get("role", "unknown")
            content = m.get("content", "")
            parts.append(f"[{role}]: {content}")
        return "\n".join(parts)

    def add_conversation(self, messages: List[Dict]):
        text = self._flatten_conversation(messages)
        emb = self.encoder.encode(text)
        self.embeddings.append(emb)
        self.conversations.append({"messages": messages, "text": text})

        with open(self.conversations_path, "a") as f:
            f.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")

        self.save_index()

    def search(self, query_messages: List[Dict], top_k: int = 3) -> List[Dict]:
        if not self.embeddings:
            return []

        query_text = self._flatten_conversation(query_messages)
        query_emb = self.encoder.encode(query_text)

        scores = []
        for i, emb in enumerate(self.embeddings):
            sim = np.dot(query_emb, emb) / (np.linalg.norm(query_emb) * np.linalg.norm(emb) + 1e-10)
            scores.append((sim, i))

        scores.sort(key=lambda x: x[0], reverse=True)
        top_indices = [i for _, i in scores[:top_k]]

        results = []
        for idx in top_indices:
            if scores[idx][0] > 0.3:
                results.append(self.conversations[idx])
        return results

    def search_by_text(self, query_text: str, top_k: int = 3) -> List[Dict]:
        if not self.embeddings:
            return []
        query_emb = self.encoder.encode(query_text)
        scores = []
        for i, emb in enumerate(self.embeddings):
            sim = np.dot(query_emb, emb) / (np.linalg.norm(query_emb) * np.linalg.norm(emb) + 1e-10)
            scores.append((sim, i))
        scores.sort(key=lambda x: x[0], reverse=True)
        return [self.conversations[i] for _, i in scores[:top_k] if _ > 0.3]

    def get_recent_conversations(self, n: int = 5) -> List[Dict]:
        return self.conversations[-n:]

    def count(self) -> int:
        return len(self.conversations)

    def save_index(self):
        data = {
            "embeddings": self.embeddings,
            "conversations": self.conversations,
        }
        with open(self.index_path, "wb") as f:
            pickle.dump(data, f)

    def load_index(self):
        if os.path.exists(self.index_path):
            with open(self.index_path, "rb") as f:
                data = pickle.load(f)
            self.embeddings = data.get("embeddings", [])
            self.conversations = data.get("conversations", [])
        elif os.path.exists(self.conversations_path):
            with open(self.conversations_path, "r") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        conv = json.loads(line)
                        self.conversations.append(conv)
            self.embeddings = []
            if self.conversations:
                for conv in self.conversations:
                    text = self._flatten_conversation(conv["messages"])
                    emb = self.encoder.encode(text)
                    self.embeddings.append(emb)
                self.save_index()

    def build_memories_prompt(self, query_messages: List[Dict], max_memories: int = 3) -> str:
        similar = self.search(query_messages, top_k=max_memories)
        if not similar:
            return ""

        lines = []
        for i, conv in enumerate(similar):
            msgs = conv["messages"]
            exchange = []
            for m in msgs:
                if m["role"] == "user":
                    exchange.append(f"> {m['content']}")
                elif m["role"] == "assistant":
                    exchange.append(f"{m['content']}")
            lines.append(f"[Recuerdo {i+1}]:\n" + "\n".join(exchange))

        return (
            "Llevás años recorriendo Elaria. Estos son fragmentos de conversaciones "
            "que tuviste con otras almas en tu camino. Algunas te marcaron más que otras.\n\n"
            + "\n\n".join(lines)
        )
