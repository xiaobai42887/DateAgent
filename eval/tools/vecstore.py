"""读取 Spring AI SimpleVectorStore 的序列化文件（只读，不碰 Java 代码）。

Spring AI 1.1.0 的 SimpleVectorStore.getVectorDbAsJson() 序列化的是一个
Map<String, SimpleVectorStoreContent>，所以文件长这样：

    {
      "<docId>": {"id": "...", "text": "...", "metadata": {...}, "embedding": [0.1, ...]},
      ...
    }

不同版本可能在外面再包一层（如 {"store": {...}}），所以这里做结构探测，
不硬编码。向量已经躺在文件里了，评估时只有 query 需要再调一次 embedding API。

用法：
    python tools/vecstore.py <vectorstore.json>
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: np.ndarray | None = None

    def meta(self, key: str, default=None):
        return self.metadata.get(key, default)


def _looks_like_content(v: Any) -> bool:
    return isinstance(v, dict) and "text" in v and ("embedding" in v or "metadata" in v)


def _unwrap(raw: Any) -> dict:
    """把原始 JSON 剥到 {docId: content} 这一层。"""
    if not isinstance(raw, dict):
        raise ValueError(f"顶层不是对象，而是 {type(raw).__name__}")

    if all(_looks_like_content(v) for v in raw.values()) and raw:
        return raw

    # 逐层探测包了一层的典型键名
    for key in ("store", "vectorStore", "content", "documents"):
        inner = raw.get(key)
        if isinstance(inner, dict) and all(_looks_like_content(v) for v in inner.values()) and inner:
            return inner

    # 兜底：找出最大的一层 dict，其 value 里有 text
    best = {}
    for v in raw.values():
        if isinstance(v, dict):
            cand = {k: c for k, c in v.items() if _looks_like_content(c)}
            if len(cand) > len(best):
                best = cand
    if best:
        return best

    raise ValueError(
        "无法识别 vectorstore.json 结构。顶层键：" + ", ".join(list(raw.keys())[:10])
    )


def load(path: str | Path) -> list[Chunk]:
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"文件不存在: {path}\n（SimpleVectorStore 只在优雅关闭时才落盘，"
                         f"请确认后端是正常停止的，不是被强杀）")

    raw = json.loads(path.read_text(encoding="utf-8"))
    store = _unwrap(raw)

    chunks: list[Chunk] = []
    for doc_id, content in store.items():
        emb = content.get("embedding")
        chunks.append(
            Chunk(
                id=content.get("id", doc_id),
                text=content.get("text") or "",
                metadata=content.get("metadata") or {},
                embedding=np.asarray(emb, dtype=np.float32) if emb else None,
            )
        )
    missing = [c.id for c in chunks if c.embedding is None]
    if missing:
        print(f"[warn] {len(missing)} 条记录没有 embedding，将从候选集中排除", file=sys.stderr)
    return [c for c in chunks if c.embedding is not None]


def group_by(chunks: list[Chunk], key: str) -> dict[Any, list[Chunk]]:
    out: dict[Any, list[Chunk]] = {}
    for c in chunks:
        out.setdefault(c.meta(key), []).append(c)
    return out


def normalize(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.where(n == 0, 1.0, n)


def cosine_scores(query_vec: np.ndarray, chunks: list[Chunk]) -> np.ndarray:
    """query_vec 已归一化时等价于余弦相似度。"""
    mat = normalize(np.stack([c.embedding for c in chunks]))
    return mat @ normalize(query_vec.reshape(1, -1))[0]


def inspect(path: str | Path) -> None:
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    print(f"文件: {path}  ({path.stat().st_size / 1024:.1f} KB)")
    print(f"顶层类型: {type(raw).__name__}, 顶层键数: {len(raw)}")

    first_key = next(iter(raw))
    first_val = raw[first_key]
    print(f"\n第一层的值类型: {type(first_val).__name__}")
    if isinstance(first_val, dict):
        print(f"  键: {list(first_val.keys())[:12]}")
        for k, v in list(first_val.items())[:8]:
            desc = f"{type(v).__name__}"
            if isinstance(v, list):
                desc += f"(len={len(v)})"
            elif isinstance(v, str):
                desc += f" = {v[:60]!r}"
            elif isinstance(v, dict):
                desc += f"(keys={list(v.keys())[:8]})"
            print(f"  {k:14s}: {desc}")

    chunks = load(path)
    print(f"\n解析出 {len(chunks)} 条文档，均有 embedding")
    if chunks:
        c = chunks[0]
        print(f"  embedding 维度: {c.embedding.shape}")
        md = group_by(chunks, "agentKnowledgeId")
        print(f"  agentKnowledgeId 分组数: {len(md)} -> " +
              ", ".join(f"{k}: {len(v)}" for k, v in list(md.items())[:8]))
        vt = group_by(chunks, "vectorType")
        print(f"  vectorType 分组: " + ", ".join(f"{k}: {len(v)}" for k, v in vt.items()))
        keys: dict[str, int] = {}
        for cc in chunks:
            for k in cc.metadata:
                keys[k] = keys.get(k, 0) + 1
        print("  metadata 键出现次数: " + ", ".join(f"{k}={v}" for k, v in sorted(keys.items())))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    inspect(sys.argv[1])
