"""父子分块 vs 基线切割的量化对照评估（L1 检索层，不需要 LLM 做裁判）。

三组对照：
    A  小块直用    chunkSize=200  检索单元=200   生成单元=200
    B  大块直用    chunkSize=1000 检索单元=1000  生成单元=1000
    C  父子分块    子块=200 检索   父块=1000 生成

为什么必须画曲线而不是比单点：三组在同一个 topK 下注入的字符数完全不同
（8×200 vs 8×1000），固定 topK 的话 A 必然"省 token"，固定 token 的话 C 必然
"内容全"，怎么比都是耍流氓。所以横轴取注入字符数、纵轴取 recall，扫 k=1..16。

判定标准：同一注入字符数下，C 的 recall 必须同时高于 A 和 B。

用法：
    python tools/eval_metrics.py --vecstore ../data-agent-management/vectorstore/vectorstore.json \
        --golden golden/golden.jsonl --out out/ \
        --embed-config-id 2 \
        --group A:8:raw --group B:9:raw --group C:10:parent

embedding 有两种给法（推荐第一种）：--embed-config-id 直接从 model_config 读，
api_key 不用抄进命令行，且保证评估用的就是生产在用的模型；或者显式给
--embed-base-url / --embed-api-key / --embed-model。
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).parent))
import vecstore  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

DEFAULT_KS = [1, 2, 4, 8, 16]

# 全角 ASCII -> 半角；全角空格 -> 空格。答案里 "６.７７‰" 和 "6.77‰" 要能对上。
_FULLWIDTH = {c: c - 0xFEE0 for c in range(0xFF01, 0xFF5F)}
_FULLWIDTH[0x3000] = 0x20

# 异体符号折叠。SOP 语料里 ℃ / ± / × / 各种破折号 全角半角混用很常见，
# 原文抄进来是一种写法、模型生成答案时可能是另一种，不折叠就会**静默判不中** ——
# 看着像"模型没答对"，其实是判定没认出同一个符号。
# 刻意不折叠 ASCII 的 x 和 *：它们可能是变量名，不是乘号。
_GLYPH_MAP = {
    "℃": "°C", "℉": "°F",
    "—": "-", "–": "-", "―": "-", "‒": "-",
    "〜": "~", "∼": "~",
    "⋅": "·", "•": "·", "∙": "·",
    "✕": "×", "✖": "×", "╳": "×", "∗": "×",
}


def norm(s: str) -> str:
    """答案包含判定前的归一化：全角转半角 + 异体符号折叠 + 去掉所有空白。"""
    return re.sub(r"\s+", "", (s or "").translate(_FULLWIDTH).translate(_GLYPH_MAP))


def contains_any(haystack_norm: str, answers: list[str]) -> bool:
    return any(norm(a) and norm(a) in haystack_norm for a in answers)


def contains_all(haystack_norm: str, answers: list[str]) -> bool:
    """跨句题要求**全部**答案片段都在注入上下文里。

    这是"跨句"唯一可量化的定义。单句事实题的答案在原文里就是一段连续文字，
    随便命中一个子块都可能装下它；只有当问题需要两处相距很远的证据同时出现，
    200 字符的子块才必然装不下、1000 字符的父块才有机会 —— 父子分块的优势
    只能从这个口径上体现。跨句题若也用 contains_any 判，等于没测。
    """
    return bool(answers) and all(norm(a) and norm(a) in haystack_norm for a in answers)


def covered(haystack_norm: str, answers: list[str], qtype: str) -> bool:
    return contains_all(haystack_norm, answers) if qtype == "cross" else contains_any(haystack_norm, answers)


# ----------------------------------------------------------------- embedding

class Embedder:
    def __init__(self, base_url: str, api_key: str, model: str, path: str):
        self.url = base_url.rstrip("/") + path
        self.api_key = api_key
        self.model = model
        self.cache: dict[str, np.ndarray] = {}

    def embed(self, text: str) -> np.ndarray:
        if text in self.cache:
            return self.cache[text]
        r = requests.post(
            self.url,
            json={"input": [text], "model": self.model},
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            timeout=60,
        )
        r.raise_for_status()
        vec = np.asarray(r.json()["data"][0]["embedding"], dtype=np.float32)
        self.cache[text] = vec
        return vec


# ----------------------------------------------------------------- chat

def call_chat(base_url: str, api_key: str, model: str, path: str, prompt: str,
              timeout: int = 180, retries: int = 3) -> str:
    """一次 chat completions 调用（temperature=0，带退避重试）。

    生成答案和当裁判都用它，所以放这层共享，避免两个脚本各写一份重试逻辑。
    """
    url = base_url.rstrip("/") + path
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
               "temperature": 0.0}
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    last = None
    for attempt in range(retries):
        try:
            r = requests.post(url, json=payload, headers=headers, timeout=timeout)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        except Exception as e:  # noqa: BLE001
            last = e
            if attempt < retries - 1:
                time.sleep(2 * (attempt + 1))
    raise SystemExit(f"调用 CHAT 模型失败（{retries} 次）：{last}")


# ----------------------------------------------------------------- parents

def connect(mysql_args):
    try:
        import pymysql  # noqa: PLC0415
    except ImportError:
        raise SystemExit("需要 pymysql 才能连 MySQL：pip install pymysql")
    return pymysql.connect(
        host=mysql_args.mysql_host, port=mysql_args.mysql_port, user=mysql_args.mysql_user,
        password=mysql_args.mysql_password, database=mysql_args.mysql_database,
        charset="utf8mb4",
    )


def load_parents(mysql_args) -> dict[str, str]:
    """parentChunkId -> 父块正文。只读，不连库也能跑 raw 组。"""
    conn = connect(mysql_args)
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT parent_chunk_id, content FROM agent_knowledge_chunk")
            rows = cur.fetchall()
    finally:
        conn.close()
    print(f"从 MySQL 读到 {len(rows)} 个父块")
    return {pid: (content or "") for pid, content in rows}


# model_type -> (路径列名, 该列为空时的兜底路径)
_PATH_COLUMN = {
    "EMBEDDING": ("embeddings_path", "/v1/embeddings"),
    "CHAT": ("completions_path", "/v1/chat/completions"),
}


def load_model_config(mysql_args, config_id: int,
                      model_type: str = "EMBEDDING") -> tuple[str, str, str, str]:
    """从 model_config 直接读模型配置 -> (base_url, api_key, model_name, 调用路径)。

    两个好处：api_key 不必抄进命令行（不落到 shell history），而且用的就是生产
    在用的那个模型 —— 避免"评估时偷偷换了个模型"这种静默错配。
    """
    if model_type not in _PATH_COLUMN:
        raise SystemExit(f"不支持的 model_type: {model_type}")
    column, fallback_path = _PATH_COLUMN[model_type]

    conn = connect(mysql_args)
    try:
        with conn.cursor() as cur:
            # column 来自上面的常量表，不是外部输入
            cur.execute(
                f"SELECT base_url, api_key, model_name, {column} FROM model_config "
                "WHERE id=%s AND model_type=%s AND is_deleted=0",
                (config_id, model_type),
            )
            row = cur.fetchone()
    finally:
        conn.close()
    if not row:
        raise SystemExit(f"model_config 里找不到 id={config_id} 的 {model_type} 配置")
    base_url, api_key, model_name, path = row
    if not api_key:
        raise SystemExit(f"model_config id={config_id} 的 api_key 是空的，先在界面上把模型配好")
    return base_url, api_key, model_name, path or fallback_path


# ----------------------------------------------------------------- 检索

def retrieve(group_chunks: list[vecstore.Chunk], qvec: np.ndarray, k: int) -> list[vecstore.Chunk]:
    scores = vecstore.cosine_scores(qvec, group_chunks)
    idx = np.argsort(-scores)[:k]
    return [group_chunks[i] for i in idx]


def build_context(hits: list[vecstore.Chunk], mode: str,
                  parents: dict[str, str]) -> str:
    """把命中的块变成真正喂给 LLM 的文本。

    raw   : 命中的块本身就是生成单元，直接拼
    parent: 命中的是子块，按首次命中顺序去重后换成父块正文
            （与 ParentChildChunkingService.expandToParents 同语义）
    """
    if mode == "raw":
        return "\n".join(h.text for h in hits)

    seen: set[str] = set()
    parts: list[str] = []
    for h in hits:
        pid = h.meta("parentChunkId")
        if pid is None or pid in seen:
            continue
        seen.add(str(pid))
        parts.append(parents.get(str(pid), h.text))  # 父块查不到则退回子块，同生产逻辑
    return "\n".join(parts)


def first_hit_rank(hits: list[vecstore.Chunk], answers: list[str], mode: str,
                   parents: dict[str, str], qtype: str = "fact") -> int | None:
    """证据齐备的位置（1-based）。MRR 用。

    raw 组看块自己；parent 组看该子块换回的父块 —— 因为生产里 LLM 读的是父块。
    累加而非逐条独立判定：跨句题的两处证据可能第 1 条给出一处、第 3 条才补齐
    另一处，取"补齐"的那一档才公平（否则跨句题的 MRR 永远是 inf 或 0）。
    """
    seen = ""
    for rank, h in enumerate(hits, 1):
        text = h.text if mode == "raw" else parents.get(str(h.meta("parentChunkId")), h.text)
        seen += "\n" + norm(text)
        if covered(seen, answers, qtype):
            return rank
    return None


# ----------------------------------------------------------------- 主流程

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vecstore", type=Path, required=True)
    ap.add_argument("--golden", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--group", action="append", required=True,
                    metavar="NAME:KNOWLEDGE_ID:MODE",
                    help="如 A:3:raw、C:5:parent，可重复")
    ap.add_argument("--ks", type=int, nargs="+", default=DEFAULT_KS)
    ap.add_argument("--embed-config-id", type=int, default=None,
                    help="model_config.id，直接读库里的 base_url/api_key/model/embeddings_path")
    ap.add_argument("--embed-base-url")
    ap.add_argument("--embed-api-key")
    ap.add_argument("--embed-model")
    ap.add_argument("--embed-path", default="/v1/embeddings")
    ap.add_argument("--mysql-host", default="localhost")
    ap.add_argument("--mysql-port", type=int, default=3306)
    ap.add_argument("--mysql-user", default="root")
    ap.add_argument("--mysql-password", default="")
    ap.add_argument("--mysql-database", default="saa_data_agent")
    args = ap.parse_args()

    if args.embed_config_id is not None:
        args.embed_base_url, args.embed_api_key, args.embed_model, args.embed_path = \
            load_model_config(args, args.embed_config_id, "EMBEDDING")
    elif not (args.embed_base_url and args.embed_api_key and args.embed_model):
        raise SystemExit("embedding 配置：给 --embed-config-id <model_config.id>，"
                         "或同时给 --embed-base-url / --embed-api-key / --embed-model")

    groups = []
    for spec in args.group:
        name, kid, mode = spec.split(":")
        if mode not in ("raw", "parent"):
            raise SystemExit(f"未知 mode: {mode}")
        groups.append((name, int(kid), mode))

    # --- 数据
    chunks = vecstore.load(args.vecstore)
    print(f"向量库: {len(chunks)} 条")
    by_knowledge = vecstore.group_by(chunks, "agentKnowledgeId")

    golden = []
    for line in args.golden.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if not obj.get("reviewed"):
            continue
        golden.append(obj)
    pos = [g for g in golden if g.get("type") != "negative"]
    neg = [g for g in golden if g.get("type") == "negative"]
    print(f"golden: {len(golden)} 条（正样本 {len(pos)}，负样本 {len(neg)}）")
    if not pos:
        raise SystemExit("没有 reviewed=true 的正样本，先用 gen_golden.py 生成并人工抽查")

    parents: dict[str, str] = {}
    if any(m == "parent" for _, _, m in groups):
        parents = load_parents(args)

    embedder = Embedder(args.embed_base_url, args.embed_api_key, args.embed_model, args.embed_path)

    # --- 逐组逐 k 取指标
    rows: list[dict] = []
    for name, kid, mode in groups:
        gchunks = by_knowledge.get(kid) or by_knowledge.get(str(kid))
        if not gchunks:
            print(f"[warn] 组 {name} 找不到 agentKnowledgeId={kid} 的块，可用键: "
                  f"{list(by_knowledge.keys())[:10]}", file=sys.stderr)
            continue
        print(f"\n=== 组 {name} (knowledgeId={kid}, mode={mode}, {len(gchunks)} 个检索单元) ===")

        qvecs = {g["id"]: embedder.embed(g["question"]) for g in pos + neg}

        types = sorted({g.get("type", "fact") for g in pos})
        for k in args.ks:
            hits_count, chars, rr = [], [], []
            hit_by_type: dict[str, list[int]] = {t: [] for t in types}
            for g in pos:
                hits = retrieve(gchunks, qvecs[g["id"]], k)
                ctx = build_context(hits, mode, parents)
                chars.append(len(ctx))
                if mode == "parent":
                    hits_count.append(len({str(h.meta("parentChunkId")) for h in hits}))
                else:
                    hits_count.append(len(hits))
                qtype = g.get("type", "fact")
                hit_by_type[qtype].append(
                    1 if covered(norm(ctx), g.get("answers") or [], qtype) else 0)
                rank = first_hit_rank(hits, g.get("answers") or [], mode, parents, qtype)
                if rank:
                    rr.append(1.0 / rank)

            all_hits = [h for v in hit_by_type.values() for h in v]
            ok = sum(all_hits)

            neg_sim = []
            for g in neg:
                scores = vecstore.cosine_scores(qvecs[g["id"]], gchunks)
                neg_sim.append(float(np.max(scores)))

            row = {
                "group": name, "mode": mode, "k": k, "n_pos": len(pos),
                "recall": ok / len(pos),
                "mean_injected_chars": float(np.mean(chars)),
                "mean_injected_units": float(np.mean(hits_count)),
                "mrr": float(np.mean(rr)) if rr else 0.0,
                "neg_top1_mean": float(np.mean(neg_sim)) if neg_sim else float("nan"),
            }
            # 按题型拆分：小块直用（A）在单句事实上 token 效率很高，父子分块（C）的
            # 优势只体现在"必须跨句拼接"的题上。只看总 recall 会把两种效应混在一起。
            for t in types:
                v = hit_by_type[t]
                row[f"recall_{t}"] = float(np.mean(v)) if v else float("nan")
                row[f"n_{t}"] = len(v)

            rows.append(row)
            breakdown = "  ".join(
                f"{t}={row[f'recall_{t}']:.2f}(n={row[f'n_{t}']})" for t in types)
            print(f"  k={k:2d}  recall={row['recall']:.3f}  [{breakdown}]  "
                  f"注入字符={row['mean_injected_chars']:.0f}  "
                  f"注入单元={row['mean_injected_units']:.1f}  MRR={row['mrr']:.3f}  "
                  f"负样本top1={row['neg_top1_mean']:.3f}")

    if not rows:
        raise SystemExit("没有任何组跑出结果")

    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n指标表 -> {csv_path}")

    # --- 同字符数下的横向对比（这才是结论）
    print("\n=== 同注入字符预算下的 recall（按字符数插值）===")
    by_group: dict[str, list[dict]] = {}
    for r in rows:
        by_group.setdefault(r["group"], []).append(r)

    budgets = [500, 1000, 2000, 4000, 8000, 16000]
    header = "  预算(字符)  " + "".join(f"{g:>12s}" for g in by_group)
    print(header)
    for b in budgets:
        cells = []
        for g, rs in by_group.items():
            xs = [r["mean_injected_chars"] for r in rs]
            ys = [r["recall"] for r in rs]
            cells.append(f"{float(np.interp(b, xs, ys)):>12.3f}")
        print(f"  {b:>10d}  " + "".join(cells))

    plot(rows, args.out / "token_recall.png")


def plot(rows: list[dict], path: Path) -> None:
    try:
        import matplotlib  # noqa: PLC0415
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa: PLC0415
    except ImportError:
        print("（未装 matplotlib，跳过画图：pip install matplotlib）")
        return

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    by_group: dict[str, list[dict]] = {}
    for r in rows:
        by_group.setdefault(r["group"], []).append(r)

    # 总 recall 会把"小块在单句事实上省 token"和"父块在跨句题上更完整"混在一起，
    # 所以跨句题单独画一张 —— 那才是父子分块真正该赢的地方。
    panels = [("recall", "全部问题")]
    if any("recall_cross" in r for r in rows):
        panels.append(("recall_cross", "仅跨句问题"))

    fig, axes = plt.subplots(1, len(panels), figsize=(7 * len(panels), 5.5), squeeze=False)
    for ax, (key, title) in zip(axes[0], panels):
        for name, rs in by_group.items():
            rs = [r for r in rs if key in r and not np.isnan(r[key])]
            rs = sorted(rs, key=lambda r: r["mean_injected_chars"])
            if not rs:
                continue
            ax.plot([r["mean_injected_chars"] for r in rs],
                    [r[key] for r in rs], marker="o", label=name)
        ax.set_xlabel("注入 prompt 的字符数（对数轴，越低越省 token）")
        ax.set_ylabel("Recall@k")
        ax.set_title(f"父子分块 vs 基线切割 — {title}")
        ax.set_xscale("log")
        ax.set_ylim(0, 1.05)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"曲线图 -> {path}")


if __name__ == "__main__":
    main()
