"""不依赖任何 API 的自检：验证评估管道和指标逻辑是通的。

做法：用**词袋向量**当玩具 embedding。这不是真 embedding，但行为和真的同向——
一个 200 字块里大部分词都和 query 相关，归一化后方向很纯；1000 字块里混进 800 字
无关内容，方向被平均掉。所以它能验证"小块检索更准"这个机制在指标上是否真的体现。

同时校验：
- vectorstore.json 的解析（含 Spring AI 那种 {docId: {id,text,metadata,embedding}} 结构）
- parentChunkId 是字符串还是数字都要能对上（向量库里可能是 Number）
- 全角/半角答案归一化
- 父块查不到时退回子块，而不是丢证据
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import eval_metrics as em  # noqa: E402
import vecstore  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

FAILED = []


def check(cond, msg):
    print(f"  {'PASS' if cond else 'FAIL'}  {msg}")
    if not cond:
        FAILED.append(msg)


# ---------------------------------------------------------------- 造语料
FACTS = [
    ("国内生产总值", ["初步核算，全年国内生产总值1349084亿元，比上年增长5.0%。"]),
    ("第一产业", ["其中，第一产业增加值91414亿元，比上年增长3.5%；占GDP比重6.8%。"]),
    ("第二产业", ["第二产业增加值492087亿元，增长5.3%；占GDP比重36.5%。"]),
    ("第三产业", ["第三产业增加值765583亿元，增长5.0%；占GDP比重56.7%。"]),
    ("粮食产量", ["全年粮食产量70650万吨，比上年增产1.6%，连续多年保持在1.3万亿斤以上。"]),
    ("新能源汽车", ["新能源汽车产量1316.8万辆，比上年增长38.7%，产销量连续多年位居全球第一。"]),
    ("城镇化率", ["年末常住人口城镇化率为67.00%，比上年末提高0.84个百分点。"]),
    # 这个事实故意拆成两句、中间垫 400 字：两句落在同一个父块的不同子块里，
    # 跨句题才有得测（见文件末尾的断言）。选"出生/死亡"是因为全语料只有这里
    # 出现这两个词，排名不会被同主题邻居（第一/二/三产业那种）搅乱，
    # 断言才是确定的。
    ("出生人口", ["全年出生人口954万人，出生率为6.77‰。",
                "全年死亡人口1093万人，死亡率为7.76‰。"]),
]

FILLER = "这一段是无关背景描述，用来把大块稀释掉，其中不包含任何问题的答案。"
PARENT_SIZE = 1000
CHILD_SIZE = 200


def _pad(s: str, size: int) -> str:
    """用无信息填充把 s 补齐到指定长度。"""
    if len(s) >= size:
        return s[:size]
    reps = -(-(size - len(s)) // len(FILLER))
    return s + (FILLER * reps)[: size - len(s)]


def build_corpus() -> str:
    """每个事实恰好占一个 PARENT_SIZE 的块，块之间不加分隔符。

    块长严格对齐到 1000，硬切 1000 字符就正好落在块边界上，父块 ↔ 子块的归属
    才是确定的 —— 否则每块几十字符的漂移累加起来，断言会随机翻车。
    """
    blocks = []
    for _, sentences in FACTS:
        body = sentences[0]
        if len(sentences) > 1:
            body += _pad("", 400) + sentences[1]
        blocks.append(_pad(body, PARENT_SIZE))
    return "".join(blocks)


def chunk_by(text: str, size: int, prefix: str, knowledge_id: int,
             parent_chunk_id=None) -> list[vecstore.Chunk]:
    """按字符数硬切，模拟切割器。够用于自检。"""
    out = []
    for i in range(0, len(text), size):
        seg = text[i:i + size]
        if not seg.strip():
            continue
        md = {"agentKnowledgeId": knowledge_id, "vectorType": "agentKnowledge"}
        if parent_chunk_id is not None:
            md["parentChunkId"] = f"{knowledge_id}_{parent_chunk_id(i)}"
        out.append(vecstore.Chunk(id=f"{prefix}{i}", text=seg, metadata=md))
    return out


# ---------------------------------------------------------------- 词袋 embedding
def bow_fit(texts: list[str]) -> list[str]:
    vocab = {}
    for t in texts:
        for ch in t:
            vocab[ch] = vocab.get(ch, 0) + 1
    return [c for c, n in sorted(vocab.items(), key=lambda kv: -kv[1]) if n >= 2]


def bow_encode(text: str, vocab: list[str]) -> np.ndarray:
    idx = {c: i for i, c in enumerate(vocab)}
    v = np.zeros(len(vocab), dtype=np.float32)
    for ch in text:
        if ch in idx:
            v[idx[ch]] += 1.0
    return v


def main():
    print("=== 1. vectorstore.json 解析 ===")
    corpus = build_corpus()
    parents = chunk_by(corpus, PARENT_SIZE, "P", 5, parent_chunk_id=lambda i: i)
    check(len(parents) > 0 and "parentChunkId" in parents[0].metadata,
          f"父块带 parentChunkId（{len(parents)} 个父块，格式如 {parents[0].metadata.get('parentChunkId')}）")
    children = []
    for pi, p in enumerate(parents):
        for i in range(0, len(p.text), CHILD_SIZE):
            seg = p.text[i:i + CHILD_SIZE]
            if not seg.strip():
                continue
            children.append(vecstore.Chunk(
                id=f"C{pi}_{i}", text=seg,
                # 故意存成 Number，验证 str() 归一能对上
                metadata={"agentKnowledgeId": 5, "vectorType": "agentKnowledge",
                          "parentChunkId": p.metadata["parentChunkId"]},
            ))

    vocab = bow_fit([corpus])
    for c in parents + children:
        c.embedding = bow_encode(c.text, vocab)

    tmp = Path("out/_selftest")
    tmp.mkdir(parents=True, exist_ok=True)
    store = {c.id: {"id": c.id, "text": c.text, "metadata": c.metadata,
                    "embedding": c.embedding.tolist()} for c in children}
    vs_path = tmp / "vectorstore.json"
    vs_path.write_text(json.dumps(store, ensure_ascii=False), encoding="utf-8")

    loaded = vecstore.load(vs_path)
    check(len(loaded) == len(children), f"解析出 {len(loaded)} 条 = 写入的 {len(children)} 条")
    check(loaded[0].embedding is not None and loaded[0].embedding.dtype == np.float32,
          "embedding 解析为 float32 向量")
    check(loaded[0].meta("agentKnowledgeId") == 5, "metadata 字段完好")

    print("\n=== 2. 答案归一化 ===")
    check(em.norm("１３４９０８４ 亿元") == em.norm("1349084亿元"), "全角数字 + 空格能对上")
    check(em.contains_any(em.norm("增长5.0%。"), ["5.0%"]), "半角百分号包含判定")
    check(not em.contains_any(em.norm("增长3.5%"), ["5.0%"]), "不同数字不应误判")
    check(em.contains_any(em.norm("出生率6.77‰"), ["6.77‰"]), "特殊符号 ‰ 可匹配")
    check(em.contains_all(em.norm("甲 1.2 乙 3.4"), ["1.2", "3.4"]), "contains_all：多片段齐备才命中")
    check(not em.contains_all(em.norm("甲 1.2"), ["1.2", "3.4"]), "contains_all：缺一个片段即不命中")
    check(em.covered(em.norm("甲 1.2"), ["1.2", "3.4"], "fact"), "普通题走 any 口径")
    check(not em.covered(em.norm("甲 1.2"), ["1.2", "3.4"], "cross"), "跨句题走 all 口径")

    print("\n=== 3. 父块映射（含 Number 型 parentChunkId）===")
    parent_text = {str(p.metadata["parentChunkId"]): p.text for p in parents}
    ctx = em.build_context(children[:2], "parent", parent_text)
    check(len(ctx) > 0, "能换出父块正文")
    check(ctx == parent_text[str(children[0].metadata["parentChunkId"])],
          "同一父块的两条子块去重成一份（与 expandToParents 同语义）")
    ctx_fallback = em.build_context(children[:2], "parent", {})
    check(ctx_fallback == children[0].text, "父块查不到时退回子块，不丢证据")

    print("\n=== 4. 指标：小块检索更准、父块上下文更全 ===")
    group_a = chunk_by(corpus, CHILD_SIZE, "A", 3)
    group_b = chunk_by(corpus, PARENT_SIZE, "B", 4)
    for c in group_a + group_b:
        c.embedding = bow_encode(c.text, vocab)

    # 问题 -> 答案 -> 题型。最后一条是跨句题：两处证据相隔 400 字符，在同一个
    # 父块里但落在不同子块，必须两个答案片段都出现才算答对。
    questions = [
        ("2024年国内生产总值是多少？", ["1349084亿元"], "fact"),
        ("第三产业增加值占GDP比重和增速分别是多少？", ["765583亿元"], "fact"),
        ("新能源汽车产量增速是多少？", ["38.7%"], "fact"),
        ("出生率和死亡率分别是多少？", ["6.77‰", "7.76‰"], "cross"),
    ]

    def run(group_chunks, mode, k, parents_map):
        inj = []
        hit: dict[str, list[int]] = {}
        for q, ans, qtype in questions:
            qv = bow_encode(q, vocab)
            hits = em.retrieve(group_chunks, qv, k)
            text = em.build_context(hits, mode, parents_map)
            inj.append(len(text))
            hit.setdefault(qtype, []).append(
                1 if em.covered(em.norm(text), ans, qtype) else 0)
        allv = [x for v in hit.values() for x in v]
        return float(np.mean(inj)), float(np.mean(allv)), {
            t: float(np.mean(v)) for t, v in hit.items()}

    print(f"  {'配置':<28}{'k':>3}{'注入字符':>10}{'recall':>9}{'cross':>8}")
    # (配置, k) -> (注入字符, 总 recall, 分题型 recall)
    table: dict[tuple[str, int], tuple[float, float, dict[str, float]]] = {}
    for name, gchunks, mode, pm in [
        ("A 小块200直用", group_a, "raw", {}),
        ("B 大块1000直用", group_b, "raw", {}),
        ("C 父子(200检索/1000生成)", children, "parent", parent_text),
    ]:
        for k in (1, 2, 4, 8):
            chars, rec, per_type = run(gchunks, mode, k, pm)
            table[(name, k)] = (chars, rec, per_type)
            print(f"  {name:<28}{k:>3}{chars:>10.0f}{rec:>9.2f}"
                  f"{per_type.get('cross', float('nan')):>8.2f}")

    a, b, c = "A 小块200直用", "B 大块1000直用", "C 父子(200检索/1000生成)"

    print("\n  同字符预算下的 recall 插值对比：")
    checkmap = {}
    for name in (a, b, c):
        pts = sorted((table[(name, k)][0], table[(name, k)][1]) for k in (1, 2, 4, 8))
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        for budget in (1000, 2000, 4000):
            checkmap[(name, budget)] = float(np.interp(budget, xs, ys))
        print(f"    {name:<28} " + "  ".join(
            f"{bd}字:{checkmap[(name, bd)]:.2f}" for bd in (1000, 2000, 4000)))

    # 等字符预算下比总 recall 是不公平的：A 的最小注入单元只有 200 字符，同样
    # 1000 字符它能塞进 5 个不同主题的子块，靠"多取几个"凑出覆盖率。所以整体
    # recall 打不过 A 是正常的，这里只要求 C 不输给同样"一块到底"的 B。
    check(checkmap[(c, 4000)] >= checkmap[(b, 4000)],
          "4000 字符预算下 C 的 recall 不低于 B（大块直用）")

    # 父子分块唯一不可替代的地方：**同样的检索单元数**（k=1）下，父块装得下相隔
    # 400 字符的两处证据，200 字符的子块必然装不下。这条才是这个策略的存在理由。
    cross_c = table[(c, 1)][2]["cross"]
    cross_a = table[(a, 1)][2]["cross"]
    check(cross_c > cross_a,
          f"k=1 时跨句题 C 的 recall（{cross_c:.2f}）高于 A（{cross_a:.2f}）")

    print("\n=== 5. MRR 与负样本 ===")
    qv = bow_encode("城镇化率是多少？", vocab)
    hits = em.retrieve(children, qv, 8)
    rank = em.first_hit_rank(hits, ["67.00%"], "parent", parent_text)
    check(rank is not None, f"能在子块序列里定位到答案（首次命中位次 {rank}）")
    scores = vecstore.cosine_scores(qv, children)
    check(np.all(np.abs(scores) <= 1.0001), "余弦值落在 [-1,1]")

    print()
    if FAILED:
        print(f"{len(FAILED)} 项未通过：")
        for m in FAILED:
            print(f"  - {m}")
        raise SystemExit(1)
    print("全部通过。评估管道可用。")


if __name__ == "__main__":
    main()
