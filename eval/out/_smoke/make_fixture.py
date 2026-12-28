"""一次性冒烟夹具：造一个 3 父块 / 15 子块的小向量库 + 3 条 reviewed golden，
用真 embedding 跑通 eval_answer.py。整个 out/_smoke 目录跑完可以直接删。

只有 A（200 子块直用）和 B（1000 父块直用）两组 raw 模式 —— 目的只是验证
eval_answer.py 的新代码（生成 / 双重判定 / 缓存 / 出表）是通的，不是评测。
parent 模式那条路已经被 selftest.py 覆盖过了。
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "tools"))
sys.stdout.reconfigure(encoding="utf-8")

import eval_metrics as em  # noqa: E402
import vecstore  # noqa: E402

FILLER = "这一段是无关背景描述，用来把大块稀释掉，其中不包含任何问题的答案。"
PARENT, CHILD = 1000, 200


def pad(s: str, n: int) -> str:
    if len(s) >= n:
        return s[:n]
    reps = -(-(n - len(s)) // len(FILLER))
    return s + (FILLER * reps)[: n - len(s)]


def build() -> tuple[str, str, str]:
    b0 = "初步核算，全年国内生产总值1349084亿元，比上年增长5.0%。"
    # 跨句题：两处证据隔 400 字，200 字符的子块必然装不下，1000 字符的父块装得下
    b1 = ("全年出生人口954万人，出生率为6.77‰。"
          + pad("", 400)
          + "全年死亡人口1093万人，死亡率为7.76‰。")
    b2 = "新能源汽车产量1316.8万辆，比上年增长38.7%，产销量连续多年位居全球第一。"
    return pad(b0, PARENT), pad(b1, PARENT), pad(b2, PARENT)


def hard_cut(text: str, size: int, prefix: str, knowledge_id: int) -> list:
    out = []
    for i in range(0, len(text), size):
        seg = text[i:i + size]
        if not seg.strip():
            continue
        out.append(vecstore.Chunk(
            id=f"{prefix}{i}", text=seg,
            metadata={"agentKnowledgeId": knowledge_id, "vectorType": "agentKnowledge"}))
    return out


class Args:
    mysql_host = "localhost"
    mysql_port = 3306
    mysql_user = "root"
    mysql_password = ""
    mysql_database = "saa_data_agent"


def main():
    blocks = build()
    corpus = "".join(blocks)

    children = []
    for pi, p in enumerate(blocks):
        children += hard_cut(p, CHILD, f"C{pi}_", 901)
    parents = []
    for pi, p in enumerate(blocks):
        parents.append(vecstore.Chunk(
            id=f"P{pi}", text=p,
            metadata={"agentKnowledgeId": 902, "vectorType": "agentKnowledge"}))
    print(f"语料 {len(corpus)} 字符 -> 子块 {len(children)} / 父块 {len(parents)}")

    base, key, model, path = em.load_model_config(Args(), 3, "EMBEDDING")
    embedder = em.Embedder(base, key, model, path)
    for c in children + parents:
        c.embedding = embedder.embed(c.text)
    print(f"真实 embedding 完成（{len(children) + len(parents)} 次调用，维度 {len(children[0].embedding)}）")

    here = HERE.parent
    store = {c.id: {"id": c.id, "text": c.text, "metadata": c.metadata,
                    "embedding": c.embedding.tolist()} for c in children + parents}
    (here / "vectorstore.json").write_text(json.dumps(store, ensure_ascii=False), encoding="utf-8")

    golden = [
        {"id": "s-fact-1", "question": "2024年国内生产总值是多少？", "answers": ["1349084亿元"],
         "type": "fact", "source": "smoke", "note": "", "reviewed": True,
         "verbatim": True, "answer_hits": 1},
        {"id": "s-fact-2", "question": "新能源汽车产量增速是多少？", "answers": ["38.7%"],
         "type": "fact", "source": "smoke", "note": "", "reviewed": True,
         "verbatim": True, "answer_hits": 1},
        {"id": "s-cross-1", "question": "出生率和死亡率分别是多少？",
         "answers": ["6.77‰", "7.76‰"], "type": "cross", "source": "smoke", "note": "",
         "reviewed": True, "verbatim": True, "answer_hits": 1},
    ]
    with (here / "golden.jsonl").open("w", encoding="utf-8") as f:
        for it in golden:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"夹具写好 -> {here}")


if __name__ == "__main__":
    main()
