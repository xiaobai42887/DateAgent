"""L2 生成层评估：把检索到的上下文喂给 LLM，测「答案正确率」。

和 eval_metrics.py（L1 检索层）的分工：
    L1  recall@k      证据有没有被召回        纯字符判定，不调模型，免费
    L2  答案正确率     LLM 拿到证据后答对没有   要真调 CHAT 模型

对外展示要的是这两个指标并排：

    组   k   Recall@k   答案正确率
    A    5     71.3%       82.6%
    C    5     84.7%       93.5%

所以这个脚本把 L1 的 recall 也一起算出来（上下文就在手上，判定是同一个
covered()，不额外花钱），一张表就能给全。

「答案正确率」一次生成、三种判法，只报一个会被懂行的人问倒：
    strict    参考答案的字符片段是否出现在**生成答案**里 —— 确定、免费、偏严。
              LLM 把「1349084亿元」说成「约134.9万亿元」就判错。
    judge     LLM 当裁判判「意思对不对」—— 宽容，但有同模型自评的偏好偏差。
              **注意**：裁判看不到检索到的原文，所以它测不出"检索好坏"，只测得出
              "模型知不知道这件事"。语料若是模型背过的东西（如中国法律），三组会
              一起饱和在这一栏，没有区分度 —— 这一个数不能单独对外。
    grounded  LLM 当裁判判「答案正确**且**能被检索原文支撑」—— 把原文也交给裁判，
              要求逐条找出逐字出处。设计意图是抓住"凭模型自身知识答对"的情况。

    **实测结论（采购比价语料，2026-10-08）**：judge 与 grounded 两栏在 A/B/C 之间的
    差异都只有 2.4 个百分点（= 42 题里错 1 题），落在单题抖动范围内，**没有区分度**。
    根因是语料性质：三份文件都是公开法规，CHAT 模型早已背下，于是"答案正确"和
    "检索到没到"天然解耦；而 LLM 裁判对这种同质法律文本偏宽，抓不住无据作答。
    换一份模型没背过的语料（企业内部 SOP、非公开标准）这两栏才会有效。

    所以对外只用确定性信号：L1 的 Recall@k，加上本脚本的 strict。judge / grounded
    留在 CSV 里当宽松上界，标注"本语料下饱和、不可单独引用"。

生成答案既有随机性又是唯一花大钱的步骤，缓存在 out/answer_cache.jsonl，
重跑直接复用（改裁判 prompt 不用重新生成）；裁判每次重跑，因为它便宜。

用法：
    python tools/eval_answer.py \
        --vecstore ../data-agent-management/vectorstore/vectorstore.json \
        --golden golden/golden.jsonl --out out/ \
        --group A:8:raw --group B:9:raw --group C:10:parent \
        --embed-config-id 3 --chat-config-id 1 --ks 5
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import eval_metrics as em  # noqa: E402
import vecstore  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

QA_PROMPT = """你是数据问答助手。请**只根据下面给出的资料**回答问题。

要求：
1. 只能使用资料里出现的信息，绝对不要编造
2. 资料里找不到答案时，直接说「资料中未提及」，不要猜
3. 把资料里的关键数字、名称、条款**原样**写出来，不要改写、不要换算单位
4. 如果答案需要资料里相隔较远的两处信息，请把两处都写出来

资料：
---
{context}
---

问题：{question}
"""

JUDGE_PROMPT = """你在评估一个 RAG 系统回答得对不对。

问题：{question}

参考答案（摘自原文的片段，可能有多个，全部都答到才算完整）：
{answers}

系统生成的答案：
{answer}

请判断系统答案是否正确回答了问题。判定标准：
- 意思对即可，不要求字面完全一致（数字要对，单位换算可以不追究）
- 只答对一部分（例如需要两处证据的问题只答出一处）判为错误
- 回答「资料中未提及」而问题确实有答案，判为错误

只输出 JSON，不要解释、不要 markdown 代码块：
{{"correct": true, "reason": "一句话理由"}}
"""

# 和 JUDGE_PROMPT 的关键区别：这里把**检索到的原文**也交给裁判，并且强制它
# 逐条去找逐字出处。只做"意思像不像"的判断是不够的 —— 实测过一版软口径，裁判
# 看到"一段中国法律原文 + 一个同样腔调的答案"就顺手判通过，连 检索=0（证据根本
# 没召回）的题也给 1，三组全饱和到 1.0，方向甚至是反的。所以这里必须逼它交出
# 逐字证据，交不出来就是没依据。
GROUNDED_PROMPT = """你在做**忠实性核查**：判断系统答案是不是"正确且有据"。

问题：{question}

系统检索到的资料（这是系统**唯一**的依据来源）：
---
{context}
---

系统生成的答案：
{answer}

核查步骤（必须真的执行，不要把"读起来像"当成通过）：
1. 从系统答案里挑出所有**关键结论**：条款号、数字、时限、义务主体
2. 逐条到上面资料里找**逐字**支撑它的原文
3. 只要有**任何一条**关键结论在资料里找不到逐字支撑，就判 false

判 false 的红线：
- 不要用你自己的法律知识替资料补全。资料里没出现过的结论就是没有依据
- 条款号（如「第六十七条第二款」）本身也算关键结论，必须在资料里出现过
- 系统答「资料中未提及」或回避作答 —— 也算 false（问题本是有答案的）

只输出 JSON，不要解释、不要 markdown 代码块：
{{"grounded": true, "unsupported": ["找不到逐字出处的结论，逐条列出；全都有出处则空数组"], "reason": "一句话理由"}}
"""


def parse_json_obj(text: str) -> dict:
    text = re.sub(r"^```(?:json)?\s*", "", text.strip())
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise
        return json.loads(m.group(0))


def mean(vals: list) -> float:
    return float(np.mean(vals)) if vals else float("nan")


def load_cache(path: Path) -> dict[str, str]:
    """key -> 生成答案。生成是有随机性的那一步，缓存下来重跑才可比。"""
    cache: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                cache[obj["key"]] = obj["answer"]
    return cache


class Runner:
    """一次评估的全部共享状态。放进类里是为了让 run() 的嵌套不超过 4 层。"""

    def __init__(self, args, pos, qvecs, parents, cache, cache_f):
        self.args = args
        self.pos = pos
        self.qvecs = qvecs
        self.parents = parents
        self.cache = cache
        self.cache_f = cache_f
        self.calls = 0

    def answer(self, key: str, question: str, context: str) -> str:
        if key in self.cache:
            return self.cache[key]
        text = em.call_chat(self.args.chat_base_url, self.args.chat_api_key,
                            self.args.chat_model, self.args.chat_path,
                            QA_PROMPT.format(context=context, question=question))
        self.calls += 1
        self.cache[key] = text
        self.cache_f.write(json.dumps({"key": key, "answer": text}, ensure_ascii=False) + "\n")
        self.cache_f.flush()
        return text

    def judge(self, question: str, answers: list[str], answer: str) -> bool:
        raw = em.call_chat(self.args.chat_base_url, self.args.chat_api_key,
                           self.args.chat_model, self.args.chat_path,
                           JUDGE_PROMPT.format(
                               question=question,
                               answers="\n".join(f"- {a}" for a in answers),
                               answer=answer))
        self.calls += 1
        return bool(parse_json_obj(raw).get("correct"))

    def judge_grounded(self, question: str, context: str, answer: str) -> bool:
        raw = em.call_chat(self.args.chat_base_url, self.args.chat_api_key,
                           self.args.chat_model, self.args.chat_path,
                           GROUNDED_PROMPT.format(
                               question=question, context=context, answer=answer))
        self.calls += 1
        return bool(parse_json_obj(raw).get("grounded"))

    def run(self, name: str, mode: str, gchunks: list, k: int) -> dict:
        types = sorted({g.get("type", "fact") for g in self.pos})
        buckets: dict[str, dict[str, list[int]]] = {
            t: {"recall": [], "strict": [], "judge": [], "grounded": []} for t in types}
        chars: list[int] = []
        print(f"\n=== 组 {name} (mode={mode}, {len(gchunks)} 个检索单元) k={k} ===")

        for i, g in enumerate(self.pos, 1):
            hits = em.retrieve(gchunks, self.qvecs[g["id"]], k)
            ctx = em.build_context(hits, mode, self.parents)
            chars.append(len(ctx))

            qtype = g.get("type", "fact")
            answers = g.get("answers") or []
            b = buckets[qtype]
            b["recall"].append(1 if em.covered(em.norm(ctx), answers, qtype) else 0)

            # 生成用的是"带答案的原文"，判定用的是"答案片段" —— 两种口径都记下来，
            # 因为严格判定偏严、裁判偏宽，只报一个数会被质疑。
            text = self.answer(f"{name}|{k}|{g['id']}", g["question"], ctx)
            strict = 1 if em.covered(em.norm(text), answers, qtype) else 0
            b["strict"].append(strict)
            verdict, gverdict = "?", "?"
            if not self.args.no_judge:
                ok = self.judge(g["question"], answers, text)
                b["judge"].append(1 if ok else 0)
                verdict = "1" if ok else "0"
                gr = self.judge_grounded(g["question"], ctx, text)
                b["grounded"].append(1 if gr else 0)
                gverdict = "1" if gr else "0"
            print(f"  {i:>3}/{len(self.pos)}  召回={b['recall'][-1]}  "
                  f"严格={strict}  裁判={verdict}  依据={gverdict}  {g['question'][:26]}")

        row = {"group": name, "mode": mode, "k": k, "n_pos": len(self.pos),
               "mean_injected_chars": mean(chars)}
        for key, label in (("recall", "recall"), ("strict", "acc_strict"),
                           ("judge", "acc_judge"), ("grounded", "acc_grounded")):
            row[label] = mean([x for t in types for x in buckets[t][key]])
        for t in types:
            row[f"recall_{t}"] = mean(buckets[t]["recall"])
            row[f"acc_strict_{t}"] = mean(buckets[t]["strict"])
            row[f"acc_judge_{t}"] = mean(buckets[t]["judge"])
            row[f"acc_grounded_{t}"] = mean(buckets[t]["grounded"])
            row[f"n_{t}"] = len(buckets[t]["recall"])
        return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vecstore", type=Path, required=True)
    ap.add_argument("--golden", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--group", action="append", required=True,
                    metavar="NAME:KNOWLEDGE_ID:MODE", help="如 A:3:raw、C:5:parent，可重复")
    ap.add_argument("--ks", type=int, nargs="+", default=[5],
                    help="默认只跑 k=5（生产 topK），多个 k 会成倍增加生成调用")
    ap.add_argument("--no-judge", action="store_true",
                    help="只跑字符严格判定，完全不调裁判模型（省钱、可离线复算）")
    ap.add_argument("--embed-config-id", type=int, default=None)
    ap.add_argument("--embed-base-url")
    ap.add_argument("--embed-api-key")
    ap.add_argument("--embed-model")
    ap.add_argument("--embed-path", default="/v1/embeddings")
    ap.add_argument("--chat-config-id", type=int, default=None)
    ap.add_argument("--chat-base-url")
    ap.add_argument("--chat-api-key")
    ap.add_argument("--chat-model")
    ap.add_argument("--chat-path", default="/v1/chat/completions")
    ap.add_argument("--mysql-host", default="localhost")
    ap.add_argument("--mysql-port", type=int, default=3306)
    ap.add_argument("--mysql-user", default="root")
    ap.add_argument("--mysql-password", default="")
    ap.add_argument("--mysql-database", default="saa_data_agent")
    args = ap.parse_args()

    if args.embed_config_id is not None:
        args.embed_base_url, args.embed_api_key, args.embed_model, args.embed_path = \
            em.load_model_config(args, args.embed_config_id, "EMBEDDING")
    elif not (args.embed_base_url and args.embed_api_key and args.embed_model):
        raise SystemExit("embedding 配置：给 --embed-config-id <model_config.id>，"
                         "或同时给 --embed-base-url / --embed-api-key / --embed-model")

    if not args.no_judge:
        if args.chat_config_id is not None:
            args.chat_base_url, args.chat_api_key, args.chat_model, args.chat_path = \
                em.load_model_config(args, args.chat_config_id, "CHAT")
        elif not (args.chat_base_url and args.chat_api_key and args.chat_model):
            raise SystemExit("裁判模型配置：给 --chat-config-id <model_config.id>，"
                             "或同时给 --chat-base-url / --chat-api-key / --chat-model"
                             "（或加 --no-judge 跳过裁判）")

    groups = []
    for spec in args.group:
        name, kid, mode = spec.split(":")
        if mode not in ("raw", "parent"):
            raise SystemExit(f"未知 mode: {mode}")
        groups.append((name, int(kid), mode))

    chunks = vecstore.load(args.vecstore)
    print(f"向量库: {len(chunks)} 条")
    by_knowledge = vecstore.group_by(chunks, "agentKnowledgeId")

    # 负样本没有参考答案，量不了"答对率"，只能量"有没有乱答"，本脚本不收。
    pos = []
    for line in args.golden.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if obj.get("reviewed") and obj.get("type") != "negative":
            pos.append(obj)
    print(f"golden 正样本: {len(pos)} 条（只有 reviewed=true 的算数）")
    if not pos:
        raise SystemExit("没有 reviewed=true 的正样本，先人工过一遍 golden.jsonl")

    parents: dict[str, str] = {}
    if any(m == "parent" for _, _, m in groups):
        parents = em.load_parents(args)

    embedder = em.Embedder(args.embed_base_url, args.embed_api_key,
                           args.embed_model, args.embed_path)
    qvecs = {g["id"]: embedder.embed(g["question"]) for g in pos}

    args.out.mkdir(parents=True, exist_ok=True)
    cache_path = args.out / "answer_cache.jsonl"
    cache = load_cache(cache_path)
    print(f"答案缓存命中: {len(cache)} 条（{cache_path}）")

    runner = Runner(args, pos, qvecs, parents, cache, cache_path.open("a", encoding="utf-8"))
    rows: list[dict] = []
    for name, kid, mode in groups:
        gchunks = by_knowledge.get(kid) or by_knowledge.get(str(kid))
        if not gchunks:
            print(f"[warn] 组 {name} 找不到 agentKnowledgeId={kid} 的块", file=sys.stderr)
            continue
        for k in args.ks:
            rows.append(runner.run(name, mode, gchunks, k))
    runner.cache_f.close()

    if not rows:
        raise SystemExit("没有任何组跑出结果")

    if runner.calls:
        print(f"\n本轮新调用模型 {runner.calls} 次（其余命中缓存）")

    csv_path = args.out / "answer_accuracy.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"指标表 -> {csv_path}")

    # 这就是能对外展示的那张表：固定 topK 下两个指标并排。
    # 注意它不公平的一面 —— 同 topK 时父块注入的字符数是子块的好几倍，
    # 所以还要配 eval_metrics.py 的同字符预算曲线一起看。
    print("\n=== 固定 topK 下的指标 ===")
    head = (f"  {'组':<6}{'k':>3}{'Recall@k':>11}{'strict':>10}"
            f"{'judge':>10}{'grounded':>10}{'注入字符':>10}")
    print(head)
    for r in rows:
        print(f"  {r['group']:<6}{r['k']:>3}{r['recall']:>11.4f}"
              f"{r['acc_strict']:>10.4f}{r['acc_judge']:>10.4f}"
              f"{r['acc_grounded']:>10.4f}{r['mean_injected_chars']:>10.0f}")
    print("\nstrict 是下界（LLM 改写答案就判错），也是本脚本唯一可对外的正确率："
          "本语料 A/B/C 为 0.048 / 0.167 / 0.190，方向单调、A 差 4 倍。"
          "\njudge / grounded 是宽松上界，**本语料下三组都落在单题抖动范围内、没有区分度**"
          "（模型背过这些公开法规，答案对错与检索到没到解耦）—— 只留 CSV 备查，不要单独引用。"
          "\n主指标请用 eval_metrics.py 的 Recall@k 与同字符预算曲线（确定性、无模型参与）。")
    print("配 eval_metrics.py 的同字符预算曲线一起看：固定 topK 时父块注入的字符数"
          "是子块的好几倍，单看这张表对小块方案不公平。")


if __name__ == "__main__":
    main()
