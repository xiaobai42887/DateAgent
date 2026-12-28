"""从语料生成 golden set（问题 + 标准答案字符串），供人工抽查。

关键设计：标准答案必须是**原文里的逐字片段**。因为主评估脚本用的是
"注入的上下文里是否包含答案字符串"这种字符包含判定，不需要做答案定位对齐，
也就完全避开了"gold span 该落在哪个父块里"这种争议。

两类题的判定口径不同（见 eval_metrics.covered）：
- fact  单句事实题，answers 一个片段，命中任一即可
- cross 跨句题，answers **多个**片段，必须全部命中才算答对
  这是"跨句"唯一可量化的定义 —— 只有要求两处相隔很远的证据同时出现，
  200 字符的子块才必然装不下，父子分块的优势才测得出来。

警告：从父块生成的问题，用父块检索天然友好，指标绝对值会偏高。
所以只信 A/B/C 三组的**相对排序**，不要拿绝对值对外宣传。

用法：
    python tools/gen_golden.py --corpus-dir corpus --out golden/golden.jsonl --config-id 1

--config-id 从 model_config 读 CHAT 模型的 base_url/api_key/model，api_key 不用
抄进命令行；也可以显式给 --base-url / --api-key / --model。

需要人工做的：打开 golden.jsonl，把胡说的问题删掉，把答案改对，改完加一行
"reviewed": true。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).parent))
import eval_metrics as em  # noqa: E402  复用 model_config 读取，避免抄 api_key

sys.stdout.reconfigure(encoding="utf-8")

SEGMENT_CHARS = 2000

FACT_PROMPT = """你是 RAG 评估数据集的设计者。下面是中文文档的一个片段。

请生成 {n} 个事实性问题，要求：
1. 每个问题都能仅凭本片段回答
2. 答案是片段里的**逐字连续原文**，且必须是**一个完整的句子**（连同条款号、条件
   状语、主体一起抄），例如「招标文件的提供期限自招标文件开始发出之日起不得少于
   5个工作日」。**绝对不要**把答案缩成一个裸数值 —— 「5个工作日」「三十日」
   「10%」「第三条」这种写法一文不值：法规里同样的时限和比例遍布全文，随便召回
   哪一块都能凑齐这个字符串，答对了也说明不了检索对了
3. 问题要具体到只能对应一个答案，避免"文档讲了什么"这类宽泛问题
4. 判据是"**去掉上下文就失去唯一性 ⇒ 这题作废**"。所以答案要把唯一化所必需的
   上下文一起带上：条款号（标准里是"5.3.2"，法规里是"第三十八条"）、主体
   （谁在多长时间内做什么）、条件（在什么情形下）
5. 如果片段提到别的法规（如「适用《中华人民共和国招标投标法》」），**不要**针对
   那部法规的内容出题 —— 它不在本语料里，答案必然判不中。只针对片段里出现的内容出题
6. 如果本片段信息量不足，宁可少生成

只输出 JSON 数组，不要任何解释、不要 markdown 代码块：
[{{"question": "...", "answer": "...", "note": "答案在片段中的位置简述"}}]

片段：
---
{text}
---"""

CROSS_PROMPT = """你是 RAG 评估数据集的设计者。下面是中文文档的一个片段。

请生成 {n} 个**需要跨条款拼接**才能回答的问题，要求：
1. 答案需要把**相隔很远的两处**信息结合起来，两处的字符距离必须**超过 400**，
   而且必须**来自不同的章**（第一章 / 第二章 …），最好是**两份文件互相引用**
   （`本法第X条`、`本条例第X条` 这种"一份文件引另一份文件"的题型最理想）。
   **隔一两条的相邻条款不算** —— 那是同一段话被一个 200 字符小块装得下的情形，是废题
2. 每处信息各给一个**完整的原文句子**作为答案（不要只给裸数值，理由同事实题：
   `5个工作日` `10%` 这种在法规里遍地都是），全部片段齐备才算答对
3. 优先出这两种题型：
   - "引用条款号 + 被引用条款的要求或数值"：标准里如「5.3.2 要求作业前确认什么指标，
     该指标限值是多少」；法规里如「第四条要求工程招标适用哪部法律，那部法律对中标
     通知书的发出时限是怎么规定的」——**法规尤其爱这么写**，`本法第X条`、
     `本条例第X条`、`依照第X条规定` 这些都是现成的跨条款引用
   - "术语定义 + 正文使用"：如「什么叫动火作业，一级动火作业的审批要求是什么」；
     法规里如「什么是集中采购，集中采购目录由谁确定和公布」
4. 每个片段都要**足够独特**：片段若在全文里出现多次，随便召回哪一块都能凑齐，这题就废了
5. 这类问题专门用来区分"小块检索"和"父块检索"：两处证据能被同一个 200 字符的小块
   同时装下的，不要出
6. 如果片段提到别的法规（如「适用《中华人民共和国招标投标法》」），**不要**针对那部
   法规的内容出题 —— 它不在本语料里，答案必然判不中

只输出 JSON 数组，不要任何解释、不要 markdown 代码块：
[{{"question": "...", "answers": ["片段一", "片段二"], "note": "需要结合哪两处信息"}}]

片段：
---
{text}
---"""

NEGATIVE_PROMPT = """下面是中文文档的开头部分，用于了解文档主题。

请生成 {n} 个**看起来和文档主题相关、但文档里其实没有答案**的问题。
要求：问题要自然、像一个真实用户会问的，但文档中确实找不到答案。
例如文档只讲了 A 省的统计数据，就问 B 省的情况；文档只覆盖 2024 年，就问 2020 年。

只输出 JSON 数组，不要任何解释、不要 markdown 代码块：
[{{"question": "...", "why_unanswerable": "为什么文档里没有答案"}}]

文档开头：
---
{text}
---"""


# 断句符刻意**不含** `.` —— SOP 的条款号 5.3.2、参数 0.6MPa 里全是点，
# 按 `.` 断句会把条款号切成 "5" / "3" / "2"，答案片段随之失去意义。
_SENT_END = re.compile(r"[。！？；!?;]")


def _hard_split(p: str, size: int) -> list[str]:
    """超长段落兜底：优先在最后一个句末断，但断点必须过半，否则硬切。

    语料按规范写（每个段落远小于 size，见 README 的 R2）时这条路径不该触发；
    真触发了说明语料没按规范写。不预切的话整段会被塞进一个片段，而这个片段
    随后原样喂给模型出题 —— 一个 2000 字符的"片段"里混着十几条互不相干的
    条款，问出来的题会横跨整个片段，cross 题的证据距离也失去意义。
    """
    out, rest = [], p
    while len(rest) > size:
        cut = -1
        for m in _SENT_END.finditer(rest[:size]):
            cut = m.end()
        if cut <= size // 2:
            cut = size
        out.append(rest[:cut])
        rest = rest[cut:]
    if rest.strip():
        out.append(rest)
    return out


def segment(text: str, size: int = SEGMENT_CHARS) -> list[str]:
    """按空行分段并攒到 size 字符左右，尽量不切断段落。"""
    paras: list[str] = []
    for p in re.split(r"\n\s*\n", text):
        p = p.strip()
        if not p:
            continue
        paras.extend(_hard_split(p, size) if len(p) > size else [p])

    out, buf = [], ""
    for p in paras:
        if buf and len(buf) + len(p) > size:
            out.append(buf)
            buf = p
        else:
            buf = f"{buf}\n\n{p}" if buf else p
    if buf:
        out.append(buf)
    return out


def call_llm(base_url: str, api_key: str, model: str, path: str, prompt: str,
             timeout: int = 180, retries: int = 3) -> str:
    url = base_url.rstrip("/") + path
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.3,
    }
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
    raise SystemExit(f"调用模型失败（{retries} 次）：{last}")


def parse_json_array(text: str) -> list[dict]:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\[.*\]", text, re.S)
        if not m:
            raise
        data = json.loads(m.group(0))
    if not isinstance(data, list):
        raise ValueError("模型没有返回数组")
    return data


def mark_verbatim(items: list[dict], corpus_norm: str) -> int:
    """给每条打上 verbatim 标记：答案是否真是原文的逐字片段。

    整个评估用的是"注入上下文里有没有这个字符串"的字符包含判定，所以答案一旦
    被模型改写过（哪怕只改一个标点），它就不再可能被判定命中 —— 那不是模型答错，
    是评估数据本身坏了。这一条把这类错误在人工抽查之前就挑出来。
    """
    bad = 0
    for it in items:
        if it["type"] == "negative":
            it["verbatim"] = True
            continue
        ok = bool(it["answers"]) and all(em.norm(a) in corpus_norm for a in it["answers"])
        it["verbatim"] = ok
        if not ok:
            bad += 1
    return bad


def mark_ambiguity(items: list[dict], corpus_norm: str) -> int:
    """每个答案片段在原文里出现几次；>1 说明这道题不区分。

    跨句题要的是"两处证据必须同时到场"，但如果某个片段在原文里出现十几次
    （法条里"五万元以上五十万元以下罚款"就是），那随便召回哪一块都凑得齐 ——
    题目退化成白送分，还会把三组的 recall 一起抬上去、互相抵消，纯噪声。
    出现次数 > 1 的，要么换成更独特的片段，要么删掉。

    answer_hits 取**最少**的那一片段，answer_hits_max 取**最多**的那一片段。
    跨句题只要有一个片段不独特，整题就能靠乱召回凑齐，所以人工抽查要看
    answer_hits_max（fact 题只有一个片段，两个值相同）。
    """
    amb = 0
    for it in items:
        if it["type"] == "negative":
            it["answer_hits"] = it["answer_hits_max"] = 0
            continue
        hits = [corpus_norm.count(em.norm(a)) for a in it["answers"]]
        it["answer_hits"] = min(hits) if hits else 0
        it["answer_hits_max"] = max(hits) if hits else 0
        if it["answer_hits_max"] > 1:
            amb += 1
    return amb


def _in_one_window(raw: str, frags: list[str], window: int = 200) -> bool:
    """全部答案片段能否塞进同一个 window 字符的滑窗。

    子块就是 200 字符级别的一段连续文字。片段全都落在一个窗口里 = 单层小块
    也装得下 = 这道 cross 题测不出 A 和 C 的差别，是废题。
    """
    frags = [f.strip() for f in frags if f and f.strip()]
    if not frags:
        return False
    head = frags[0]
    pos = raw.find(head)
    while pos != -1:
        # 窗口起点必须早于 head 且不能晚到把 head 挤出右端
        for start in range(max(0, pos + len(head) - window), pos + 1):
            seg = raw[start:start + window]
            if all(f in seg for f in frags):
                return True
        pos = raw.find(head, pos + 1)
    return False


def mark_cross_window(items: list[dict], corpus_raw: str) -> int:
    """cross 题标记：答案片段是否全都落在同一个 200 字符窗口里。

    只对 cross 题有意义 —— fact 题的答案本来就是连续片段，必定在一个窗口里。
    判为废题的（cross_window=true）直接删，别去改，改了多半还是落回同一个窗口。
    """
    waste = 0
    for it in items:
        if it["type"] != "cross":
            continue
        it["cross_window"] = _in_one_window(corpus_raw, it["answers"])
        if it["cross_window"]:
            waste += 1
    return waste


# 只在答案退化到一两个字时才报警。**不要**拿长度当"答案太泛"的判据：
# SOP 语料里最值钱的答案恰恰是 `8h` `23.5%` `5m` `一年` 这种"完整参数 + 单位"，
# 它们短但唯一。判据是唯一性，那由 answer_hits_max 直接量。
MIN_ANSWER_CHARS = 2


def mark_answer_len(items: list[dict]) -> int:
    """最短答案片段的字符数，随 golden 一起写出去供人工参考（< 2 才报警）。"""
    short = 0
    for it in items:
        if it["type"] == "negative":
            it["answer_chars"] = 0
            continue
        it["answer_chars"] = min((len(a) for a in it["answers"]), default=0)
        if it["answer_chars"] < MIN_ANSWER_CHARS:
            short += 1
    return short


def gen(segments: list[tuple[str, str]], prompt_tpl: str, n: int, args, prefix: str,
        kind: str) -> list[dict]:
    items: list[dict] = []
    for i, (name, text) in enumerate(segments):
        print(f"  [{prefix}] {i + 1}/{len(segments)} {name} ({len(text)} 字符)")
        try:
            raw = call_llm(args.base_url, args.api_key, args.model, args.path,
                           prompt_tpl.format(n=n, text=text))
            for j, obj in enumerate(parse_json_array(raw)):
                q = (obj.get("question") or "").strip()
                if not q:
                    continue
                if kind == "cross":
                    # 跨句题给多个片段，评估时要求全部命中（见 eval_metrics.contains_all）
                    ans = [s.strip() for s in (obj.get("answers") or [])
                           if isinstance(s, str) and s.strip()]
                else:
                    a = (obj.get("answer") or "").strip()
                    ans = [a] if a else []
                if kind != "negative" and not ans:
                    continue
                items.append({
                    "id": f"{prefix}-{i + 1:02d}-{j + 1}",
                    "question": q,
                    "answers": ans,
                    "type": kind,
                    "source": name,
                    "note": (obj.get("note") or obj.get("why_unanswerable") or "").strip(),
                    "reviewed": False,
                })
        except Exception as e:  # noqa: BLE001
            print(f"    跳过（失败：{e}）", file=sys.stderr)
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-dir", type=Path, default=Path("corpus"))
    ap.add_argument("--out", type=Path, default=Path("golden/golden.jsonl"))
    ap.add_argument("--config-id", type=int, default=None,
                    help="model_config.id（CHAT），直接读库里的 base_url/api_key/model")
    ap.add_argument("--base-url")
    ap.add_argument("--api-key")
    ap.add_argument("--model")
    ap.add_argument("--path", default="/v1/chat/completions")
    ap.add_argument("--fact-per-seg", type=int, default=2)
    ap.add_argument("--cross-per-seg", type=int, default=1)
    ap.add_argument("--cross-segs", type=int, default=6,
                    help="在多少个片段上出跨句题（均匀取样）。废题率不低，"
                         "要够用的 cross 样本量就得把覆盖面放大")
    ap.add_argument("--negatives", type=int, default=5)
    ap.add_argument("--mysql-host", default="localhost")
    ap.add_argument("--mysql-port", type=int, default=3306)
    ap.add_argument("--mysql-user", default="root")
    ap.add_argument("--mysql-password", default="")
    ap.add_argument("--mysql-database", default="saa_data_agent")
    args = ap.parse_args()

    if args.config_id is not None:
        args.base_url, args.api_key, args.model, args.path = em.load_model_config(
            args, args.config_id, "CHAT")
    elif not (args.base_url and args.api_key and args.model):
        raise SystemExit("模型配置：给 --config-id <model_config.id>，"
                         "或同时给 --base-url / --api-key / --model")

    docs = sorted(args.corpus_dir.glob("*.txt"))
    if not docs:
        raise SystemExit(f"{args.corpus_dir} 下没有 .txt 语料")

    fact_segs: list[tuple[str, str]] = []
    for d in docs:
        for i, s in enumerate(segment(d.read_text(encoding="utf-8"))):
            fact_segs.append((f"{d.stem}#{i + 1}", s))
    print(f"语料 {len(docs)} 份，切成 {len(fact_segs)} 个生成片段\n")

    items: list[dict] = []
    print("生成事实性问题：")
    items += gen(fact_segs, FACT_PROMPT, args.fact_per_seg, args, "fact", "fact")

    print(f"\n生成跨句问题（均匀取 {args.cross_segs} 个片段）：")
    step = max(1, len(fact_segs) // args.cross_segs)
    items += gen(fact_segs[::step][:args.cross_segs], CROSS_PROMPT,
                 args.cross_per_seg, args, "cross", "cross")

    print("\n生成负样本：")
    head = (docs[0].stem, docs[0].read_text(encoding="utf-8")[:1500])
    items += gen([head], NEGATIVE_PROMPT, args.negatives, args, "neg", "negative")

    corpus_raw = "\n".join(d.read_text(encoding="utf-8") for d in docs)
    corpus_norm = em.norm(corpus_raw)
    bad = mark_verbatim(items, corpus_norm)
    amb = mark_ambiguity(items, corpus_norm)
    waste = mark_cross_window(items, corpus_raw)
    short = mark_answer_len(items)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    by_type: dict[str, int] = {}
    for it in items:
        by_type[it["type"]] = by_type.get(it["type"], 0) + 1
    print(f"\n写出 {len(items)} 条 -> {args.out}")
    print("  分类: " + ", ".join(f"{k}={v}" for k, v in by_type.items()))
    if bad:
        print(f"  [warn] {bad} 条的答案不是原文逐字片段（verbatim=false），"
              f"这些**必然**判不中，优先删掉或改正")
    else:
        print("  全部答案都是原文逐字片段")
    if amb:
        print(f"  [warn] {amb} 条的某个答案片段在原文里出现不止一次（answer_hits_max>1），"
              f"这些题不区分 —— 随便召回哪一块都能凑齐，只会把三组一起抬高，是噪声")
    if waste:
        print(f"  [warn] {waste} 条 cross 题的答案片段全落在同一个 200 字符窗口里"
              f"（cross_window=true），小块也装得下 —— 这是废题，**必删**")
    if short:
        print(f"  [warn] {short} 条的最短答案片段不足 {MIN_ANSWER_CHARS} 字符"
              f"（answer_chars 太小），随便命中一个字就算中，测不出检索质量")
    print("\n下一步（必须做）：人工过一遍 golden.jsonl。处理顺序：")
    print("  1) verbatim=false      —— 必然判不中，删或改")
    print("  2) answer_hits_max>1   —— 不区分，换成更独特的片段或删")
    print("  3) cross_window=true   —— cross 题废题，必删（改了多半还是同一个窗口）")
    print(f"  4) answer_chars<{MIN_ANSWER_CHARS}      —— 片段太短，换片段")
    print("  5) 剩下的逐条看问题是否胡说、答案是否贴切")
    print("  6) 通过的加 \"reviewed\": true —— 只有 reviewed=true 的会被计入")


if __name__ == "__main__":
    main()
