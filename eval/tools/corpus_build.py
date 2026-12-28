"""把 html_to_text.py 抽出来的正文整理成评估语料，并做静态校验。

`html_to_text.py` 抽出来的标准 / 法规正文直接当语料是不能用的，它有两个毛病：

- **条款号单独成行**（`5` / `5.1` / `第一条` / `a）`）。单独成段就是几个字符的段落，
  切出来的子块也是一句话都装不下的碎片，进向量库纯属噪声。
- **一个自然段被拆成多行**（PDF/HTML 的硬换行所致）。切割器按段落打包，
  于是子块和父块的边界都落在半句话上。

所以这里合并一次：行尾不是句末标点的行，与下一行并回同一段；条款号并进它后面
的正文。再顺手剔掉封面 / 目次 / 规范性引用文件清单这类没有检索意义的样板段落。

两种语料都吃：标准用 `5.3.2` 式数字条款号，法规用 `第X条` / `第X章`。

整理完用 `--check` 静态校验一遍（规范见 eval/README 的 R1–R8），全绿再拿去入库。

用法：
    python tools/html_to_text.py raw/gb30871.html corpus/_gb30871.txt
    python tools/corpus_build.py corpus/_gb30871.txt corpus_eval/eval_corpus.txt \\
        --from "1 范围" --to "附录A" \\
        --drop-range "2 规范性引用文件" "3 术语和定义"

    python tools/html_to_text.py raw/cg_law.html corpus/_cg_law.txt
    python tools/corpus_build.py corpus/_cg_law.txt corpus/_p1.txt \\
        --from "第一章" --to "相关链接"

    python tools/corpus_build.py --check corpus_eval/eval_corpus.txt

法规页面末尾的页脚导航（`相关链接` / `扫一扫` / `附件：` 之后那一大坨）
必须用 `--to` 切掉 —— 那是单段 1600+ 字符的全省厅局名单，不切会撑破 R2。
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

# 句末标点。逗号不在其中 —— 逗号断开的半句必须和后半句留在同一段。
_SENT_END = "。！？；：!?;:"

# 条款号：`5` `5.1` `4.10` `13.2`。每级最多两位 —— 放宽到 \d+ 的话，
# 正文里 "……GB 50016、GB 50160、GB" 换行后的续行 "50074 规定的甲、乙类区域……"
# 会被当成新条款开头，一句重要条款就被拦腰截断。
_CLAUSE_NO = r"\d{1,2}(?:\.\d{1,2})*"

# 法规条款号：`第一条` `第十二条` `第一百零三条`、章 `第一章`、节 `第三节`。
# 和上面的数字条款号并存 —— 标准（GB/AQ）用 `5.3.2`，法规用 `第X条`，
# 同一套整理流程要能同时吃这两种语料。**不做 `\s` 强制**：法规正文里
# `第一条根据……`（无空格）也常见，强制空白会把它当续行并进上一段。
_ARTICLE_NO = r"第[一二三四五六七八九十百零〇\d]+(?:条|章|节)"

# 新的条款 / 列表项开头：`5.1 作业前……`、`第一条 ……`、`a） ……`、`附录 A`。
# 命中它说明这一行不是上一行的续行，必须另起一段。
# 数字条款号后面**必须跟空白**，否则表格残留的 `1.7` `220` 也会被当成条款号。
# 标准号（`GB` `JB/T`）**刻意不算**开头 —— 正文里 "……并符合 JB/T 450 的要求。" 的
# 续行也是这个形状，当成开头同样会截断句子。
_ITEM_START = re.compile(rf"^(?:{_CLAUSE_NO}\s|{_ARTICLE_NO}|[a-zA-Z]）|附录\s*[A-Z])")

# 只剩一个条款号的段落（`5`、`5.1`、`第一条`、`a）`）—— 合并之后不该再出现
_BARE_NUMBER = re.compile(rf"^(?:{_CLAUSE_NO}|{_ARTICLE_NO}|[a-zA-Z][）)])$")

# 目次行：标题后面跟一长串点号再接页码（`范围........... 3`）
_TOC_LINE = re.compile(r"\.{4,}")

# 表格残留：整段只有数字和分隔符。表格被 html_to_text 抽成一行一个单元格之后，
# 单元格之间的对应关系已经丢了，留着只会污染向量库（"1.7" 这种段落检索不出任何语义）。
_TABLE_RESIDUE = re.compile(r"^[\d.．\s～~\-—/、%]+$")

MAX_PARAGRAPH_CHARS = 1000  # ParagraphTextSplitter 超过这个值才走"大段落"分支
WARN_PARAGRAPH_CHARS = 900  # 留点余量，超了说明语料该重排


def _join(a: str, b: str) -> str:
    """续行拼接：只在纯中文之间不补空格。

    两边都是中文说明这一整句本来就被硬换行拆开了（`……动火、进入受限空间、盲板抽堵` +
    `、高处作业……`），补空格反而把词切开。只要有一边是 ASCII 就补 —— 否则
    `inflammable` + `and explosive area` 会粘成 `inflammableand`。
    """
    return a + b if not (a[-1].isascii() or b[0].isascii()) else f"{a} {b}"


def to_paragraphs(text: str) -> list[str]:
    """行 -> 段落：行尾不是句末标点且下一行不是新条款的，并回同一段。"""
    paras: list[str] = []
    cur = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if not cur:
            cur = line
        elif cur[-1] in _SENT_END or _ITEM_START.match(line):
            paras.append(cur)
            cur = line
        else:
            cur = _join(cur, line)
    if cur:
        paras.append(cur)
    return paras


def drop_boilerplate(paras: list[str]) -> list[str]:
    """剔掉目次行和表格残留数值。

    这两个都是"抽取产物"而不是原文内容：目次行的页码在向量库里毫无意义；表格
    被抽成一行一个单元格之后，单元格之间的对应关系已经丢了，`1.7` `220` 这种
    段落既检索不出语义，也会让划分出来的小块全是数字。
    """
    out, toc, residue = [], [], []
    for i, p in enumerate(paras):
        if _TOC_LINE.search(p):
            toc.append(i)
        elif _TABLE_RESIDUE.match(p) and not _BARE_NUMBER.match(p):
            residue.append(i)
        else:
            out.append(p)
    if toc:
        print(f"  丢掉 {len(toc)} 段目次行（标题 + 点号 + 页码）")
    if residue:
        sample = [paras[i] for i in residue[:4]]
        print(f"  丢掉 {len(residue)} 段表格残留数值，例如 {sample}")
    return out


def _find(paras: list[str], prefix: str, what: str) -> int:
    i = next((k for k, p in enumerate(paras) if p.startswith(prefix)), None)
    if i is None:
        raise SystemExit(f"{what} 找不到以「{prefix}」开头的段落")
    return i


def window(paras: list[str], frm: str | None, to: str | None) -> list[str]:
    """只保留 [--from, --to) 之间的段落（定位靠段落开头的前缀）。

    html_to_text.py 的 --start-marker / --end-marker 是在空白折叠**之前**匹配的，
    标准正文里"1 范围"这种带空格的标题匹配不上。所以剪裁放在这里做 ——
    此时段落已经合并好，前缀匹配稳。
    """
    i = _find(paras, frm, "--from") if frm else 0
    j = _find(paras, to, "--to") if to else len(paras)
    if j <= i:
        raise SystemExit(f"--to 必须排在 --from 之后（{i} -> {j}）")
    print(f"  保留第 {i + 1}–{j} 段（起：{paras[i][:24]}…），共 {j - i} 段")
    return paras[i:j]


def drop_range(paras: list[str], start: str, end: str) -> list[str]:
    """丢掉 [start, end) 之间的段落 —— 用来剔掉"规范性引用文件"这种纯清单。"""
    i = _find(paras, start, "--drop-range")
    j = next((k for k in range(i + 1, len(paras)) if paras[k].startswith(end)), None)
    if j is None:
        raise SystemExit(f"--drop-range 找不到以「{end}」开头的结束段落")
    print(f"  丢掉第 {i + 1}–{j} 段（{paras[i][:20]}… → {paras[j][:20]}…），共 {j - i} 段")
    return paras[:i] + paras[j:]


def parent_count(paras: list[str], chunk_size: int) -> int:
    """父块数量的精确值。

    这里只在"没有段落超过 chunk_size"（下面 check 会断言）时有效：那种情况下
    ParagraphTextSplitter 只会走"普通段落累积"这条路径，等价于按 \n\n 贪心打包。
    """
    n, cur = 0, 0
    for p in paras:
        need = cur + (2 if cur else 0) + len(p)
        if cur and need > chunk_size:
            n += 1
            cur = len(p)
        else:
            cur = need
    return n + (1 if cur else 0)


def check(path: Path, chunk_size: int) -> bool:
    text = path.read_text(encoding="utf-8")
    paras = text.split("\n\n")
    if paras and paras[-1].endswith("\n"):
        paras[-1] = paras[-1][:-1]
    lens = [len(p) for p in paras]
    ok = True

    def fail(msg: str) -> None:
        nonlocal ok
        ok = False
        print(f"  FAIL  {msg}")

    def warn(msg: str) -> None:
        print(f"  WARN  {msg}")

    print(f"校验 {path}")

    # R1 段落之间恰好一个空行
    if "\n\n\n" in text:
        fail("存在连续空行（\\n\\n\\n）—— 段落分隔必须是恰好一个空行")
    if any("\n" in p for p in paras):
        fail("段落内部还有换行 —— 有一段没合并干净")
    else:
        print("  PASS  段落之间恰好一个空行（R1）")

    # R2 最长段落不超过父块 chunkSize（超过就会走 splitLargeParagraph，`.` 会被当断句符）
    if lens and max(lens) > chunk_size:
        fail(f"最长段落 {max(lens)} 字符 > {chunk_size}："
             f"会触发 splitLargeParagraph，条款号 5.3.2 / 参数 0.6MPa 会被切碎（R2）")
    elif lens and max(lens) > WARN_PARAGRAPH_CHARS:
        warn(f"最长段落 {max(lens)} 字符，逼近 {chunk_size}，建议重排（R2）")
    else:
        print(f"  PASS  最长段落 {max(lens) if lens else 0} 字符 < {chunk_size}（R2）")

    # R4 不要表格竖线
    bad = [p for p in paras if "|" in p]
    if bad:
        fail(f"{len(bad)} 段含表格竖线 `|`（R4）：{bad[0][:40]}…")
    else:
        print("  PASS  没有表格竖线（R4）")

    # R6 条款号必须并进正文，不能单独成段
    bare = [p for p in paras if _BARE_NUMBER.match(p)]
    if bare:
        fail(f"{len(bare)} 段只剩一个条款号（R6）：{', '.join(bare[:5])}")
    else:
        print("  PASS  没有只剩条款号的段落（R6）")

    if lens:
        print(f"  ---- 段落 {len(paras)} 段 / 共 {sum(lens)} 字符 / "
              f"最短 {min(lens)} 最长 {max(lens)} 平均 {sum(lens) // len(lens)}")
        print(f"  ---- 按 chunkSize={chunk_size} 打包 -> 父块 {parent_count(paras, chunk_size)} 个")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path, nargs="?")
    ap.add_argument("dst", type=Path, nargs="?")
    ap.add_argument("--from", dest="frm", metavar="PREFIX",
                    help="只保留以 PREFIX 开头的段落及其之后（去掉封面/目次/前言）")
    ap.add_argument("--to", metavar="PREFIX",
                    help="只保留到以 PREFIX 开头的段落之前（去掉附录）")
    ap.add_argument("--drop-range", nargs=2, metavar=("START", "END"),
                    help="丢掉从 START 到 END 之前的段落（剔样板清单用）")
    ap.add_argument("--chunk-size", type=int, default=MAX_PARAGRAPH_CHARS)
    ap.add_argument("--check", action="store_true", help="只校验 dst（或 src）不写文件")
    args = ap.parse_args()

    if args.check:
        target = args.dst or args.src
        if not target:
            raise SystemExit("--check 要给一个文件")
        if not check(target, args.chunk_size):
            raise SystemExit("校验未通过")
        return

    if not (args.src and args.dst):
        raise SystemExit("要同时给输入的原始文本和输出的语料路径")

    paras = to_paragraphs(args.src.read_text(encoding="utf-8"))
    paras = drop_boilerplate(paras)
    paras = window(paras, args.frm, args.to)
    if args.drop_range:
        paras = drop_range(paras, *args.drop_range)
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    args.dst.write_text("\n\n".join(paras) + "\n", encoding="utf-8")
    print(f"整理完成 -> {args.dst}（{len(paras)} 段 / "
          f"{sum(len(p) for p in paras)} 字符）")

    if not check(args.dst, args.chunk_size):
        raise SystemExit("校验未通过，语料不能拿来入库")


if __name__ == "__main__":
    main()
