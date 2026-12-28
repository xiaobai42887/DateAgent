"""HTML -> 纯文本，专为构造 RAG 评估语料。

只用标准库，不引入依赖。相比 BeautifulSoup 的特点：
- 跳过 script/style/noscript
- 块级标签换行，<br> 换行
- 表格转成 " | " 分隔的行，保留 <caption> 作为表标题
  （表格内容不能被吃掉，它是评估"表格切分"和 RAGAS Context Recall 误判的测试点）
- 连续空行折叠
"""

import argparse
import html
import re
from html.parser import HTMLParser
from pathlib import Path

# 只有成对出现的容器才能进 skip 计数。meta/link/br 这类自闭合标签
# 永远没有对应的 </xxx>，放进来会让 skip_depth 只增不减，整页被吞掉。
SKIP_TAGS = {"script", "style", "noscript", "head"}

VOID_TAGS = {
    "area", "base", "br", "col", "embed", "hr", "img",
    "input", "link", "meta", "param", "source", "track", "wbr",
}

BLOCK_TAGS = {
    "p", "div", "br", "h1", "h2", "h3", "h4", "h5", "h6",
    "li", "tr", "table", "section", "article", "blockquote", "pre",
}
CELL_TAGS = {"td", "th"}


class Extractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.skip_depth = 0
        self.cell_depth = 0      # >0 表示正在单元格内
        self.row_has_cell = False

    def _newline(self, count=1):
        self.parts.append("\n" * count)

    def _open(self, tag, attrs):
        if tag in VOID_TAGS:
            if tag == "br":
                # 单元格内的换行不能断行，否则一行一条数据，表格结构全毁
                self.parts.append(" " if self.cell_depth else "\n")
            elif tag == "img":
                alt = (dict(attrs).get("alt") or "").strip()
                if alt:
                    self.parts.append(f"[图: {alt}]")
            return

        if tag == "tr":
            self._newline()
            self.row_has_cell = False
            return
        if tag in CELL_TAGS:
            if self.row_has_cell:
                self.parts.append(" | ")
            self.row_has_cell = True
            self.cell_depth += 1
            return
        if tag == "caption":
            self._newline()
            self.parts.append("表: ")
            return

        if tag in BLOCK_TAGS:
            if self.cell_depth:
                self.parts.append(" ")   # 单元格里的 <p>/<div> 只当空格
            else:
                self._newline()

    def handle_starttag(self, tag, attrs):
        if tag in SKIP_TAGS:
            self.skip_depth += 1
            return
        if self.skip_depth:
            return
        self._open(tag, attrs)

    def handle_startendtag(self, tag, attrs):
        if self.skip_depth:
            return
        self._open(tag, attrs)

    def handle_endtag(self, tag):
        if tag in SKIP_TAGS:
            self.skip_depth = max(0, self.skip_depth - 1)
            return
        if self.skip_depth:
            return
        if tag in CELL_TAGS:
            self.cell_depth = max(0, self.cell_depth - 1)
            return
        if tag in BLOCK_TAGS or tag == "caption":
            if self.cell_depth:
                self.parts.append(" ")
            else:
                self._newline()

    def handle_data(self, data):
        if self.skip_depth:
            return
        self.parts.append(data)


def clean(text: str, start_marker: str | None = None, end_marker: str | None = None) -> str:
    text = html.unescape(text)
    text = text.replace("　", " ").replace("\xa0", " ")
    if start_marker:
        idx = text.find(start_marker)
        if idx < 0:
            raise SystemExit(f"找不到起始标记: {start_marker}")
        text = text[idx:]
    if end_marker:
        idx = text.find(end_marker)
        if idx >= 0:
            text = text[:idx]

    text = re.sub(r"[ \t]+", " ", text)
    lines = [ln.strip() for ln in text.split("\n")]
    out = []
    blank = 0
    for ln in lines:
        if not ln or ln == "|":
            blank += 1
            if blank <= 1:
                out.append("")
            continue
        blank = 0
        out.append(ln)
    return "\n".join(out).strip() + "\n"


def read_html(path: Path) -> str:
    """按 <meta charset> 解码。

    中文标准/法规站点大量还在用 gb2312/gbk，硬按 utf-8 读会整篇乱码，
    而乱码是"看起来能跑但结果是错的"那种坏法，所以这里按声明解码。
    """
    raw = path.read_bytes()
    m = re.search(rb"charset=[\"']?([\w-]+)", raw[:4096], re.I)
    enc = m.group(1).decode("ascii", "ignore") if m else "utf-8"
    try:
        return raw.decode(enc)
    except (LookupError, UnicodeDecodeError):
        return raw.decode("utf-8", errors="replace")


def convert(path: Path, start_marker=None, end_marker=None) -> str:
    parser = Extractor()
    parser.feed(read_html(path))
    return clean("".join(parser.parts), start_marker, end_marker)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--start-marker", default=None, help="从该字符串处开始截取（去掉网页导航）")
    ap.add_argument("--end-marker", default=None, help="在该字符串处截断（去掉页脚）")
    args = ap.parse_args()

    text = convert(args.src, args.start_marker, args.end_marker)
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    args.dst.write_text(text, encoding="utf-8")

    lines = text.splitlines()
    nonempty = [ln for ln in lines if ln.strip()]
    avg = len(text) // max(1, len(nonempty))
    print(f"{args.src.name} -> {args.dst}")
    print(f"  字符数      : {len(text)}")
    print(f"  非空行数    : {len(nonempty)}")
    print(f"  平均行长    : {avg}")
    print(f"  表格行      : {sum(1 for ln in lines if ' | ' in ln)}")
    print("  --- 前 5 行 ---")
    for ln in nonempty[:5]:
        print("   ", ln[:110])


if __name__ == "__main__":
    main()
