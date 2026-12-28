# 父子分块量化评估

对照"父子分块"和两种单层切割基线，回答一个问题：**同样的 token 预算下，父子分块
的召回率是不是更高？**

主体是 L1 检索层 —— 不调 LLM 当裁判，指标是纯确定性的字符包含判定，跑一次几分钱。
要「答案正确率」这类生成层指标，用 `tools/eval_answer.py`（见第 5 步），那一层要真调模型。

---

## 三组对照

| 组 | 检索单元 | 生成单元 | 怎么配 |
|---|---|---|---|
| **A** 小块直用 | 200 | 200 | `text-splitter.chunk-size=200` + `splitter_type=sentence` |
| **B** 大块直用 | 1000 | 1000 | `text-splitter.chunk-size=1000` + `splitter_type=paragraph` |
| **C** 父子分块 | 200 | 1000 | `splitter_type=parent_child`（父 paragraph@1000 / 子 sentence@200，走 `parent-child.*` 配置，不读共享 chunk-size） |

A 的切法故意选 `sentence`、B 选 `paragraph`，是为了让三组的**切割器**也一一对应：
C 的子块切法 = A，C 的父块切法 = B。不然差异里混着"切法不同"和"分层不同"两个变量。

### 为什么画曲线而不是比单点

三组在同一个 `topK` 下注入的字符数差 5 倍（8×200 vs 8×1000）。固定 topK，A 必然
"省 token"；固定 token，C 必然"内容全"——怎么比都是耍流氓。所以横轴取**注入字符数**、
纵轴取 **recall**，扫 k=1..16，再按字符预算插值比较。

---

## 题型必须分开看

这是整套评估里最容易做错的地方，也是第一版自检脚本暴露出来的：

**A 的最小注入单元只有 200 字符。** 同样 1000 字符的预算，A 能塞进 5 个不同主题的
小块，"多取几个"就把覆盖率凑出来了。C 的最小单元是一整个 1000 字符的父块，这个
维度上 A 很难被打败。

C 的优势只体现在一种题上：**答案需要两处相距很远的证据同时到场**。200 字符的子块
物理上装不下，1000 字符的父块装得下。所以：

- golden set 里必须有足量 `type=cross` 的题
- **跨句题用"全部答案片段都命中"判定，不能用"命中任一"** —— 否则跨句题和单句题
  测的是同一件事，`contains_all` 就是这个口径（`eval_metrics.covered`）
- 报告必须按题型拆分（`recall_fact` / `recall_cross`），否则两种相反的效应互相
  抵消，总 recall 看起来"差不多"

`gen_golden.py` 生成的 cross 题带**多个**答案片段，就是为这个口径准备的。

---

## 前置条件

1. **模型已配置。** `model_config` 里要有两条：
   - `model_type=EMBEDDING` —— 入库和评估都要用。**入库时必须配好**，否则向量库是空的
   - `model_type=CHAT` —— 生成 golden set（第 2 步）和跑生成层评估（第 5 步）用

   两个脚本都用 `--embed-config-id` / `--config-id` 直接读这两条记录，
   api_key 不用抄进命令行，而且保证评的就是生产在用的那个模型。
2. `pip install requests pymysql matplotlib numpy`
3. MySQL 在跑，库名 `saa_data_agent`（脚本的默认值，和 `application.yml` 一致），
   且 `agent_knowledge_chunk` 表已建（`schema.sql` 里那条 DDL）。

当前这台机器上这些都已就绪。`--embed-config-id` 填 `model_config` 里 **EMBEDDING 那条
当前激活的 id**（写这份文档时是 `id=3` = `qwen3.7-text-embedding`；换过模型就要改），
`--chat-config-id` / `--config-id` 填 CHAT 那条（`id=1` = `deepseek-chat`）。
注意 `id` 是环境相关的，别照抄 —— 用 `SELECT id, model_type, model_name, is_active
FROM model_config WHERE is_deleted=0;` 查一下。

---

## 步骤

### 0. 先跑自检（不花一分钱、不连网）

```bash
cd eval/tools && python selftest.py
```

用**词袋向量**当玩具 embedding（不是真 embedding，但方向和真的一样：大块被无关
内容稀释、方向被平均掉）。校验 vectorstore 解析、全角半角归一化、父块去重、
父块查不到时退回子块、MRR、以及 token-recall 曲线本身是否成立。

改过评估脚本就先跑这个。全绿再往下。

### 1. 准备语料

语料是整套评估里**唯一的"算法输入"**，比脚本更容易出错。现在的语料是
**采购 / 招投标法规三合一**（31483 字符 → 626 段 → 34 个父块 / 约 157 个子块）：

| 文档 | 来源 | 规模 |
|---|---|---|
| 中华人民共和国政府采购法 | jl.gov.cn | 8945 字符 / 88 条 |
| 中华人民共和国政府采购法实施条例 | zfcg.sz.gov.cn | 10659 字符 / 79 条 |
| 中华人民共和国招标投标法实施条例 | gov.cn 国务院公报 | 11835 字符 / 84 条 |

选它是因为**条款体 + 交叉引用**才是父子分块的主场：一是按 `第X条` 编号，
二是**互相引用**——`本法第二十二条`、`本条例第十五条`、`依照第X条规定`
（实施条例里光"政府采购法第X条"就出现 21 次），cross 题的答案天然分两处、
相隔几千字符，这正是 200 字符的小块装不下、1000 字符的父块装得下的场景。
统计公报那种横向罗列的题材各段互不相干，小块本来就够用，父子分块**测不出优势**。

> 上一版语料是 GB 30871—2022《危险化学品企业特殊作业安全规范》正文
> （15308 字符 → 17 个父块），对应的 golden 存档在 `golden/golden_sop_gb30871.jsonl`，
> 中间产物在 `corpus/_gb30871.txt`。换回来只要重跑 1.2 的整理命令。

#### 1.1 抽取

`raw/` 放原始 HTML，`html_to_text.py` 抽正文（会按 `<meta charset>` 自动解码，
中文标准站点很多还是 gbk）：

```bash
cd eval
python tools/html_to_text.py raw/gb30871.html corpus/_gb30871.txt   # 标准（GB 30871）
# 法规（3 份，各自抽）
python tools/html_to_text.py raw/cg_law.html corpus/_cg_law.txt     # 政府采购法
python tools/html_to_text.py raw/cg_reg.html corpus/_cg_reg.txt     # 政府采购法实施条例
python tools/html_to_text.py raw/zb_reg.html corpus/_zb_reg.txt     # 招标投标法实施条例
```

**抽完先看 `平均行长`**：法规站点常常整页正文塞在一个 `<div>` 里、没有 `<p>`，
抽出来就是**一整段上万字符**（gov.cn 的政府采购法实施条例、招标投标法实施条例
都是这样，同一个文件换个子站就有 `<p>`）。`--check` 的 R2 会拦住它，
但拦住的报错是"最长段落 N 字符"，不会告诉你换源更快 —— 所以抽完先扫一眼
平均行长，异常就换一个子站（本站点 `zj*` / `sz*` / `gd*` 的公报类版面结构通常最好）。

#### 1.2 整理 + 静态校验

抽出来的正文**不能直接用**：条款号（`5` / `5.1` / `第一条` / `a）`）单独成行，
一个自然段也被硬换行拆成好几行。`corpus_build.py` 负责合并这两者，
再剔掉目次 / 封面 / 前言 / 规范性引用文件清单 / 表格残留数值：

```bash
# 标准（GB/AQ）：条款号是 5.3.2 这种
python tools/corpus_build.py corpus/_gb30871.txt corpus_eval/eval_corpus.txt \
    --from "1 范围" --to "附录A" \
    --drop-range "2 规范性引用文件" "3 术语和定义"
# 法规：`第X条` / `第X章` 也认（`--from 第一章` 直接切到正文，跳过封面和修订说明）
python tools/corpus_build.py corpus/_cg_law.txt corpus/_p1.txt --from "第一章" --to "相关链接"
python tools/corpus_build.py corpus/_cg_reg.txt corpus/_p2.txt --from "第一章" --to "附件："
python tools/corpus_build.py corpus/_zb_reg.txt corpus/_p3.txt --from "第一章" --to "扫一扫"
python tools/corpus_build.py --check corpus_eval/eval_corpus.txt
```

`--to` 是**必须的**，不是可选的：法规页面末尾有一坨页脚导航（"相关链接"后面
跟着全省厅局名单，单段 1600+ 字符），不切就会撑破 R2、还会带进一堆 `|`。
三份都切完之后，按 R8 在文档之间插标题段落再合并 —— 这一步 `corpus_build.py`
不做（它一次只处理一份），用这几行：

```bash
python - <<'PY'
from pathlib import Path
titles = ['中华人民共和国政府采购法', '中华人民共和国政府采购法实施条例',
          '中华人民共和国招标投标法实施条例']
out = []
for t, i in zip(titles, (1, 2, 3)):
    out += [t, Path(f'corpus/_p{i}.txt').read_text(encoding='utf-8').strip()]
Path('corpus_eval/eval_corpus.txt').write_text('\n\n'.join(out) + '\n', encoding='utf-8')
PY
python tools/corpus_build.py --check corpus_eval/eval_corpus.txt
```

> **`corpus_eval/` 下只能有 `eval_corpus.txt` 一个 `.txt`** —— `gen_golden.py`
> 是按目录 `glob("*.txt")` 取语料的。所以中间产物一律放 `corpus/`，
> 别放 `corpus_eval/`，否则它们会被当成额外的语料文档混进语料池。

`--from` / `--to` 按段落开头定位（**不能**用 `html_to_text` 的 `--start-marker`：
那个是在空白折叠**之前**匹配的，`1 范围` 这种带空格的标题匹配不上）。
写文件后它会自动跑一遍校验，不过就退出。

#### 1.3 撰写规范（R1–R8）

`--check` 只查得到前 4 条，后面 4 条得自己守：

| # | 规则 | 为什么 |
|---|---|---|
| **R1** | 一个条款 = 一个段落，段落之间**恰好两个换行** | `PARAGRAPH_PATTERN` 只认 `\n\n`；单换行会被吞成同一段，父块边界全乱 |
| **R2** | **任何段落都不得超过 ~900 字符** | 超 1000 就会走 `splitLargeParagraph`，那条路径把 `.` 当断句符，`5.3.2` / `0.6MPa` 会被切碎 |
| **R3** | 条款别太短：**同一道 cross 题的两处证据**要隔开 ≥400 字符（法规里约等于隔 8 条，所以要跨章甚至跨文档出题） | 太近则 200 字符子块能把两处证据一起装下，cross 题失去区分度。法规单条约 50 字符，**比标准短得多**，所以法规语料不能照抄"跨相邻条款出题"的思路 |
| **R4** | 不要表格 / 竖线 / 长 ASCII 串 | `html_to_text` 把表格转成 ` \| ` 分隔行，一条长表行必然触发 R2 的坑 |
| **R5** | 删掉封面 / 目次 / 修订记录 / 页眉页脚 | 每页重复的样板会挤进 topK，是纯噪声 |
| **R6** | 条款号写在条款正文开头，不单独成段 | 条款号单独成段 = 一个 6 字符的子块，污染向量库 |
| **R7** | 数值、单位**逐字照抄**（`850±10℃`、`≤30min`） | 评估是字符包含判定，改写就永远判不中 |
| **R8** | 多份标准拼接时中间插一个标题段落 | 否则前一份的最后一条和后一份的第一条会被并成一个父块 |

#### 1.4 为什么要拼成一个文件

**一个 `--group` 对应一个 `agentKnowledgeId`，也就是一个上传的文件**
（`POST /api/agent-knowledge/create` 只收单个 `file`）。如果知识库里只有 doc1，
那 doc2 的问题全都判不中 —— recall 直接腰斩，而且看着像"检索效果差"，
其实是评估集和数据不一致。要加第二份标准就追加到同一个 `eval_corpus.txt`
（记得按 R8 插标题段），三组各传一次，所有问题才都有效。

### 2. 生成 golden set

```bash
cd eval
# 先小样：只看 pipeline 通不通、题型比例对不对
python tools/gen_golden.py --corpus-dir corpus_eval --out golden/golden_smoke.jsonl \
    --config-id 1 --fact-per-seg 1 --cross-per-seg 2 --negatives 3
# 小样没问题再出全量
python tools/gen_golden.py --corpus-dir corpus_eval --out golden/golden.jsonl \
    --config-id 1 --fact-per-seg 1 --cross-per-seg 2 --cross-segs 12 --negatives 6
```

`--config-id` 是 `model_config` 里 CHAT 那条记录的 id（当前是 1 = `deepseek-chat`），
同样是为了不让 api_key 落到 shell history 里。

一次生成三类题：`fact`（单句事实，答案一个片段）、`cross`（跨句，答案多个片段）、
`negative`（看着相关其实答不出，用来量"乱召回"）。

**`--cross-per-seg` / `--cross-segs` 别调小。** 跨句题是唯一能体现父子分块优势的
题型，样本太少那一栏每个问题就占 1/N，噪声会盖过真实差异。实测 9 条里有 3 条被
`cross_window` 判废（约 1/3 出题即废），所以**可用题的样本量约为出题量的 2/3**，
要 15 条可用就得从 9 个片段各出 3 条。`--cross-segs` 是按片段数均匀取样，
给到片段总数（本例 9）就是全覆盖。

**`--fact-per-seg` / `--cross-per-seg` 是上限不是定额。** 提示词里写的是"宁可少生成"，
但模型经常反而多给（实测 `--fact-per-seg 1` 也从 9 个片段出了 41 条）。它只会多不会少，
样本量因此偏大而不是偏小，不影响结论 —— 但别指望按这两个数反推题目总数。

生成完每条带五个自动标记，用来把人工抽查的量压到最小：

| 字段 | 含义 | 为什么要管 |
|---|---|---|
| `verbatim` | 答案是不是**原文的逐字片段** | 评估用的是字符包含判定，答案被模型改写（哪怕改个标点）就永远判不中 —— 那不是模型答错，是评估数据坏了 |
| `answer_hits` | 答案片段在原文里出现几次（多片段取**最少**） | **>1 的题不区分**：法条里"五万元以上五十万元以下罚款"出现 6 次，随便召回哪一块都能凑齐答案 |
| `answer_hits_max` | 多片段取**最多** | 跨句题只要**有一个**片段不独特，整题就能靠乱召回凑齐。跨句题要看这一栏 |
| `cross_window` | 全部答案片段能否塞进同一个 200 字符滑窗 | 能塞进 = 单层小块也装得下 = 这道 cross 题测不出 A 和 C 的差别，**是废题** |
| `answer_chars` | 最短答案片段的字符数 | 只在退化到 1 个字时才报警。**别拿长度当"答案太泛"的判据** —— SOP 里最值钱的答案恰恰是 `8h` `23.5%` `0.6MPa` 这种"参数 + 单位"，短但唯一；判区分度看 `answer_hits_max` |

**必须人工过一遍**，按这个顺序：
1. `verbatim=false` —— 必然判不中，删或改
2. `answer_hits_max>1` —— 换成更独特的片段，或直接删
3. `cross_window=true` —— cross 题废题，必删（改多半还是同一个窗口）
4. `answer_chars<2` —— 只剩一两个字，换片段
5. 剩下的逐条看问题是否胡说、答案是否贴切
6. 通过的加 `"reviewed": true` —— **只有 `reviewed=true` 的会被计入**

`reviewed_by` 是给 `reviewed=true` 标出处的：`auto-pass-1` 表示机器过的第一遍
（只按上面 5 条机械判据删题、并逐条读过题干和答案），**不等于人工签字**。
要对外报数，先自己抽样复看几条；想从头自己过，把 `reviewed` 全部改回 `false` 即可。

> 注意：从父块生成的问题，用父块检索天然友好，指标绝对值会偏高。
> **只信 A/B/C 三组的相对排序，不要拿绝对值对外宣传。**

> **换过语料就要 `rm -f out/answer_cache.jsonl`。** L2 的缓存 key 是
> `组名|k|golden的id`，而 golden 的 id 按段序号生成（`fact-01-1`），换语料后
> id 会重复，缓存会静默返回**旧语料的答案** —— 指标看着正常，其实全是错的。

### 3. 建三个知识库并入库

三组要三个独立知识库，**同一个文件** `corpus_eval/eval_corpus.txt` 上传三次。
（每个知识库只能收一个文件 —— 所以语料必须是拼好的那一份，见第 1 步。）

`text-splitter.chunk-size` 是**全局**配置，`sentence` 和 `paragraph` 两个切割器
共用它（`DataAgentConfiguration` 里两个 Bean 都读同一个值）。而且 `application.yml`
里**没有**这一项，用的是 `DataAgentProperties.TextSplitter` 的默认值 1000。所以要
在启动时覆盖，A 和 B 需要两次不同的启动；C 不受它影响（`parent-child.*` 有自己的
`parent-chunk-size=1000` / `child-chunk-size=200`，这正是当初不能复用工厂 Bean 的原因）。

```
启动 1（A 组）: ./mvnw spring-boot:run \
      -Dspring-boot.run.arguments=--spring.ai.alibaba.data-agent.text-splitter.chunk-size=200
        建知识库 → splitter_type=sentence       → 触发向量化 → Ctrl+C 优雅停止

启动 2（B 组）: ./mvnw spring-boot:run
        （默认就是 1000，不用改）
        建知识库 → splitter_type=paragraph      → 触发向量化 → Ctrl+C 优雅停止

启动 3（C 组）: ./mvnw spring-boot:run
        建知识库 → splitter_type=parent_child   → 触发向量化 → Ctrl+C 优雅停止
```

三组的差别只有 `title` 和 `splitterType`（A=`sentence` / B=`paragraph` /
C=`parent_child`）。接口没有鉴权，直接 curl：

```bash
# 1) 建知识库并上传语料。有 file 时 create 本身就会触发后台向量化
curl -X POST http://localhost:8065/api/agent-knowledge/create \
  -F agentId=5 -F title=eval_A_200 -F type=DOCUMENT \
  -F splitterType=sentence \
  -F file=@corpus_eval/eval_corpus.txt

# 2) 轮询到 COMPLETED（PENDING -> PROCESSING -> COMPLETED，37k 字符要等一两分钟）
curl -s http://localhost:8065/api/agent-knowledge/<新id> \
  | python -c "import sys,json;print(json.load(sys.stdin)['data']['embeddingStatus'])"

# 3) FAILED 就重试
curl -X POST http://localhost:8065/api/agent-knowledge/retry-embedding/<新id>
```

前端下拉框还没做，所以必须走 API（或直接改库）。`type` 只能是
`DOCUMENT` / `QA` / `FAQ`，这里一律用 `DOCUMENT`。

C 组还要顺手确认父块真的落库了（见下面的 SQL）。

**必须优雅停止。** `SimpleVectorStore` 只在启动时 `load()`、关闭时 `save()`，没有
周期性落盘 —— 强杀进程会让 `vectorstore/vectorstore.json` 丢掉这一轮写入的向量。
文件不存在时评估脚本会直接报这个原因。

三次共用同一个 `vectorstore.json`（启动时读回来再追加），这没问题：评估脚本按
`agentKnowledgeId` 分组，互不干扰。

查三个知识库的 id：

```sql
SELECT id, title, splitter_type, embedding_status FROM agent_knowledge;
```

顺手验证 C 组真的落库了：

```sql
SELECT COUNT(*), AVG(char_count) FROM agent_knowledge_chunk WHERE agent_knowledge_id = <C的id>;
```

数量应该 > 0，平均字符数接近 1000（明显偏离说明父块切割没生效）。

### 4. 跑评估

```bash
cd eval
python tools/eval_metrics.py \
    --vecstore ../data-agent-management/vectorstore/vectorstore.json \
    --golden golden/golden.jsonl --out out/ \
    --group A:<id_A>:raw --group B:<id_B>:raw --group C:<id_C>:parent \
    --embed-config-id 3
```

`--group NAME:KNOWLEDGE_ID:MODE`，`MODE` 是 `raw`（命中块直接当生成单元）或
`parent`（命中子块换回父块）。可以重复传。`--ks` 默认 `1 2 4 8 16`。

只有 query 需要调 embedding API（向量已经在文件里了），而且带缓存，正负样本各
只调一次。

### 5. 跑生成层评估（答案正确率，可选）

L1 只回答"证据有没有被召回"，回答不了"LLM 拿到证据后答对没有"。要后者就换这个脚本 ——
它把 L1 的 recall 一起算出来（上下文就在手上，判定是同一个 `covered()`，不额外花钱），
所以**一张表就能给出两个指标**：

```bash
cd eval
python tools/eval_answer.py \
    --vecstore ../data-agent-management/vectorstore/vectorstore.json \
    --golden golden/golden.jsonl --out out/ \
    --group A:<id_A>:raw --group B:<id_B>:raw --group C:<id_C>:parent \
    --embed-config-id 3 --chat-config-id 1 --ks 5
```

`--ks` 默认只跑 `5`（生产 topK）。多个 k 会让**生成调用成倍增加**。

「答案正确率」一次生成、三种判法：

| 列 | 怎么判 | 特点 | 本次语料下能不能用 |
|---|---|---|---|
| `acc_strict` | 参考答案的字符片段是否出现在**生成答案**里 | 确定、免费、偏严 —— LLM 把「1349084亿元」说成「约134.9万亿元」就判错 | **能**，唯一可对外的正答率 |
| `acc_judge` | 把生成答案和参考答案给 CHAT 模型，判「意思对不对」 | 宽容；**看不到检索原文**，只测得出"模型知不知道" | 不能，见下 |
| `acc_grounded` | 把检索**原文**一起给裁判，要求逐条找出逐字出处 | 设计意图是抓"凭模型自身知识答对" | 不能，见下 |

> **实测结论（2026-10-08，采购比价语料）：`acc_judge` 和 `acc_grounded` 这两栏
> 在 A/B/C 之间的差异都只有 2.4 个百分点 —— 42 题里错 1 题就是 2.4，所以那是
> 单题抖动，不是信号（`acc_grounded` 里 B 甚至低于 A，而 B 的召回比 A 好）。**
>
> 根因是**语料性质**：三份文件都是公开法规，CHAT 模型（deepseek-chat）早已背下，
> 于是"答案正确"和"检索到没到"**天然解耦**；LLM 裁判又对这种同质法律文本偏宽，
> 抓不住无据作答。改提示词解决不了 —— 试过两版，软口径三组全饱和到 1.0，硬口径
> （要求逐字出处）仍在噪声内。
>
> 所以**对外只用确定性信号**：`eval_metrics.py` 的 Recall@k + 同字符预算曲线，
> 加上本脚本的 `acc_strict`。`judge` / `grounded` 留在 CSV 里当宽松上界备查，
> **不要单独引用**。要这两栏真正有区分度，得换一份模型没背过的语料
> （企业内部作业 SOP、非公开标准）。

不想花裁判的钱就加 `--no-judge`（连 `grounded` 一起跳过，只剩 `strict`）。

生成的答案是唯一花大钱又有随机性的一步，缓存在 `out/answer_cache.jsonl`，重跑直接复用
（改裁判 prompt 不用重新生成）；裁判每次重跑，因为它便宜。

成本参考：60 多题 × 3 组 × k=5 ≈ 190 次生成 + 190 次裁判，deepseek-chat 跑下来几分钱。

### 6. 看结果

- `out/metrics.csv` — 每组每 k 一行：`recall`、`mean_injected_chars`、
  `mean_injected_units`、`mrr`、`neg_top1_mean`，外加 `recall_fact` / `recall_cross`
  的按题型拆分
- `out/token_recall.png` — 两张图：左"全部问题"，右"仅跨句问题"（跨句题存在时才画）
- 终端还会打印**同字符预算下的 recall 插值表**（500/1000/2000/4000/8000/16000 字符）

**判定标准**：同一注入字符数下 C 的 recall 高于 A 和 B；跨句题那一栏的差距应该
明显大于全部问题那一栏。如果两张图几乎重合，说明 golden set 里跨句题太少。

`neg_top1_mean` 是负样本对全库块的最大余弦均值，用来判断阈值该定在哪 —— 它和
recall 无关，是独立的一栏。

- `out/answer_accuracy.csv` — 第 5 步的产物。每组每 k 一行：`recall`（和
  `metrics.csv` 同一个口径）、`acc_strict`、`acc_judge`、`acc_grounded`、
  `mean_injected_chars`，外加按题型拆分的 `recall_{t}` / `acc_strict_{t}` /
  `acc_judge_{t}` / `acc_grounded_{t}`
- 终端会打印**固定 topK 下的指标并排表**。表里能对外的只有 `Recall@k` 和 `strict`
  两栏，`judge` / `grounded` 见上面第 5 步的实测结论

> 固定 topK 比指标时要注意：同 topK 下父块注入的字符数是子块的好几倍
> （8×1000 vs 8×200）。单看这张表，小块方案是吃亏的 —— 必须配同字符预算曲线一起看。
> 本次实测也印证了：A 组 k=5 只注入 897 字符，B 组注入 4646 字符，差 5 倍。

---

## 本次实测结果（2026-10-08，采购比价语料）

**配置**：A = `sentence` / chunk-size 200；B = `paragraph` / 默认 1000；C = `parent_child`。
语料三份法规 31 483 字符 → A 236 块 / B 41 块 / C 34 父块 + 242 子块。
golden 48 条（fact 27 / cross 15 / negative 6），全部 `reviewed=true`。

### L1 检索层（确定性，主指标）

固定 topK：

| 组 | 检索单元 | recall@1 | recall@5 | 注入字符@5 |
|---|---|---|---|---|
| A sentence/200 | 236 | 0.619 | 0.857 | 897 |
| B paragraph/1000 | 41 | 0.452 | 0.905 | 4646 |
| C parent_child | 242 | **0.857** | **0.952** | 2969 |

同字符预算曲线（`out/token_recall.png` 的插值数值）：

| 预算(字符) | A | B | C |
|---|---|---|---|
| 500 | 0.729 | 0.452 | **0.857** |
| 1000 | 0.824 | 0.478 | **0.860** |
| 2000 | 0.900 | 0.725 | **0.917** |
| 4000 | 0.929 | 0.841 | **0.946** |
| 8000 | 0.929 | 0.933 | **0.976** |
| 16000 | 0.929 | **1.000** | 0.976 |

三点要点：

- **cross 题是胜负手。** k=1 时 A 的 cross recall 是 **0.00** —— 200 字符的块物理上
  装不下相隔 400+ 字符的两处证据；同一栏 C 是 **0.67**。这是父子分块存在的理由。
- **C 的 MRR 最稳**：k=16 时 C 0.917 / A 0.760 / B 0.639，正确父块始终排在前面。
- **如实披露**：预算拉到 16 000 字符时 B 反超到 1.000。但那等于注入半篇语料、没有
  实用价值；C 用 8 000 字符就到 0.976。这一栏不藏。

### L2 生成层（只有 strict 可对外）

| 组 | Recall@5 | acc_strict | 注入字符 |
|---|---|---|---|
| A | 0.857 | 0.048 | 897 |
| B | 0.905 | 0.167 | 4646 |
| C | **0.952** | **0.190** | 2969 |

`acc_judge` / `acc_grounded` 三组都落在单题抖动范围内（±2.4 个百分点 = 42 题里
错 1 题），**不要引用**，原因见第 5 步的实测结论。

### 一句话结论

在**同等检索字符预算**下，父子分块（C）的 Recall 从 500 到 8000 字符全区间高于两个
单层基线；而在固定 topK=5 时，C 用 2 969 字符拿到 0.952，A 用 897 字符只有 0.857，
B 用了 4 646 字符反而更低（0.905）。差距几乎全部来自需要跨条款/跨文件拼证据的题 ——
正是父子分块的设计目标。

---

## 已知局限

- **规模还是小样（三份法规 31k 字符 → 34 个父块 → 约 157 个子块）。** 目标是
  "先小规模跑通"。出题 24 条 cross、删 9 条 → 剩 15 条，单题占 6.7%，**趋势可信、
  绝对值别当真**。要收紧就把 `--cross-per-seg` 从 2 调到 3（出题量翻半），
  或者再追加一份法规/标准进 `eval_corpus.txt`（按 R8 插标题段）；
  **不要**靠调大 `--fact-per-seg` 来凑数，那只会灌进一堆宽泛问题。
- **这一版测不到表格切分。** 三份法规没有表格。要测"表格切分"得换带表的标准
  （GB 30871 那版有），而且 `html_to_text` 目前把表格抽成"一行一个单元格"、
  表头对应关系已经丢了，`corpus_build.py` 会把纯数字残留剔掉 —— 想真测表格
  得先改抽取，这是另一个议题。
- **法规用语高度重复，答案必须是整句。** `5个工作日` `10%` `三十日` 在法规里
  出现 6~13 次，任何"裸数值"型答案都不区分（`answer_hits_max>1`）。提示词里
  已经明令禁止裸数值、要求抄整句（`fact` 的答案中位数 53 字符），但**换语料后
  第一件事还是看有没有 `answer_hits_max>1` 的告警**。
- **文档交界处会被 `cross_window` 判废，这是对的。** 政府采购法的末条
  `第八十七条` 和《实施条例》的首条 `第一条` 在文本里只隔 78 字符 —— 一个
  200 字符子块能同时装下这两处"证据"，所以跨文档不等于跨窗口。R8 插标题段只
  能防父块被并成一块，**防不了子块跨过交界**；这类题删掉即可。
- **模型会针对语料里没有的法规出题。** 实施条例第七条写着"适用《中华人民共和国
  招标投标法》"，模型就照着去问招标投标法的中标通知书时限 —— 那部法不在语料里，
  必然判不中（`verbatim=false`）。提示词加了禁令，但这类题还是漏了 1 条，
  所以每次生成都要先看 `verbatim=false`。
- **生成层在本语料上拉不开差距（实测，2026-10-08）。** `eval_answer.py` 现在有三个
  口径，但 `acc_judge` 与 `acc_grounded` 在 A/B/C 之间只差 2.4 个百分点（= 42 题里
  错 1 题），落在单题抖动范围内，**没有区分度**。根因是语料性质：三份公开法规
  CHAT 模型早已背下，"答对"和"检索到没到"天然解耦，而 LLM 裁判对同质法律文本
  偏宽，抓不住无据作答。**换一份模型没背过的语料（企业内部 SOP、非公开标准）这两
  栏才会有效。** 对外只用确定性信号：L1 的 `Recall@k` 加 `acc_strict`。
- **没测"注入父块会不会淹没 LLM"（长上下文位置偏差），也没有 RAGAS 那套
  faithfulness / context_precision。** 那是完整的 L3，成本高一个量级，且和上一条
  一样受"语料已被模型背过"的限制。
- **没有超量召回。** 生产里 `defaultTopkLimit=8`，8 个子块去重后可能只剩 2~3 个
  父块，召回率会被压低。合理做法是"多取子块再多对父块收敛"（如取 24 个子块），
  本次没做，是第一个该调的参数。
- **跳过空行分段。** 中文文档段落靠缩进和换行，`html_to_text` 的 `clean()` 只折叠
  连续空行，没有做段落重建。
