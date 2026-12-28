# DataAgent 二次开发版

基于 [Spring AI Alibaba DataAgent](https://github.com/alibaba/spring-ai-alibaba) 的个人二次开发版本（Apache 2.0）。

原项目是一套基于 **Spring AI Alibaba Graph** 的企业级智能数据分析 Agent（Text-to-SQL + Python 深度分析 + 报告生成 + MCP）。本仓库在其工作流之上，重点补齐了检索质量、长期记忆、评测闭环和更轻量的 ReAct 推理链路。

## 架构图

![DataAgent 架构图](docs/DateAgent架构图自绘.png)

> 可编辑源文件：[`docs/DateAgent架构图自绘.drawio`](docs/DateAgent架构图自绘.drawio)

## 二次开发内容

### 1. ES 混合检索（BM25 + 向量 + RRF + Rerank）

- 在向量召回之外接入 Elasticsearch BM25 关键词召回，支持 **RRF（Reciprocal Rank Fusion）** 和加权平均两种融合策略，融合策略通过工厂可切换。
- 融合结果可再经过 LLM listwise 重排（`max-candidates` 控制候选数），重排调用失败自动降级为原序，不阻塞主流程。
- 关键代码：
  - `service/hybrid/retrieval/`：`DefaultHybridRetrievalStrategy`、`ElasticsearchHybridRetrievalStrategy`
  - `service/hybrid/fusion/`：`RrfFusionStrategy`、`WeightedAverageStrategy`
  - `service/rerank/`：`LlmRerankService`
- 相关配置（`application.yml`）：`spring.ai.alibaba.data-agent.vector-store.enable-hybrid-search`、`elasticsearch-min-score`、`rerank.enabled`。

### 2. 跨会话长期记忆（仿 Mem0）

- 痛点：原项目多轮上下文只存在单会话内存中，换会话即忘。
- 新增 MySQL 表 `agent_memory`（见 `sql/schema.sql`），记录抽取出的事实/偏好/结论及重要度，向量库用于语义检索。
- 流水线：**抽取重点 → 相似度去重 → MySQL + 向量库双写 → 按当前 query 检索并注入 prompt**。
- 关键代码：`service/memory/MemoryServiceImpl`、`workflow/node/MemoryWriteNode`；检索与注入在 `service/graph/GraphServiceImpl`，抽取失败只打日志、不阻塞主流程。

### 3. 父子分块与量化评测

- 新增 `parent_child` 分块策略：子块（sentence @200）负责精准召回，命中后返回父块（paragraph @1000）作为上下文，兼顾召回精度与证据完整性。
- 关键代码：`service/knowledge/ParentChildChunkingService`，配置项 `spring.ai.alibaba.data-agent.parent-child.*`。
- `eval/` 目录提供完整评测脚本：语料构建、golden 集生成、确定性检索指标（Recall@k / MRR，不依赖 LLM 裁判）与答案级指标（`eval_answer.py`），并包含小块直用 / 大块直用 / 父子分块三组对照实验。
- 评测方法、指标口径与结论见 [`eval/README.md`](eval/README.md)。

### 4. 自建 ReAct 循环图

- 基于 StateGraph 独立搭建 `reactLoopGraph`，按 **Think → Act → Observe** 多轮循环（最大 5 轮）执行，支持三种动作：
  - `SQL_QUERY`：复用原项目数据库访问能力执行查询
  - `RAG_SEARCH`：复用 Agent 向量库做业务术语检索
  - `FINAL_ANSWER`：输出最终答案并结束循环
- 通过 SSE 接口 `GET /api/stream/react?agentId=&query=&threadId=` 流式返回节点输出、错误与完成事件。
- 关键代码：
  - `workflow/node/ReactThinkNode`、`ReactActNode`、`ReactObserveNode`
  - `workflow/dispatcher/ReactThinkNodeDispatcher`、`ReactObserveDispatcher`
  - `service/graph/ReactLoopServiceImpl`、`controller/ReactLoopController`
  - Prompt：`src/main/resources/prompts/react-think.txt`、`react-observe.txt`

## 快速开始

### 环境要求

- Java 17+、Maven
- Node.js 18+
- MySQL 8（业务库 `saa_data_agent`）
- Elasticsearch（默认 `http://localhost:9200`，向量库与 BM25 检索共用）

### 启动步骤

```bash
# 1. 初始化数据库（schema.sql 含 agent_memory 表）
mysql -u root -p < data-agent-management/src/main/resources/sql/schema.sql

# 2. 配置数据库连接（默认 root / 空密码，可用环境变量覆盖）
export DATA_AGENT_DATASOURCE_URL="jdbc:mysql://127.0.0.1:3306/saa_data_agent?useUnicode=true&characterEncoding=utf-8&serverTimezone=Asia/Shanghai&allowMultiQueries=true&allowPublicKeyRetrieval=true&useSSL=false"
export DATA_AGENT_DATASOURCE_USERNAME=root
export DATA_AGENT_DATASOURCE_PASSWORD=your_password
export ELASTICSEARCH_URIS=http://localhost:9200

# 3. 启动后端（端口 8065）
cd data-agent-management && ./mvnw spring-boot:run

# 4. 启动前端（端口 3000）
cd data-agent-frontend && npm install && npm run dev
```

启动后在前端页面配置对话模型与 Embedding 模型（兼容 OpenAI 接口规范）。

## 主要目录

```
data-agent-management/          后端（Spring Boot，端口 8065）
  src/main/java/.../workflow/   主工作流 + ReAct 循环图的节点与分发器
  src/main/java/.../service/    混合检索、记忆、重排、图谱编排等服务
  src/main/resources/sql/       schema.sql / data.sql（含 agent_memory 表）
data-agent-frontend/            前端（Vue 3 + Vite，端口 3000）
eval/                           父子分块评测：语料、golden 集、指标脚本与结果
docs/                           原项目文档
```

## 致谢与许可

- 原项目：[Spring AI Alibaba DataAgent](https://github.com/alibaba/spring-ai-alibaba)，Apache License 2.0。
- 本仓库遵循同一许可证，保留原始版权声明；二次开发部分同样以 Apache 2.0 发布。
