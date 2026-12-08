# Glean（夕拾）

> **本地优先的轻量级 Hybrid GraphRAG + LangGraph 增量个人知识库与智能问答 Agent**（中文原名：朝花夕拾）

无需部署 Milvus、Neo4j 或 Docker，基于 **FastAPI + LangGraph + SQLite (WAL) + NumPy + NetworkX** 构建单机零运维架构，结合 `BAAI/bge-m3` 向量检索、`BAAI/bge-reranker-v2-m3` 重排精排与任意 OpenAI 兼容大模型（已完整实测 **DeepSeek-Chat** 与智谱 **GLM-5.3-Flash**），让零散笔记持续演化为可多跳推理的知识图谱。

---

## 核心亮点

- **单篇增量建图与实体对齐（较全量重建省 95%+ Token）**
  - 随手记录入 0 Token 落盘；点击「整理」仅处理 `pending` / `dirty` 笔记，通过 6 节点有环 `StateGraph` 实现切块向量化 → 切片均值向量召回旧词典 → 实体/三元组/客观命题式标题/标签抽取 → Pydantic v2 校验自动重试（≤2 次）→ 跨笔记实体对齐并图。
  - 修改或删除旧笔记时，通过 `kg_node_sources` 多对多溯源表精准回滚该篇贡献的边与孤儿节点，绝不误伤跨笔记共享枢纽节点。
- **多标签 + 2-Hop 图谱 + 两阶段 RAG 三路混合检索**
  - 并行执行问题向量化与 LLM 多标签/意图分析，融合连续 `float32` 矩阵粗排（**5 万切片 P50 仅 `3.38 ms`**）、2-Hop NetworkX 图谱扩展与标签联动加权，经 `bge-reranker-v2-m3` 精排后生成带可点击 `[1][2]` 行内溯源引用的回答。
- **三明治 Prompt 前缀缓存保活（6 轮多轮对话省 41.9% 输入费）**
  - 本地 0 Token 运行确定性 `Louvain (seed=42)` 社区发现生成静态全局知识地图，锁死在 `messages[0]` 逐字节不变；动态检索内容挂在尾部消息，配合 LangGraph `SqliteSaver` 干净历史窗口与超长滚动摘要，最大化复用云端 Prefix Caching。
- **离线全栈体验与原生桌面端**
  - 前端内嵌 762 KB 离线资源，零外链支持 Markdown、代码高亮、KaTeX 数学公式渲染、行内引用溯源抽屉、浮动历史大纲与原生 Canvas 力导向知识图谱；支持打包为无黑框 Windows 独立桌面 `.exe`。

---

## 系统全链路

```mermaid
flowchart TD
    A["1. 随手记录入（0 Token）<br/>Markdown 原文写入 SQLite notes，标记 pending"]
    B["2. LangGraph 6 节点增量整理<br/>脏回滚 → 切块向量化 → 均值向量查旧词典 → LLM 抽实体/三元组/标签 → Pydantic 自纠并图"]
    C["3. 本地 0 Token Louvain (seed=42)<br/>重算社区与静态全局地图，锁死在 messages[0]"]
    D["4. 提问预处理<br/>首轮并行向量化+选标签/判意图；多轮合批指代改写"]
    E["5. 三路混合召回 + Rerank 精排<br/>NumPy 连续矩阵粗排 + NetworkX 2-Hop 子图 + 多标签加权 → bge-reranker"]
    F["6. 三明治 Prompt 流式回答<br/>带 [1][2] 可点击引用溯源 + SqliteSaver 干净记忆持久化"]

    A --> B --> C -. "用户提问" .-> D --> E --> F
```

---

## 权威评测与对比数据

完整可复现评测代码与原始 JSON 结果见 [`benchmarks/BENCHMARK_REPORT.md`](./benchmarks/BENCHMARK_REPORT.md)。

### 1. 公开学术多跳基准：HotpotQA（100 道 Hard 多跳题 / 991 篇池化维基段落）

严格按 **HippoRAG 2 (ICML 2025)** 池化语料协议，以纯 **GLM-5.3-Flash** + `bge-m3` (0.56B) 实测：

| 系统 / 模式 | 底座配置 | Recall@2 | **Recall@5** | **全证据@5** | **全证据@8** | MRR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **RAG-Only（本库基线）** | `bge-m3` (0.56B) + `bge-reranker` | 86.0% | 93.0% | 87.0% | 87.0% | 98.5% |
| **朝花夕拾 `KG + RAG`** | `bge-m3` + 2-Hop 图谱 | **87.5%** | **95.0%** | **90.0%** | **91.0%** | 99.0% |
| **朝花夕拾 `Full`** | `bge-m3` + 2-Hop 图谱 + 多标签 | 86.0% | 94.5% | 89.0% | **91.0%** | **99.5%** |
| *HippoRAG 2 (ICML 2025 论文参考)* | *`NV-Embed-v2` (7B) + PPR* | *—* | *96.3%* | *—* | *—* | *—* |

![HotpotQA 公开基准实测](./benchmarks/charts/06_hotpotqa_public_benchmark.png)

### 2. DeepSeek-Chat vs 智谱 GLM-5.3-Flash 横向对比（全链路消融 + 缓存）

![DeepSeek vs GLM 横向对比](./benchmarks/charts/05_deepseek_vs_glm.png)

### 3. 单机离线扩展性压测（0 Token）

| 向量切片规模（1024 维 `float32`） | 内存占用 | 粗排 P50 延迟 | 粗排 P95 延迟 | 图谱规模（点 / 边） | 2-Hop BFS P50 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **10,000 条** | 39.1 MB | **0.77 ms** | 1.18 ms | 3,000 / 10,000 | 1.88 ms |
| **50,000 条** | 195.3 MB | **3.38 ms** | 3.92 ms | 5,000 / 16,000 | **2.81 ms** |

---

## 快速开始

### 方式一：直接下载桌面端（Windows）
前往本仓库 **Releases** 页面下载 `Glean-v1.0.0-win64.zip`，解压后双击 `Glean.exe` 即可启动，在左下角「设置」中填入大模型 API Key（DeepSeek 或智谱 GLM）与硅基流动 API Key（用于向量与重排）即可使用。

### 方式二：源码运行（Python 3.11+，推荐 3.13）
```bash
git clone https://github.com/INGLSH/Glean.git
cd Glean
pip install -r requirements.txt

# 桌面窗口模式启动（pywebview 原生窗口）
python app.py --desktop

# 或纯 Web 服务模式启动（浏览器访问 http://127.0.0.1:8765）
python app.py
```

### 运行 0-Token 自动化测试
```bash
pytest tests/ -v
```

---

## 目录结构

```text
zhaohua_xishi/
├── app.py                     # 桌面端（pywebview）与 Web 统一入口
├── backend/
│   ├── db.py                  # SQLite WAL 10 张核心表与 content_hash 状态机
│   ├── vector_store.py        # 懒失效连续 float32 矩阵本地向量引擎
│   ├── graph_store.py         # NetworkX 实体对齐、孤儿回滚与 Louvain 社区地图
│   ├── organize_agent.py      # LangGraph 6 节点增量整理有环 StateGraph
│   ├── chat_agent.py          # 三路混合检索、三明治前缀缓存与 SqliteSaver 记忆
│   ├── clients.py             # DeepSeek / GLM / 硅基流动异步客户端（含 429 重试）
│   └── server.py              # FastAPI REST + 双 SSE 流式接口
├── static/                    # 全离线前端（Markdown / KaTeX / Canvas 图谱）
├── docs/prompts/              # 项目全部 5 份核心提示词详解文档（按 01-05 顺序）
├── benchmarks/                # 自建消融 + 跨模型对比 + HotpotQA 公开集评测套件
└── tests/                     # 0-Token 确定性自动化测试套件
```

---

## 开源路线图（欢迎 PR）

- [x] Markdown 笔记增量切块、实体对齐与 2-Hop Hybrid GraphRAG
- [x] DeepSeek / 智谱 GLM-5.3-Flash 兼容与 429 自动退避重试
- [x] 离线 Markdown / KaTeX 公式渲染与行内 `[1]` 来源溯源
- [ ] 多格式文档解析器（PDF / DOCX / OCR，欢迎社区贡献插件）
- [ ] macOS / Linux 桌面打包脚本

## License

[MIT](./LICENSE)
