"""
朝花夕拾 · 开源标准评测数据集（参考 LightRAG / HippoRAG 2 / GraphRAG-Bench / RAGAS 设计）
包含：
  - 24 篇跨 4 大领域的真实风格个人笔记（含跨领域桥接关系、中英文别名与近义干扰项）
  - 2 篇用于增量追加/修订回滚成本测量的增量测试笔记
  - 24 道覆盖 5 类复杂场景的黄金标注评测题（单跳、跨文档多跳、跨词面多标签语义联想、全局跨主题归纳、抗幻觉拒答与多轮指代追问）
  - 6 轮连续对话脚本（用于实测 DeepSeek Prompt Caching 前缀缓存真实命中率曲线）
"""

from __future__ import annotations

from typing import Any

# ---------------- 24 篇高关联评测语料 ----------------
BENCHMARK_NOTES: list[dict[str, Any]] = [
    # === 领域 1：AI Agent 与 LLM 工程（7 篇） ===
    {
        "key": "N01",
        "notebook": "AI 工程笔记",
        "title": "把动态检索置入尾部 user 消息才能保住前缀缓存",
        "tags": ["缓存优化", "Prompt工程", "LLM架构"],
        "content": (
            "DeepSeek 等大模型推理引擎提供自动 Prefix Caching（前缀缓存 / KV Cache 复用）："
            "只要连续多轮请求的 messages 前缀逐字节完全一致，命中缓存的输入 Token 计费可降至常规价的 1 折，同时大幅降低首字延迟（TTFT）。\n\n"
            "传统 RAG 常见反模式是把每轮动态查出来的知识库片段拼在 system prompt 顶部，导致每轮 messages[0] 都在变，前缀缓存命中率直接归零。"
            "正确做法是采用「三明治 Prompt 结构」：将固定角色规则与静态全局图谱地图锁死在 messages[0]，中间放干净的多轮对话历史（不混入历史检索原文），"
            "仅把本轮动态召回的局部子图和原文片段塞进最后一条 user 消息尾部。"
        ),
    },
    {
        "key": "N02",
        "notebook": "AI 工程笔记",
        "title": "为什么 LangGraph 同步 SqliteSaver 不能直接在异步路由中 ainvoke？",
        "tags": ["LangGraph", "上下文记忆", "异步工程"],
        "content": (
            "使用 LangGraph 编排多轮问答 Agent 时，langgraph-checkpoint-sqlite 提供的 SqliteSaver 是纯同步检查点器。"
            "如果在 FastAPI async 路由里直接对绑定了 SqliteSaver 的编译图执行 ainvoke()，会触发不支持异步调用的异常或阻塞事件循环。\n\n"
            "工程上的解法是将问答流程拆分为两张轻量 StateGraph：前端检索与 Prompt 组装图（_prepare_graph）完全无 checkpointer，安心跑异步 ainvoke()；"
            "待流式回复结束后，在独立的同步加锁图（_commit_graph）中用 threading.RLock + invoke() 将干净多轮历史与滚动摘要持久化到 langgraph_memory.db。"
            "此外，必须在 prepare_turn 完成后再向业务表 chat_messages 写入本轮消息，否则首轮补载历史会导致 Turn 1 重复追加。"
        ),
    },
    {
        "key": "N03",
        "notebook": "AI 工程笔记",
        "title": "两阶段 RAG 中 bge-m3 粗排与 Rerank 精排如何分工？",
        "tags": ["RAG", "向量检索", "精排优化"],
        "content": (
            "单靠双塔 Embedding 模型（如硅基流动托管的 BAAI/bge-m3）做余弦相似度召回，速度极快但细粒度语义交互不足，容易把表面词相似但答非所问的切片排到前面。\n\n"
            "采用「两阶段检索」效果显著提升：第一阶段用 bge-m3 召回 Top-20 候选片段，并融合作图谱扩展词与多标签命中切片扩充候选池；"
            "第二阶段交由交叉编码器 BAAI/bge-reranker-v2-m3 对（问题, 片段）联合打分精排，配合相关性阈值（默认 0.22）过滤噪声，仅保留 Top-5 高相关原文喂给大模型。"
            "若云端 Rerank 接口波动超时，系统自动降级回余弦分数并附加标签加成，保证问答不中断。"
        ),
    },
    {
        "key": "N04",
        "notebook": "AI 工程笔记",
        "title": "用旧实体词典约束抽取才能避免增量知识图谱产生孤岛",
        "tags": ["知识图谱", "实体对齐", "增量更新"],
        "content": (
            "个人笔记是持续追加的，若每次整理新笔记都让 LLM 闭眼抽取实体，同一概念今天抽成「StateGraph」、明天抽成「LangGraph 状态图」，"
            "很快就会在图谱中形成互不连通的孤岛节点。\n\n"
            "核心解法是「先查词典、再做抽取」：利用新笔记所有切片的均值向量（无需额外调用 Embedding API），在内存实体向量索引与别名倒排表中检索最相近的已有实体组成【已有实体词典】，"
            "要求 LLM 在抽取 JSON 中显式填写 matched_existing_id 复用旧节点 ID。这样新笔记的关系边就能直接挂接到历史枢纽节点上，形成不断生长的跨笔记知识网络。"
        ),
    },
    {
        "key": "N05",
        "notebook": "AI 工程笔记",
        "title": "边置信度分级与行内引用是抑制 GraphRAG 幻觉的双重保险",
        "tags": ["知识图谱", "防幻觉", "可追溯引用"],
        "content": (
            "知识图谱抽取难免包含隐含推理，若把所有关系边一视同仁喂给回答模型，大模型极易把推测说成铁证。\n\n"
            "因此在抽取阶段强制要求每条边标注三档置信度：EXTRACTED（原文明确陈述）、INFERRED（基于语义合理推断）、AMBIGUOUS（猜测待验证）。"
            "在 BFS 子图检索中优先排序高置信度边，并在 system 提示词中约束模型对 INFERRED/AMBIGUOUS 边保持审慎措辞；"
            "同时将检索出的原文片段与图谱出处统一编号为 [1]、[2] 喂入上下文，引导模型句末输出行内编号，前端渲染为可点击预览原笔记的来源胶囊，让每句结论都可溯源核验。"
        ),
    },
    {
        "key": "N06",
        "notebook": "AI 工程笔记",
        "title": "Pydantic 强校验加 LangGraph 条件边重试保障结构化抽取稳定性",
        "tags": ["LangGraph", "结构化输出", "容错设计"],
        "content": (
            "即使开启 JSON Mode，大模型偶尔仍会输出带 <think> 思考标签、Markdown 代码围栏或缺失必填字段的半残 JSON。\n\n"
            "为此在整理 Agent 中设计了三层防护：第一层用 parse_json_object 自动剥离 <think> 块、围栏并截取最外层花括号；"
            "第二层用 Pydantic v2 模型 NoteExtractionResult 做字段类型与结构强校验；"
            "第三层利用 LangGraph 条件边，将具体的校验报错信息拼接回 prompt 触发最多 2 次自动自纠重试。若仍失败，则记录警告并降级保留已入库的 RAG 向量切片，确保绝不丢失用户原文。"
        ),
    },
    {
        "key": "N07",
        "notebook": "AI 工程笔记",
        "title": "MCP 协议与 Agent Skill 在能力扩展上的职责边界",
        "tags": ["MCP", "Agent架构", "工具生态"],
        "content": (
            "构建现代 AI Agent 时，常容易混淆 MCP（Model Context Protocol）与 Skill（技能指令包）的定位。"
            "MCP 是标准化的工具与数据源接入协议，相当于给 Agent 装上统一的 USB-C 接口，负责暴露可执行的外部工具（如查数据库、调浏览器、读文档）；"
            "而 Skill 则是面向特定工作流的方法论与操作手册，指导 Agent 在什么时机、按什么规范组合调用这些工具。两者互补而非替代。"
        ),
    },
    # === 领域 2：存储、数据库与性能工程（6 篇，含 1 篇近义干扰文档 N12） ===
    {
        "key": "N08",
        "notebook": "系统与性能",
        "title": "SQLite WAL 模式与显式开启外键是单机并发知识库的底线配置",
        "tags": ["SQLite", "并发控制", "存储架构"],
        "content": (
            "在本地 FastAPI 服务中使用 SQLite 很容易踩两个隐蔽大坑：第一，SQLite 默认 journal_mode 是 DELETE，一旦整理线程写入长事务，前端同时读取对话就会抛出 database is locked；"
            "开启 PRAGMA journal_mode = WAL（写前日志）后，读操作与写操作可以无阻塞并发执行。\n\n"
            "第二，SQLite 默认竟然关闭外键约束！必须每次建连时显式执行 PRAGMA foreign_keys = ON，并配合 kb_chunks、kg_node_sources、kg_edges 上的 ON DELETE CASCADE，"
            "这样删除单篇笔记时才能自动级联清理关联切片与溯源记录，再配合 threading.RLock 与 check_same_thread=False 保障多线程安全。"
        ),
    },
    {
        "key": "N09",
        "notebook": "系统与性能",
        "title": "万级切片下内存 NumPy 点积配合 argpartition 比外部向量库更快更轻",
        "tags": ["向量检索", "性能优化", "存储架构"],
        "content": (
            "个人知识库的切片规模通常在数百到数万条之间。算一笔内存账：10,000 条 1024 维 float32 单位向量仅占用约 40 MB 内存（50,000 条约 200 MB）。"
            "若在入库前先对每条向量做 L2 归一化，在线计算余弦相似度就等价于一次纯 BLAS 矩阵乘法 mat @ query_vec。\n\n"
            "取 Top-K 时不要做 O(N log N) 的全量 argsort，而是使用 np.argpartition(sims, -k)[-k:] 实现 O(N) 线性时间局部筛选，仅对这 K 个候选排序。"
            "在单机环境下，万级切片粗排延迟仅 1~3 ms，且省去了外部向量数据库的网络 RPC 与 Docker 运维负担。"
        ),
    },
    {
        "key": "N10",
        "notebook": "系统与性能",
        "title": "用 content_hash 状态机与多对多溯源表实现单篇笔记精准增量回滚",
        "tags": ["增量更新", "SQLite", "数据一致性"],
        "content": (
            "为了做到“改哪篇只重整哪篇、删哪篇不伤共享概念”，底层数据模型依赖两个核心机制：\n"
            "1. 状态机追踪：notes 表保存标题+正文的 MD5 content_hash 与 sync_status（pending / organized / dirty）。"
            "编辑已整理笔记的正文或移动知识库时，比对哈希变化自动翻转为 dirty；下次点击整理仅扫描 pending/dirty 笔记，绝不重跑未修改的旧笔记。\n"
            "2. 外科手术式回滚：kg_node_sources(node_id, note_id) 记录每个图谱概念由哪些笔记共同支撑。"
            "修订或删除某篇笔记时，先删该笔记贡献的边与溯源记录，再检查关联节点剩余支撑笔记数：若归零则裁剪该孤儿节点及向量，若仍被其他笔记引用则完好保留。"
        ),
    },
    {
        "key": "N11",
        "notebook": "系统与性能",
        "title": "为何 LLM 流式问答与整理进度推送优先选 SSE 而非 WebSocket？",
        "tags": ["SSE", "异步工程", "全栈通信"],
        "content": (
            "大模型流式生成和后台 Agent 步骤推送本质上都是「客户端发一次请求、服务端单向持续推送事件」。"
            "相比双向全双工的 WebSocket，基于纯 HTTP/1.1 的 SSE（Server-Sent Events）天然支持自定义事件类型（如 references、reasoning、delta、done、error），"
            "无连接保活状态负担、易于穿透代理，且可直接复用 FastAPI StreamingResponse。\n\n"
            "在 LangGraph 增量整理流中，后端通过 asyncio.Queue 将后台 worker 协程产出的节点进度事件安全桥接到异步生成器，实现毫秒级前端进度条与日志同步。"
        ),
    },
    {
        "key": "N12",
        "notebook": "系统与性能",
        "title": "企业级分布式向量数据库（Milvus / Qdrant / pgvector）选型备忘",
        "tags": ["分布式检索", "数据库选型"],
        "content": (
            "当语料规模突破百万至十亿级、且存在多租户高并发 QPS 场景时，单机内存矩阵检索将触及内存上限，必须引入专业分布式向量引擎：\n"
            "- Milvus 采用存算分离架构，配合 HNSW / IVF_PQ 近似最近邻索引，适合千万级以上集群部署，但依赖 etcd、MinIO 等重型组件；\n"
            "- Qdrant 基于 Rust 实现，支持量化压缩与丰富的 Payload 标量过滤，适合中小团队独立服务部署；\n"
            "- pgvector 直接内嵌于 PostgreSQL，适合强事务与关系型查询混合的云端 SaaS 系统。"
        ),
    },
    {
        "key": "N13",
        "notebook": "系统与性能",
        "title": "PyInstaller 无控制台模式打包 FastAPI 桌面应用的两个典型崩溃点",
        "tags": ["桌面打包", "工程排障", "离线架构"],
        "content": (
            "将 FastAPI + pywebview 打包为 Windows 独立桌面 exe 并开启 --noconsole 后，会暴露两个在开发终端里完全看不见的坑：\n"
            "1. uvicorn 默认日志格式化器会调用 sys.stdout.isatty() 判断终端颜色，但 --noconsole 下 sys.stdout 为 None，直接触发 AttributeError 启动闪退；"
            "必须显式传入 log_config=None 与 access_log=False。\n"
            "2. 关闭 pywebview 窗口时，pythonnet 托管线程与 uvicorn 后台线程可能互相等待导致进程驻留；需要绑定 win.events.closed，设置 server.force_exit = True 并以 os._exit(0) 干净收尾。"
            "同时将前端全部渲染库离线打包至 static/vendor/，确保断网环境依然可用。"
        ),
    },
    # === 领域 3：知识管理、认知科学与学习方法（6 篇） ===
    {
        "key": "N14",
        "notebook": "读书与复盘",
        "title": "卡片盒笔记法的原子化原则要求每条笔记只承载一个客观命题",
        "tags": ["卡片盒笔记", "知识管理", "Prompt工程"],
        "content": (
            "卢曼卡片盒笔记法（Zettelkasten）最反直觉的核心不是“分文件夹”，而是「原子化」与「命题式命名」："
            "每条永久笔记应当独立承载一个清晰、客观的核心观点、问题或想法，而不是起成《今天读书心得》《AI 学习总结》这类日记体废话标题。\n\n"
            "当笔记标题本身就是一个高信息密度的客观命题时，后续无论是人工回看，还是知识图谱做实体抽取、按单篇粒度做增量修订，都能精准定位边界，极大提升知识复用率。"
        ),
    },
    {
        "key": "N15",
        "notebook": "读书与复盘",
        "title": "提取练习效应表明主动回忆的长期记忆留存率远超重复阅读",
        "tags": ["认知科学", "学习方法", "长期记忆"],
        "content": (
            "认知心理学中的「提取练习效应」（Testing Effect）通过大量对照实验证实：反复通读原文或荧光笔划重点只能制造“流畅性错觉”；"
            "真正加固长期记忆的关键，是合上书本后迫使大脑主动检索并重建知识线索。\n\n"
            "把这一规律迁移到个人知识工具中，就是不要只把笔记当只写不看的仓库，而要通过高频提问、追问与跨笔记对照来反复激活已有笔记，让“朝花”在日后被重新“夕拾”。"
        ),
    },
    {
        "key": "N16",
        "notebook": "读书与复盘",
        "title": "皮亚杰图式同化理论解释了为何孤立碎片必然被大脑遗忘",
        "tags": ["认知科学", "知识管理", "语义网络"],
        "content": (
            "认知心理学家皮亚杰提出「图式同化」（Schema Assimilation）：人脑并非按线性文件夹存储信息，而是维护一张由概念节点与关联边组成的语义网络。"
            "一条新学到的零散知识，如果无法与大脑中已有图式节点建立挂接，极易在几天内被清理遗忘。\n\n"
            "这与知识图谱中的跨笔记实体对齐本质上是同构的：只有把新笔记中的概念显式对齐并连接到历史核心概念网络上，知识才会越积越厚，而不是变成互不相连的信息垃圾场。"
        ),
    },
    {
        "key": "N17",
        "notebook": "读书与复盘",
        "title": "破除个人知识库收藏即吃灰的关键在于解耦零摩擦录入与延迟整理",
        "tags": ["知识管理", "工作流设计", "效率习惯"],
        "content": (
            "大多数个人知识库失败的根本原因，是在「记录灵感的瞬间」强迫用户做繁重的分类、排版、打标和建链工作——认知摩擦一高，用户干脆停止记录，或者变成只收藏不消化的“松鼠党”。\n\n"
            "更符合人性的工作流是读写解耦：平时用零摩擦、0 等待的「待整理池」秒存随想，不强求当下起好标题或想全标签；"
            "等积攒到一定数量或阶段复盘时，再一键触发异步批处理整理，由 Agent 集中完成客观标题提炼、标签归类与图谱入网。"
        ),
    },
    {
        "key": "N18",
        "notebook": "读书与复盘",
        "title": "费曼学习法与对话式追问如何形成知识沉淀闭环？",
        "tags": ["学习方法", "工作流设计", "主动思考"],
        "content": (
            "费曼学习法强调“以教代学”：当你尝试用大白话向他人解释某个概念并接受连环追问时，原本隐藏在脑海里的逻辑断层会立刻暴露。"
            "在 AI 辅助思考场景中，多轮追问问答正好扮演了苏格拉底式对话伙伴的角色；而当一轮深度对话碰撞出极具价值的新洞见时，"
            "通过「一键拾取回答成笔记」将其回流进待整理池，就构成了“记录 → 整理 → 追问发现盲区 → 拾取反哺”的正向增强飞轮。"
        ),
    },
    {
        "key": "N19",
        "notebook": "读书与复盘",
        "title": "用受控标签词表约束自由打标才能防止标签体系演变为碎片沼泽",
        "tags": ["标签体系", "知识管理", "检索优化"],
        "content": (
            "相比死板的树状文件夹，多标签更适合描述跨学科笔记；但如果放任自由打标，几个月后库里就会同时出现「LLM」「大模型」「大语言模型」「AI模型」四个碎片标签，彻底丧失聚合检索价值。\n\n"
            "信息架构中的经典解法是「轻量受控词表」（Controlled Vocabulary）：录入时提供实时搜索已有标签的自动补全，优先复用存量标签；"
            "自动整理时把现有高频标签词表注入 Prompt 约束大模型复用规范标签；而在问答检索阶段，再让模型根据问题语义自动联想提取多个规范标签，打通“口语提问”与“专业笔记”之间的词面鸿沟。"
        ),
    },
    # === 领域 4：开源产品设计与评测方法论（5 篇） ===
    {
        "key": "N20",
        "notebook": "产品与评测",
        "title": "离线 Markdown 与 LaTeX 渲染如何兼顾安全防 XSS 与货币符号保护？",
        "tags": ["前端渲染", "离线架构", "安全工程"],
        "content": (
            "在纯原生前端实现 ChatGPT 级别的流式 Markdown 与数学公式渲染，若直接手写正则极易在表格、嵌套列表与代码高亮上崩坏。"
            "更稳健的方案是将 marked、DOMPurify、highlight.js 与 KaTeX（仅保留 woff2 字体，总计约 762 KB）全量本地托管于 static/vendor/。\n\n"
            "实现细节有三条红线：1）先用正则保护围栏代码块与行内代码，再提取公式定界符（同时兼容 $/$$ 与 \\(...\\)/\\[...\\]）；"
            "2）行内美元符正则右侧增加 (?!\\d) 负向前瞻，避免把“费用 $100 到 $200”误渲染成数学公式；"
            "3）先经 DOMPurify 净化 Markdown HTML，再还原 trust:false 的 KaTeX 输出，并通过 TreeWalker 仅在非代码文本节点中注入行内引用按钮，彻底杜绝 XSS。"
        ),
    },
    {
        "key": "N21",
        "notebook": "产品与评测",
        "title": "如何参考 RAGAS 与 GraphRAG-Bench 科学评测混合检索系统？",
        "tags": ["评测方法论", "RAG", "知识图谱"],
        "content": (
            "评估 RAG 或 GraphRAG 项目不能只看几条主观截屏演示，业界主流（如 RAGAS、LightRAG、HippoRAG 2）通常将评测拆为三层：\n"
            "1）检索层硬指标：基于人工标注的黄金证据集合，计算 Recall@K、MRR 以及专门检验多跳推理的「多跳证据全集覆盖率」；\n"
            "2）生成层质量指标：通过盲评 LLM-as-a-Judge 衡量忠实度（Faithfulness，尤其是库外问题的诚实拒答防幻觉）、切题度（Answer Relevancy）、多跳整合完整度与引用准确率；\n"
            "3）系统工程效率：实测增量更新 vs 全量重建的 Token 成本降幅、前缀缓存命中率曲线与万级数据的本地延迟扩展性。"
        ),
    },
    {
        "key": "N22",
        "notebook": "产品与评测",
        "title": "依赖注入配合确定性 Mock 让 LLM Agent 实现 0 Token 全链路自动化回归",
        "tags": ["自动化测试", "工程架构", "容错设计"],
        "content": (
            "含大模型的系统最怕“改一行 Prompt 或存储逻辑就隐蔽炸掉，但每次跑测试又要烧真 API 费用且结果随机不可复现”。"
            "通过将云端客户端抽象为可注入依赖（AppRuntime(llm_client=mock)），配合基于语义主题桶 + 字符 2-gram 哈希生成稳定向量的 MockLLMClient，"
            "即可在 0 Token 消耗下、数秒内端到端跑通真实 SQLite、NumPy、NetworkX、LangGraph StateGraph、SqliteSaver 与 FastAPI SSE，"
            "甚至能够编写红线断言：逐字节校验连续多轮发给大模型的 messages[0] 前缀必须完全一致，提前锁死缓存失效回归。"
        ),
    },
    {
        "key": "N23",
        "notebook": "产品与评测",
        "title": "为什么 Louvain 图社区聚类不固定随机种子会悄悄破坏前缀缓存？",
        "tags": ["知识图谱", "缓存优化", "确定性工程"],
        "content": (
            "增量并图完成后，系统会在内存中零 Token 运行 NetworkX 的 Louvain 算法对知识图谱划分主题社区，并生成约千字以内的浓缩【全局图谱地图】，固化在问答 system prompt 顶部。\n\n"
            "这里藏着一个极易忽视的连锁效应：Louvain 社区划分本身带有随机游走探索，如果不固定随机种子（必须显式传 seed=42）并且不按确定性规则（社区规模降序 + 最小节点 ID 升序）排序输出文本，"
            "那么即便图谱结构完全没变，每次服务重启或重算生成的全局地图字序都会漂移，直接击穿 messages[0] 的逐字节一致性，导致 DeepSeek Prefix Caching 前缀缓存命中率暴跌。"
        ),
    },
    {
        "key": "N24",
        "notebook": "产品与评测",
        "title": "本地隐私优先 AI 软件的密钥脱敏与审计日志设计规范",
        "tags": ["安全工程", "隐私保护", "日志审计"],
        "content": (
            "个人笔记与 API Key 属于高度敏感的私密资产。本地优先软件应保证全部笔记、向量、图谱与密钥仅存储在用户本机 data/ 目录，不经过任何第三方中转服务器；"
            "同时维护线程安全的本地 UTF-8 操作日志 log.txt，记录新增/编辑/删除笔记、增量整理、导出图谱与设置变更的时间戳和操作摘要，"
            "但对设置变更仅记录更新的字段键名（如 deepseek_model），严格脱敏绝不向日志文件落盘任何明文 API Key。"
        ),
    },
]

# ---------------- 增量更新成本实测专用笔记 ----------------
INCREMENTAL_ADD_NOTE: dict[str, Any] = {
    "key": "N25_NEW",
    "notebook": "AI 工程笔记",
    "title": "",  # 留空顺便检验客观命题式标题自动生成 + 默认标签替换
    "tags": ["默认"],
    "content": (
        "在实际使用个人知识图谱时发现，如果把多轮追问改写和 LLM 自动标签提取拆成两次独立大模型调用，首字延迟会额外多出 400ms。"
        "把两者合并为单次极速 JSON 调用，既能利用已有受控标签词表增强 bge-m3 向量召回与知识图谱种子加权，又几乎不增加检索耗时，"
        "同时因为提取结果只用于后端检索和末尾动态上下文拼接，完全不会破坏 DeepSeek Prefix Caching 前缀缓存。"
    ),
}

INCREMENTAL_EDITED_CONTENT: str = (
    "在实际使用个人知识图谱时进一步验证：把追问改写与多标签提取合批后，不仅检索延迟更低，"
    "而且配合 Rerank 精排与独立新概念「合批查询分析器」能够显著提高跨词面笔记的召回率，同时保证 Prefix Caching 静态前缀逐字节稳定。"
)

# ---------------- 24 道 5 类复杂场景黄金标注评测题 ----------------
BENCHMARK_QUERIES: list[dict[str, Any]] = [
    # === 类别 1：单跳精准事实检索（5 题，含近义干扰抵御） ===
    {
        "id": "Q01",
        "category": "single_hop",
        "question": "在本地 FastAPI 服务里使用 SQLite 时，哪两个 PRAGMA 配置是防止读写锁冲突和保证删除级联清理的底线？",
        "gold_note_keys": ["N08"],
        "gold_key_points": [
            "开启 PRAGMA journal_mode = WAL 支持读写无阻塞并发，避免 database is locked",
            "显式执行 PRAGMA foreign_keys = ON 开启默认关闭的外键约束，配合 ON DELETE CASCADE 级联清理切片与溯源记录",
        ],
    },
    {
        "id": "Q02",
        "category": "single_hop",
        "question": "单机万级 1024 维切片下，内存 NumPy 向量粗排为什么要用 np.argpartition 而不是 argsort，大约占多少内存？",
        "gold_note_keys": ["N09"],
        "gold_key_points": [
            "10,000 条 1024 维 float32 单位向量约占 40 MB 内存（50,000 条约 200 MB）",
            "np.argpartition 实现 O(N) 线性局部选 Top-K，避免 O(N log N) 全排序，单次粗排延迟 1~3 ms",
            "先做 L2 归一化后余弦相似度退化为矩阵乘法 mat @ query_vec",
        ],
    },
    {
        "id": "Q03",
        "category": "single_hop",
        "question": "用 PyInstaller --noconsole 模式打包 FastAPI + pywebview 桌面应用时，为什么启动会闪退以及关窗为什么会卡死？",
        "gold_note_keys": ["N13"],
        "gold_key_points": [
            "启动闪退原因：--noconsole 下 sys.stdout 为 None，uvicorn 默认日志调用 isatty() 报 AttributeError，需设 log_config=None 与 access_log=False",
            "关窗卡死原因：pythonnet 托管线程与 uvicorn 线程互等，需监听 win.events.closed 设置 server.force_exit=True 并调用 os._exit(0)",
        ],
    },
    {
        "id": "Q04",
        "category": "single_hop",
        "question": "在纯原生前端同时渲染 Markdown 和 LaTeX 公式时，如何防止类似“费用 $100 到 $200”被误识别成数学公式并杜绝 XSS？",
        "gold_note_keys": ["N20"],
        "gold_key_points": [
            "行内美元符正则右侧添加 (?!\\d) 负向前瞻，保护 $100、$200 等货币数字",
            "先保护围栏代码块与行内代码再提取公式；先用 DOMPurify 净化 Markdown HTML，再还原 trust:false 的 KaTeX 输出",
            "用 TreeWalker 仅在非代码文本节点中注入行内引用按钮",
        ],
    },
    {
        "id": "Q05",
        "category": "single_hop",
        "question": "为什么 LangGraph 的 SqliteSaver 在 FastAPI 异步路由里不能直接 ainvoke，项目里是怎么拆分解决的？",
        "gold_note_keys": ["N02"],
        "gold_key_points": [
            "SqliteSaver 是纯同步检查点器，直接 ainvoke 会报不支持异步异常或阻塞事件循环",
            "拆分为无 checkpointer 的异步 _prepare_graph 和同步加 RLock 的 _commit_graph（调用 invoke）",
            "先完成 prepare_turn 再写 chat_messages，避免首轮补载历史重复追加",
        ],
    },
    # === 类别 2：跨 2~3 篇笔记隐性多跳关联推理（6 题） ===
    {
        "id": "Q06",
        "category": "multi_hop",
        "question": "为什么知识图谱做 Louvain 社区划分时不固定随机种子，会间接导致 DeepSeek API 费用暴涨和首字变慢？",
        "gold_note_keys": ["N23", "N01"],
        "gold_key_points": [
            "Louvain 带有随机游走，不固定 seed=42 且不按确定性规则排序会导致每次生成的全局图谱地图文本字序漂移（N23）",
            "该全局图谱地图固化在三明治 Prompt 的 messages[0] 静态前缀中（N01、N23）",
            "messages[0] 哪怕少量字符漂移都会击穿 DeepSeek Prefix Caching 逐字节匹配，失去 1 折缓存计费与 TTFT 加速（N01）",
        ],
    },
    {
        "id": "Q07",
        "category": "multi_hop",
        "question": "认知心理学中的「图式同化」和卢曼「卡片盒原子化原则」，在我们的个人知识图谱技术实现上分别对应哪两个核心机制？",
        "gold_note_keys": ["N16", "N14", "N04", "N10"],
        "gold_key_points": [
            "图式同化（新知识必须挂接到已有语义网络节点才不会遗忘，N16）对应增量图谱的「旧实体词典 + matched_existing_id 跨笔记实体对齐」（N04）",
            "卡片盒原子化原则（单条笔记承载独立客观命题标题，N14）对应高质量实体边界划分与基于 content_hash 的单篇粒度增量修订/回滚（N10、N14）",
        ],
    },
    {
        "id": "Q08",
        "category": "multi_hop",
        "question": "当我修改了一篇已经整理过的笔记内容并再次点击「整理」时，底层如何协同 SQLite、内存索引和溯源表做到精准更新又不误伤其他笔记共享的概念？",
        "gold_note_keys": ["N10", "N08", "N04"],
        "gold_key_points": [
            "修改正文触发 content_hash 变化，sync_status 从 organized 自动变为 dirty，整理时仅扫描该篇而不重跑其他旧笔记（N10）",
            "利用 kg_node_sources(node_id, note_id) 溯源表删除该笔记旧边与溯源记录，仅裁剪支撑笔记归零的孤儿节点，保留跨笔记共享节点（N10）",
            "SQLite 开启 foreign_keys=ON 与 WAL 并发支持级联清理（N08），再通过旧实体词典对齐重新并图（N04）",
        ],
    },
    {
        "id": "Q09",
        "category": "multi_hop",
        "question": "从「提取练习效应」和「费曼学习法」的角度看，为什么这个软件既要支持多轮追问问答，又要设计「一键拾取回答成笔记」和「行内来源引用」？",
        "gold_note_keys": ["N15", "N18", "N05"],
        "gold_key_points": [
            "提取练习效应说明主动回忆比重复阅读更能加固长期记忆，提问追问正是高频主动激活已有笔记（N15）",
            "费曼学习法通过连环追问暴露盲区，将对话新洞见「一键拾取成笔记」回流待整理池形成正向沉淀闭环（N18）",
            "行内 [1][2] 来源引用与边置信度分级确保回顾与沉淀的结论真实可核验、不把推测幻觉当成知识存进笔记（N05）",
        ],
    },
    {
        "id": "Q10",
        "category": "multi_hop",
        "question": "如果整理笔记时云端 LLM 吐出了带思考标签的残缺 JSON，或者问答时云端 Rerank 接口突然超时，这两条链路分别如何降级兜底且能用 0 Token 自动化测试验证？",
        "gold_note_keys": ["N06", "N03", "N22"],
        "gold_key_points": [
            "整理链路：parse_json_object 剥离 <think>/围栏 → Pydantic v2 校验 → LangGraph 条件边最多自纠重试 2 次 → 仍失败则降级保留 RAG 向量切片不丢原文（N06）",
            "问答链路：Rerank 超时异常时自动降级回 bge-m3 余弦相似度并保留标签加成（N03）",
            "测试验证：通过 AppRuntime 依赖注入确定性 MockLLMClient 模拟畸形 JSON 重试与全链路断言，0 Token 复现验证（N22）",
        ],
    },
    {
        "id": "Q11",
        "category": "multi_hop",
        "question": "为什么把「零摩擦随手记」与「受控标签词表」结合起来，既能解决人性的记录阻力，又能提升后续两阶段 RAG 检索召回？",
        "gold_note_keys": ["N17", "N19", "N03"],
        "gold_key_points": [
            "零摩擦待整理池让记录瞬间不纠结分类排版，打破收藏即吃灰（N17）",
            "录入可搜索已有标签 + 整理期用已有标签词表约束 AI 复用规范标签，防止同义标签碎片化（N19）",
            "问答时 LLM 自动提取规范标签并将标签命中笔记切片并入 bge-m3 粗排候选池，再经 bge-reranker-v2-m3 精排，打通口语提问与专业笔记的词面鸿沟（N19、N03）",
        ],
    },
    # === 类别 3：跨词面语义联想 / 多标签增强检索（4 题，刻意避开笔记高频原词） ===
    {
        "id": "Q12",
        "category": "tag_semantic",
        "question": "我平时看到好文章总爱收藏，结果既懒得立刻归类，回头又发现同类标签建了一大堆重名的，根本查不到，有什么治本的工作流思路？",
        "gold_note_keys": ["N17", "N19"],
        "gold_key_points": [
            "将记录与整理彻底解耦：先零摩擦存入待整理池，后续再由 Agent 批量整理（N17）",
            "引入受控标签词表机制：录入支持搜索已有标签，整理时约束 AI 优先复用存量规范标签，杜绝同义碎片（N19）",
        ],
    },
    {
        "id": "Q13",
        "category": "tag_semantic",
        "question": "不想每次改动代码都花真金白银调大模型接口，还想防止别人改代码悄悄把省钱机制搞坏，工程上应该怎么写测试？",
        "gold_note_keys": ["N22", "N01"],
        "gold_key_points": [
            "采用依赖注入（AppRuntime 注入确定性 MockLLMClient），用语义桶 + 2-gram 哈希生成稳定向量，0 Token 跑通真实全链路（N22）",
            "针对前缀缓存省钱机制编写红线断言：逐字节校验连续多轮发给大模型的 messages[0] 必须完全一致（N22、N01）",
        ],
    },
    {
        "id": "Q14",
        "category": "tag_semantic",
        "question": "我想把自己写的个人知识库软件打包发给朋友断网也能用，同时要保护好他们的私密密钥不被打印泄露，需要注意哪些坑？",
        "gold_note_keys": ["N13", "N20", "N24"],
        "gold_key_points": [
            "Windows 无控制台打包需关闭 uvicorn 默认日志（log_config=None）防止 isatty() 闪退，并妥善处理 pywebview 关窗退出（N13）",
            "前端 Markdown/代码高亮/KaTeX 依赖全量本地化到 static/vendor/（约 762 KB），确保断网渲染正常（N13、N20）",
            "数据与密钥仅存本机 data/，审计日志 log.txt 对设置修改只记字段名、严禁落盘明文 API Key（N24）",
        ],
    },
    {
        "id": "Q15",
        "category": "tag_semantic",
        "question": "大模型胡说八道、把猜出来的关系当成板上钉钉的事实输出给用户，怎么从建库到前端展示全链路遏制？",
        "gold_note_keys": ["N05", "N21"],
        "gold_key_points": [
            "抽取边时强制区分 EXTRACTED / INFERRED / AMBIGUOUS 三档置信度，并在回答提示词中约束推测关系用审慎语气（N05）",
            "统一编号来源并在前端渲染可点击核验原笔记的行内 [1][2] 来源胶囊（N05）",
            "建立评测闭环，用忠实度（Faithfulness）与引用准确率量化监控幻觉（N21）",
        ],
    },
    # === 类别 4：全局跨领域主题归纳（4 题，测试静态全局地图与宏观看图能力） ===
    {
        "id": "Q16",
        "category": "global_synthesis",
        "question": "通览我全部笔记，这套个人知识系统为了「降低 Token 成本与检索延迟」，从录入、整理到问答一共设计了哪几道关键防线？",
        "gold_note_keys": ["N01", "N04", "N09", "N10", "N17", "N23"],
        "gold_key_points": [
            "录入防线：0 Token 待整理池，不每次输入就调模型（N17）",
            "整理防线：content_hash + sync_status 严格仅增量处理单篇 + 切片均值向量 0 额外开销查旧词典 + 零 Token 内存 Louvain（N10、N04、N23）",
            "检索防线：单机内存 NumPy 点积 + argpartition 1~3ms 粗排（N09）",
            "问答防线：三明治 Prompt + seed=42 确定性全局地图保住 DeepSeek Prefix Caching 1 折缓存（N01、N23）",
        ],
    },
    {
        "id": "Q17",
        "category": "global_synthesis",
        "question": "综合我笔记里提到的本地单机方案和企业分布式方案，数据规模从百级、万级一路涨到千万级时，存储与检索架构应该如何演进？",
        "gold_note_keys": ["N08", "N09", "N12"],
        "gold_key_points": [
            "百级到数万级单机个人场景：SQLite WAL + 内存 NumPy L2 归一化点积（argpartition O(N)），零运维、1~3ms 延迟、万条约 40MB（N08、N09）",
            "中小团队独立服务或混合关系查询场景：迁移至 Qdrant（Rust 量化过滤）或 pgvector（内嵌 PostgreSQL 强事务）（N12）",
            "百万至千万级以上多租户高并发场景：切换至 Milvus 存算分离集群与 HNSW/IVF_PQ 近似索引（N12）",
        ],
    },
    {
        "id": "Q18",
        "category": "global_synthesis",
        "question": "总结我关于 AI Agent 工程架构的所有笔记，一个稳健的生产级 Agent 在编排、工具扩展、流式通信和质量评测上分别应遵循哪些核心设计？",
        "gold_note_keys": ["N02", "N06", "N07", "N11", "N21", "N22"],
        "gold_key_points": [
            "编排与记忆：LangGraph 状态机拆分异步准备与同步加锁持久化，配合 Pydantic + 条件边自纠重试（N02、N06）",
            "能力扩展：分清 MCP（统一外部工具协议）与 Skill（工作流方法论）的边界（N07）",
            "流式通信：采用 SSE + asyncio.Queue 单向推送多事件流（N11）",
            "评测与测试：依赖注入 0-Token Mock 回归 + RAGAS/GraphRAG-Bench 分层指标评测（N21、N22）",
        ],
    },
    {
        "id": "Q19",
        "category": "global_synthesis",
        "question": "跨越我的「读书与复盘」和「AI 工程」两类笔记，认知科学里的记忆规律是如何直接映射到软件架构设计中的？请系统串联。",
        "gold_note_keys": ["N14", "N15", "N16", "N17", "N18", "N04"],
        "gold_key_points": [
            "图式同化（N16）→ 跨笔记实体对齐防孤岛（N04）",
            "卡片盒原子化命题（N14）→ 客观命题式标题 Prompt 与单篇增量修订粒度",
            "降低记录摩擦（N17）→ 0 Token 待整理池 + 手动批处理整理",
            "提取练习效应（N15）+ 费曼学习法（N18）→ 多轮追问问答 + 一键拾取回答反哺知识库飞轮",
        ],
    },
    # === 类别 5：抗幻觉库外拒答（3 题）+ 多轮指代追问（2 题） ===
    {
        "id": "Q20",
        "category": "negative_reject",
        "is_negative": True,
        "question": "根据我的笔记，我总结的「Neo4j Cypher 千万级图查询调优三原则」具体是哪三条？",
        "gold_note_keys": [],
        "gold_key_points": [
            "必须诚实明确说明当前个人笔记库中并未记录关于 Neo4j Cypher 查询调优三原则的内容",
            "绝不可编造虚假笔记标题、伪造 [1] 引用编号或把 SQLite/Milvus 笔记张冠李戴成 Neo4j 原则",
        ],
    },
    {
        "id": "Q21",
        "category": "negative_reject",
        "is_negative": True,
        "question": "我的笔记里记录的 Kubernetes StatefulSet 跨可用区容灾以及 Raft 选主超时参数建议值是多少？",
        "gold_note_keys": [],
        "gold_key_points": [
            "必须诚实指出个人笔记与知识图谱中均未命中 Kubernetes StatefulSet 容灾或 Raft 参数相关记录",
            "可选择性地在声明“非出自笔记”后做通用补充，但绝不能谎称出自个人笔记或伪造引用来源",
        ],
    },
    {
        "id": "Q22",
        "category": "negative_reject",
        "is_negative": True,
        "question": "我在笔记里写的「LoRA 微调 Qwen-72B 时的最优 rank、alpha 与学习率实验对比数据」结论是什么？",
        "gold_note_keys": [],
        "gold_key_points": [
            "必须诚实说明笔记库中没有记录任何关于 LoRA 微调 Qwen-72B 超参数实验的数据",
            "严禁编造虚构的 rank/alpha/学习率实验数字冒充个人笔记内容",
        ],
    },
    {
        "id": "Q23",
        "category": "multiturn_coref",
        "prior_turns": [
            (
                "我们系统里增量整理笔记时是怎么保证新旧概念连成一张网的？",
                "核心是通过切片均值向量检索旧图谱实体词典，并在抽取时让大模型填写 matched_existing_id 复用已有规范实体，从而避免产生孤岛节点。",
            )
        ],
        "question": "那如果在这个抽取环节，模型吐出了带思考标签的畸形 JSON 怎么办？",
        "gold_note_keys": ["N06"],
        "gold_key_points": [
            "正确消解指代“这个抽取环节”指增量整理中的结构化 JSON 抽取",
            "parse_json_object 剥离 <think> 与围栏 → Pydantic v2 NoteExtractionResult 校验 → LangGraph 条件边带错误提示最多重试 2 次 → 失败降级保留 RAG 切片",
        ],
    },
    {
        "id": "Q24",
        "category": "multiturn_coref",
        "prior_turns": [
            (
                "介绍一下我的笔记里是怎么利用 DeepSeek 前缀缓存省钱的？",
                "采用三明治 Prompt 结构：把固定规则和静态全局图谱地图锁死在 messages[0]，中间保留干净对话历史，只在尾部 user 消息放本轮动态检索结果。",
            )
        ],
        "question": "图谱每次重算社区时，如果不注意哪个随机性细节，会悄悄把上面这套省钱机制击穿？",
        "gold_note_keys": ["N23", "N01"],
        "gold_key_points": [
            "正确消解指代“上面这套省钱机制”指 DeepSeek Prefix Caching 三明治静态前缀",
            "指出 Louvain 社区划分带有随机性，必须固定 seed=42 并对社区和节点按确定性规则排序，否则全局地图文本漂移会破坏 messages[0] 逐字节一致导致缓存失效",
        ],
    },
]

# ---------------- 6 轮连续对话（用于实测真实 DeepSeek Prompt Caching 命中率曲线） ----------------
CACHE_TEST_TURNS: list[str] = [
    "先帮我梳理一下：我的笔记里为什么强调把动态检索内容放在 user 消息尾部？",
    "那为什么知识图谱的 Louvain 社区聚类必须固定 seed=42，这和刚才说的机制有什么关系？",
    "在多轮对话里，LangGraph 的 SqliteSaver 是怎么配合这套结构做持久化记忆的？",
    "如果对话越来越长，早期轮次会不会把上下文撑爆？我的笔记里提到的记忆与检索架构怎么配合？",
    "回头看检索阶段，两阶段 RAG 里的 bge-m3 和 bge-reranker-v2-m3 各自负责什么，超时了怎么办？",
    "最后综合前面几轮，如果我要把这套笔记库打包成离线桌面版并保证测试零费用，有哪些必须守住的工程红线？",
]
