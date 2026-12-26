# 小说风格润色引擎 · Web 控制台

面向长篇网文写作的「风格化润色」系统：先用**多视角 Stacking 集成分类器**判断段落风格，再通过 **RAG 双路检索**（pgvector 稠密检索 + PostgreSQL 全文检索）召回该风格的参考语料，交给大模型做**受约束生成**，并用**质量门禁**自动纠错。

---

## 一、核心特性

1. **多视角 Stacking 集成分类器**
   - 语义视角：BGE-small-zh（512 维）句向量 + 逻辑回归
   - 词汇/句法视角：jieba TF-IDF（1000 维）⊕ 结构化特征（句长、标点密度、对话占比等）→ 随机森林
   - 元学习器：LogisticRegression 融合两路概率
   - 置信度低于 0.35 时降级为「通用」风格并在界面标注；Web 端「重新训练分类器」直接产出集成模型（不会降级为单视角）

2. **RAG 双路检索**
   - 稠密路：pgvector `embedding <-> query` 精确最近邻，按 `style_tag` 过滤
   - 稀疏路：jieba 分词 + PostgreSQL 全文检索（`to_tsvector` + GIN 索引，词级 OR + 单字 OR 双路 tsquery）
   - RRF 融合（k=60）+ 多样化取样；支持多风格权重融合检索（按权重分配各风格配额）

3. **大模型受约束生成**
   - Prompt 由「系统角色 + 风格描述 + 字数限制 + 润色模式 + 参考片段 + 前情提要 + 章节体检宏观约束 + 记忆库上下文」拼装
   - 三种润色模式：normal（保持篇幅）/ expand（扩写）/ condense（精简）
   - DeepSeek 调用带 `max_tokens=2048`，429/5xx 指数退避重试（最多 3 次尝试）

4. **质量门禁与自动纠错**
   - 每段生成后计算三项指标：语义相似度（防跑题）、字数比（防过度扩写）、目标风格得分（分类器）
   - 门禁三档：high / medium / low（low 关闭自动重试）；不达标时自动追加纠错要求重生成一次
   - 调用失败时结果置空并返回 `error` 字段，错误文案不会混入正文或导出文件

5. **多项目记忆库**
   - 每本小说一个记忆库，上传 TXT 自动切片（250 字/片段）并写入 pgvector
   - 润色时按当前段落做稠密检索召回相关设定，并可继承该库「最新上下文」作为前情
   - 支持建库、追加上传、删除

6. **ETL 数据清洗与风格扩充**
   - 上传 TXT → 编码探测/清洗（剔除短行、低中文占比段落）→ 质量报告 → 切片（450 字/片段）
   - 以风格质心或参考文本为基准，用 BGE 相似度筛选候选片段（默认阈值 0.65、最短 100 字、最多展示 200 条）
   - 人工勾选后批量入库，入库前按 MD5 自动去重
   - 上传限制：单文件 ≤ 5MB，单次最多处理 3000 个切片（超出部分丢弃并在响应中告知）

---

## 二、技术栈

| 层级 | 选型 |
|---|---|
| 前端 | 原生 HTML / CSS / JavaScript（无构建工具），`web/index.html` + `web/app.js` + `web/styles.css` |
| 后端 | Python 3.10+、FastAPI、Uvicorn、Pydantic v2 |
| 数据库 | PostgreSQL + pgvector 扩展（向量与全文检索均在库内完成） |
| 检索 | pgvector 稠密检索 + PostgreSQL 全文检索（GIN）+ RRF 融合 |
| 模型 | BGE-small-zh-v1.5（本地 SentenceTransformers）、scikit-learn 集成分类器、DeepSeek Chat API |
| 其他 | jieba（分词）、joblib（模型持久化）、python-multipart（文件上传） |

> 说明：早期版本的 FAISS 向量索引与独立 BM25 索引文件**已废弃**，全部检索能力已迁移到 PostgreSQL + pgvector。

---

## 三、目录结构

```
小说风格润色引擎/
├── app.py                     # FastAPI 入口：管理接口、静态页面与路由装配
├── api/                       # /api/v1/* 接口：runs.py（Agent 任务队列）、chapter.py（章节辅助）
├── agent/                     # Agent Runtime、工具注册、章节辅助工具、worker 与检查点状态机
├── engine.py                  # 引擎：分类器、检索融合、Prompt 组装、LLM 调用、质量门禁、记忆库、体检、灵感
├── database.py                # PostgreSQL + pgvector 数据层：连接池、建表、向量/全文检索、CRUD
├── library_manager.py         # ETL 清洗、切片、风格画像（TF-IDF + TextRank）
├── models.py                  # 集成分类器与结构化特征提取
├── retrieval_utils.py         # RRF 融合与证据截断纯函数
├── quality_gate.py            # 质量门禁阈值与重试原因纯规则
├── config.py                  # LLM 价格与成本估算（读取环境变量）
├── train_ensemble.py          # 多视角 Stacking 分类器训练（CLI 与 Web 端共用）
├── tests/                     # pytest 最小测试（RRF、门禁、run 生命周期）
├── requirements.txt
├── requirements-dev.txt       # CI/本地测试依赖（pytest、ruff 等轻量包）
├── .env                       # 真实配置（需自行创建，勿提交仓库）
├── .env.example               # 环境变量占位符模板
├── .gitignore
├── core_assets/
│   ├── style_classifier_ensemble.pkl   # 集成模型（Web 端训练产物）
│   ├── style_classifier_bge.pkl        # legacy 单视角模型（仅离线对比用）
│   ├── final_style_library.jsonl       # legacy 语料备份（仅迁移用）
│   └── style_library.db                # legacy SQLite 备份（仅迁移用）
├── scripts/launch.py          # 一键启动 API + worker
├── eval/metrics.py            # 约束检查与文本指标（运行时工具层复用）
├── web/
│   ├── index.html
│   ├── app.js
│   └── styles.css
└── raw_corpus/                # 原始语料（可选，本地目录不入库）
```

---

## 四、快速开始

### 1. 环境准备

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. 数据库准备

安装 PostgreSQL（建议 14+）并启用 pgvector：

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

表结构由 `database.py` 在应用启动时自动创建（含 GIN 全文索引、向量列与观测表 `llm_usage_logs`），无需手动执行 DDL。

### 3. 配置环境变量

复制 `.env.example` 为 `.env` 并填入真实值（`.env` 已被 `.gitignore` 忽略，切勿提交）：

```ini
DEEPSEEK_API_KEY=sk-xxxxxxxxxxxxxxxx

# 必填：数据库密码（缺失时应用会在启动阶段报错退出）
NOVEL_DB_PASSWORD=your_password

# 必填：Agent 接口鉴权 Key，格式 key:user，多个用逗号分隔
# Web 端在「Agent 工作台」填写冒号前的 key；也可直接作为 Authorization: Bearer <key> 或 X-API-Key
AGENT_API_KEYS=change-me:alice

# 可选：worker 同时处理的任务数（整章并发润色时生效），默认 3，最大 8
AGENT_WORKER_CONCURRENCY=3

# 可选：数据库连接（不填则使用 database.py 内默认值）
NOVEL_DB_HOST=127.0.0.1
NOVEL_DB_PORT=5432
NOVEL_DB_NAME=novel_polisher
NOVEL_DB_USER=postgres
# 可选：连接池大小（每个进程独立）
NOVEL_DB_POOL_MIN=1
NOVEL_DB_POOL_MAX=10

# 可选：成本估算单价（美元 / 百万 Token；不填则 cost_usd 恒为 0）
DEEPSEEK_INPUT_PRICE_PER_M=0
DEEPSEEK_OUTPUT_PRICE_PER_M=0
```

### 4. 启动服务

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

浏览器打开 <http://127.0.0.1:8000>。

> 安全提示：`/api/v1/*` 已启用 API Key 鉴权（`Authorization: Bearer <key>` 或 `X-API-Key`）；记忆库、风格库、分类器训练等管理接口仍无内置鉴权，请仅监听 `127.0.0.1`；确需局域网访问时请在前置反向代理上做鉴权。

### 5. Docker Compose 部署（从 GitHub 克隆后直接部署）

1. 复制环境变量模板并填写必填项：

   ```bash
   cp .env.example .env
   ```

   Windows 可用 `copy .env.example .env`。至少填写 `DEEPSEEK_API_KEY`、`NOVEL_DB_PASSWORD`、`AGENT_API_KEYS`。

2. 构建并启动数据库、API、Worker：

   ```bash
   docker compose up -d --build
   ```

   首次启动时若本地没有 BGE 向量模型缓存，会自动下载 `BAAI/bge-small-zh-v1.5` 到 `hf_cache` 卷（默认走 `HF_ENDPOINT=https://hf-mirror.com`）；已有缓存会自动离线加载。完全离线环境请在 `.env` 设置 `NOVEL_HF_OFFLINE=1` 并确保模型已缓存。数据库端口映射在本机 `5433`（容器内仍用 `db:5432`）。

3. 检查服务：

   ```bash
   curl http://127.0.0.1:8000/api/health
   ```

   返回 `{"status":"ok", ...}` 即可，全新数据库的 `style_count` 为 `0` 属于正常。

4. 首次初始化风格库与分类器（全新环境没有语料和分类器文件）：

   - 系统在没有任何分类器文件时不会报错，会自动降级为「按用户选择的风格润色」。
   - 打开 <http://127.0.0.1:8000> →「风格扩充」→ 选择「创建新风格」，填写风格名与参考范文，上传该风格 TXT，筛选后勾选入库。至少创建 2 个风格、每个风格至少 2 条语料。
   - 到「风格库管理」点击「重新训练分类器」，训练完成后会生成 `core_assets/style_classifier_ensemble.pkl` 并热加载。
   - 如果已有现成模型文件，也可以把 `style_classifier_ensemble.pkl` 放进 `core_assets/` 后重启 api；但风格语料仍需按上面的方式导入，或自行迁移已有 PostgreSQL 数据。

### 6. 训练分类器（可选）

风格库至少有两个风格、每个风格 ≥2 条语料时可训练：

```bash
python train_ensemble.py
```

也可直接在 Web 端「风格库管理」点击「重新训练分类器」，训练完成后引擎自动热加载集成模型。

### 7. 测试与 CI

最小测试覆盖三块：检索 RRF 融合与证据截断、质量门禁规则、run 生命周期（队列/事件/租约/checkpoint/审批/取消/运行时恢复）。

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -q tests
```

- 纯规则测试（RRF、门禁）不需要数据库和模型；run 生命周期测试需要 PostgreSQL + pgvector。
- 本地数据库不可用时生命周期测试会自动跳过；设置 `REQUIRE_DB_TESTS=1` 则改为直接失败，CI 默认开启。
- GitHub Actions 配置在 `.github/workflows/ci.yml`，会启动 `pgvector/pgvector:pg16` 服务容器后运行 ruff 与 pytest。

---

## 五、界面说明

| 面板 | 能力 |
|---|---|
| 单句润色 | 选主风格或开启多风格权重融合，调用 Agent 润色，查看参考片段与质量指标 |
| 整章润色 | Agent 段落分析与路由（分类器建议 + 人工确认）→ 逐段 Agent 执行（支持并发/串行上下文策略）→ 逐段重新生成、编辑、导出 TXT；支持 Agent 章节节奏体检与 A/B/C 剧情灵感 |
| 记忆库 | 新建/删除记忆库，上传 TXT 追加设定片段 |
| 风格扩充 | 上传 TXT → ETL 清洗 → 相似度筛选候选 → 勾选入库（自动去重） |
| 风格库管理 | 风格画像与关键词、文段明细、手动加文段、重命名、批量删除、重训分类器 |
| 系统设置 | 上下文策略（并发/串行）、质量门禁档位、temperature、系统角色、默认记忆库、主题切换 |

---

## 六、API 概览

### 6.1 Agent 接口（`/api/v1/*`，需 API Key）

鉴权方式二选一：

```http
Authorization: Bearer <key>
X-API-Key: <key>
```

`<key>` 即 `.env` 中 `AGENT_API_KEYS` 冒号前面的部分，多个 key 用逗号分隔。Web 端在「Agent 工作台」填写一次访问密钥后，所有 `/api/v1/*` 请求会自动携带。

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/v1/runs` | 创建润色任务，返回 202 与 `run_id`；支持 `style_weights` 多风格融合 |
| GET | `/api/v1/runs/{run_id}` | 查询任务状态、重试次数与最终草稿 |
| GET | `/api/v1/runs/{run_id}/events` | 任务时间线（JSON；带 `Accept: text/event-stream` 时为 SSE） |
| GET | `/api/v1/runs/{run_id}/artifacts` | 草稿、参考证据、质量门禁结果、审批记录、用量与运行配置 |
| POST | `/api/v1/runs/{run_id}/approve` | 人工审批（批准/驳回） |
| POST | `/api/v1/runs/{run_id}/cancel` | 取消排队中或执行中的任务 |
| GET | `/api/v1/health` | Agent 服务、数据库与 worker 健康检查 |
| GET | `/api/v1/quota` | 当前用户的限流、Token 与成本额度使用情况 |
| POST | `/api/v1/chapter/rhythm` | 章节节奏体检，请求体 `{ "chapter_text": "整章文本" }` |
| POST | `/api/v1/chapter/analyze` | 段落切分与风格路由，请求体 `{ "text", "enabled_styles", "fallback_style", "memory_id"? }` |
| POST | `/api/v1/chapter/inspire` | A/B/C 剧情灵感，请求体 `{ "context_text", "memory_id"?, "style"? }` |

`POST /api/v1/runs` 请求体示例：

```json
{
  "source_text": "雨夜，他拔刀出鞘，冷冷盯着门口的黑影。",
  "style": "冷峻·白描",
  "style_weights": { "冷峻·白描": 0.6, "凌厉·动势": 0.4 },
  "goal": "把这一段润色为复合风格（60% 冷峻·白描 + 40% 凌厉·动势），主风格为【冷峻·白描】，保持剧情与人物不变",
  "polish_mode": "normal",
  "quality_gate": "medium",
  "memory_id": null,
  "constraints": { "chapter_context": "【章节上下文】\n章节体检：主导风格：冷峻·白描\n..." },
  "options": {
    "auto_approve": true,
    "max_repairs": 2,
    "top_k": 3,
    "temperature": 0.7,
    "system_role": "master_writer"
  }
}
```

说明：
- `style_weights` 可省略或传 `{}` 表示单风格；传两个及以上风格时按权重分配参考片段名额，权重最大的风格自动作为主风格。
- `constraints.chapter_context` 用于整章串行衔接、章节体检约束与上文衔接提示。
- 常见 `options`：`auto_approve`（免人工审批，Web 端默认 true）、`max_repairs`、`top_k`、`temperature`、`system_role`、`budget_tokens`、`creativity_level`。
- 创建任务后可轮询 `GET /api/v1/runs/{run_id}` 或订阅 `events`，完成后从 `artifacts` 取 `draft` 与 `evidence`。

> 旧接口 `/api/polish/single`、`/api/polish/analyze`、`/api/polish/execute`、`/api/polish/paragraph`、`/api/polish/inspire`、`/api/analyze/rhythm` 已下线，请统一使用上表 `/api/v1/*` 接口。

### 6.2 管理与观测接口（无 API Key 鉴权，仅建议本机调用）

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 健康检查，返回当前分类器类型与风格数 |
| GET | `/api/styles` | 风格列表 |
| GET | `/api/memory/list` | 记忆库列表 |
| POST | `/api/memory/create` | 新建记忆库 |
| DELETE | `/api/memory/delete` | 删除记忆库 |
| POST | `/api/memory/upload` | 上传 TXT 追加记忆片段（≤5MB，≤3000 片） |
| POST | `/api/library/screen` | 上传 TXT 筛选候选语料（≤5MB，≤3000 片） |
| POST | `/api/library/commit` | 批量入库（自动去重） |
| GET | `/api/library/overview` | 风格库概览与批次统计 |
| GET | `/api/library/items` | 文段明细（按风格/批次在 SQL 层过滤） |
| POST | `/api/library/items/add` | 手动加文段（自动去重） |
| POST | `/api/library/items/delete` | 批量删除文段 |
| POST | `/api/library/styles/delete` | 删除整个风格库 |
| POST | `/api/library/styles/rename` | 重命名风格库 |
| GET | `/api/library/style-portrait` | 风格画像与关键词 |
| POST | `/api/train_classifier` | 重训集成分类器并热加载 |
| GET | `/api/observability/usage` | LLM 用量/成本/延迟汇总（可选 `task_type` 过滤） |

---

## 七、常见问题

**Q：上传大文件报 413？**
A：单文件上限 5MB；单次最多处理 3000 个切片，超出部分会被丢弃并在响应 `dropped_chunks` 中给出数量。

**Q：为什么点「重新训练分类器」后风格预测变了？**
A：训练会产出新的多视角集成模型并热加载，属于预期行为；如需回退到旧模型，替换 `core_assets/` 下的 pkl 文件后重启即可。

**Q：并发与串行有什么区别？**
A：并发模式下各段独立处理；串行模式下每段会携带上一段的润色结果作为衔接上下文。单段重新生成时同样会带上上文与章节体检约束。

**Q：入库时提示「跳过 N 条重复数据」？**
A：入库前按 MD5 比对该风格下已存在的文段，完全相同的会被跳过，不会重复写入。

**Q：全文检索为什么用 OR 而不是 AND？**
A：检索入参是整段原文，AND 拼接会导致长段落几乎零命中；OR 拼接按词项重叠度排序，再与向量检索做 RRF 融合。