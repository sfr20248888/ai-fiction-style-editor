# 小说润色系统（Novel Style Polisher）

[![CI](https://github.com/sfr20248888/novel-style-polisher/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/sfr20248888/novel-style-polisher/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16%20%2B%20pgvector-4169E1?logo=postgresql&logoColor=white)
![Docker Compose](https://img.shields.io/badge/Docker%20Compose-ready-2496ED?logo=docker&logoColor=white)
![Tests](https://img.shields.io/badge/tests-107%20passed-brightgreen)

> **一句话定位**：面向连载小说作者的文笔润色系统——自建风格库、维护作品前文记忆、按风格整章润色，并把修改后的章节保存回作品。

系统提供两种形态，共用同一套代码：

- **本地完整版**：单人本机使用，Docker Compose 一条命令启动，不需要注册登录，数据保存在本机 PostgreSQL。
- **在线演示版**（`DEMO_MODE=1`）：公开访问，访客自带 DeepSeek Key（只存浏览器、不落库、不写日志），只开放小段润色与只读演示数据，适合放在简历里让面试官直接点开体验。

> **在线演示**：部署到云服务器后把地址填在这里（部署步骤见 [在线演示版部署](#在线演示版部署)；演示地址只放简历，不公开推广）。

![在线演示页](docs/screenshots/demo-home.png)

![演示润色结果：检索证据、质量门禁、重试与 Token](docs/screenshots/demo-result.png)

![流程演示 GIF](docs/screenshots/demo-walkthrough.gif)

> 截图与 GIF 来自在线演示版和干净新手引导图（公版演示数据），不包含任何个人作品、风格库和密钥。

## 效果数据

| 指标 | 结果 | 说明 |
|---|---|---|
| 24 段评测集通过率 | **24/24** | 五轮风格优化评估均全部通过质量门禁 |
| 平均 Token 消耗 | 51,737 → **24,741（降低 47.8%）** | 提示词压缩与检索优化后，效果与性能不下降 |
| 真实整章试用 | **54/54 段成功** | 修复批量额度预留问题后的真实章节润色结果 |
| 质量门禁自动重试 | 评测中 1~4 次 | 不达标时把失败原因写进提示词自动重写一次 |
| 新增风格（示例）24 段 / 真实整章 | **24/24 / 54/54** | 平均篇幅 1.122 / 1.1309，上下文串入 0 段 |
| 上下文串入确定性检查 | 三组 24 段复检 **0 段串入** | 检查上一段整句/长片段，命中触发定向修复 |
| 风格审稿防扩写拒收 | 24 段中 **3 段因 too_long 被拒收** | 修订稿超过当前稿 1.15 倍即拒收，平均篇幅不因审稿膨胀 |

> 以上数据来自本地评测记录（评测集与个人作品原文不上传仓库）。

## 核心流程

1. **建风格**：上传参考范文或整本 TXT，筛选文段入库，自动生成文风卡（风格说明书）。
2. **建作品**：创建作品；已写正文可选「作为前文记忆」或「按章节保存」。
3. **整章分析**：粘贴整章，切分段落并给出风格建议，可逐段调整。
4. **整章润色**：逐段检索风格参考 → 拼提示词 → 调用 DeepSeek → 质量门禁 → 不达标自动重试；支持停止、继续、失败一键重试。
5. **检查与保存**：逐段对比原文与润色结果（标出删改/新增、显示字数变化、可直接修改），查看 Token 用量，确认后另存为新章节或覆盖已有章节；最近一次整章润色会保存到「最近润色」页，刷新后也能找回。
6. **导出与备份**：单章 / 整本 TXT 导出、风格 JSON 导出、一键备份脚本。

## 技术栈与架构

- 后端：Python 3.11、FastAPI、Uvicorn
- 数据库：PostgreSQL 16 + pgvector（Docker 镜像 `pgvector/pgvector:pg16`）
- 向量模型：`BAAI/bge-small-zh-v1.5`（首次启动自动下载，之后离线加载）
- 大模型：DeepSeek API
- 前端：原生 HTML / CSS / JavaScript（无需 Node 构建）
- 后台任务：`agent/worker.py`（API 内联线程或独立 Worker 容器）
- 测试：pytest、ruff、GitHub Actions

```mermaid
flowchart TB
  Browser["浏览器：本地完整版 index.html / 在线演示版 demo.html"]

  subgraph API["FastAPI 应用（app.py）"]
    Guard["访问边界中间件<br/>本地版仅本机 Host / 演示版只放行 /api/demo/*"]
    Web["/api/web/* 页面自用接口"]
    DemoApi["/api/demo/* 受限演示接口"]
    Engine["PolishingEngine<br/>检索 · 提示词 · 调用 · 质量门禁 · 重试"]
  end

  subgraph Worker["后台 Worker（agent/worker.py）"]
    Queue["任务队列：agent_runs / agent_events"]
  end

  DB[("PostgreSQL 16 + pgvector<br/>风格库 · 作品章节 · 文风卡 · 任务 · 用量")]
  BGE["BGE-small-zh 向量模型"]
  LLM["DeepSeek API（本地版用 .env Key / 演示版用访客 Key）"]

  Browser --> Guard
  Guard --> Web --> Queue --> Engine
  Guard --> DemoApi --> Engine
  Engine --> DB
  Engine --> BGE
  Engine --> LLM
  Queue --> DB
```

**在线演示版的关键设计**：

- 演示润色在 API 进程内直接完成，不进任务队列，访客 Key 不写入任务配置、数据库或日志。
- 演示库使用独立的数据库和 Docker 卷，首次启动自动写入公版风格与只读演示作品；不挂载本地的 `data/`、`core_assets/`。
- 管理接口（作品、风格库、助手、训练、观测、`/api/v1/*`、调试页、接口文档）在演示模式下统一返回 403/404。
- 演示结果旁直接展示本次 RAG 参考片段、质量检查指标、自动重试次数和 Token 用量，页面配有五步技术导览。

## 界面预览与新手引导

本地版首次打开会检查服务、数据库、向量模型、DeepSeek Key 和 Worker；没配 Key 会直接禁用润色并提示，空库会引导「先建风格 → 再建作品」。

| 检查配置 | 建风格 | 建作品 | 整章润色 |
|---|---|---|---|
| ![检查配置](web/assets/tutorial/step1-config.svg) | ![建风格](web/assets/tutorial/step2-style.svg) | ![建作品](web/assets/tutorial/step3-work.svg) | ![整章润色](web/assets/tutorial/step4-polish.svg) |

> 新手引导示意图随仓库上传，均为干净界面，不含个人作品、风格库和密钥。

## 功能特性

- **风格库**
  - 参考范文筛选、智能筛选、整本 TXT 导入三种建风格方式
  - 文风卡（风格说明书）：自动生成、手动编辑、修改冲突确认
  - 文段库：搜索、按来源/批次筛选、按时间/长度排序、统计总数/平均长度/来源分布、编辑、删除、批量勾选删除
  - 停用 / 恢复风格；导出 / 导入单个风格的 JSON（导入失败可重试）
  - 三种建风格方式配一句话说明，参数收进「高级」并给出推荐默认值；整本导入/智能筛选显示阶段与已处理数量，刷新或中断后可重新上传
- **作品与章节**
  - 新建作品、维护前文记忆
  - 已写正文可选「作为前文记忆」或「按章节保存（按“第X章”等标题自动切分）」
  - 已保存章节支持搜索、查看、编辑正文、重命名、上移/下移调整顺序、删除、单章 TXT 导出、整本 TXT 导出；列表显示字数和保存时间
  - **作品记忆**：从已保存章节自动整理人物、地点、人物关系、时间线和章节摘要；润色时自动注入【作品记忆】，本段提到的人名/地名优先保留，并检查明显的人名、称谓、地点前后矛盾；可在「作品记忆」页查看并补充/修正设定
  - **上下文串入检查**：逐段润色后做确定性检查，若输出包含上一段整句或长片段且当前段原文没有，会自动触发定向修复/重写，不再只靠提示词
  - **长章节保护**：超过 80 段会提示分批处理，支持停止/继续未完成段；单段超过 3 万字、整章超过 30 万字或 800 段会给出中文提示，避免一次请求过大
  - **后台任务持久化**：整本导入、智能筛选、创作助手待确认操作与润色任务状态落库；服务重启后显示「已中断，可重试」或自动恢复，不会一直转圈
- **整章润色**
  - 先分析段落并推荐风格，可批量设为统一风格、全部跳过/取消跳过、搜索段落
  - 支持多风格融合（整章页可按段调整权重）
  - 每段显示排队中 / 润色中 / 成功 / 失败 / 已跳过 / 未处理；结果支持「对比 / 只看结果 / 只看原文」、diff 高亮和字数变化，可直接修改
  - 结果页支持复制本段、重试本段、只看失败段、搜索和快速定位段落
  - 支持停止润色、继续润色未完成段、重试全部失败段
  - 整章原文、分析结果、润色结果自动存浏览器本地草稿，刷新/误关可恢复
  - 保存时可另存为新章节或覆盖已有章节；超过 80 段会提示分批处理
  - 「最近润色」页保存每次整章润色快照，可按作品筛选、查看、复制、导出和删除
- **单句试改与创作助手**
  - 单句试改支持主风格、可选参考作品前文、多风格融合，结果可对比原文、复制、再试一次并显示字数变化与 Token 用量
  - 创作助手支持多会话与本地历史持久化、等待进度与取消；发起整章/单段润色后可一键把结果放回页面查看
- **用量统计**
  - 设置页显示今日已用 Token、每日上限、今日剩余、单章上限
  - 整章、单句和助手润色显示本次输入 / 输出 / 合计 Token
  - 界面只显示 Token 数量，不显示金额
- **界面与设置**
  - 常用设置与高级设置分开，每项附大白话解释；支持「恢复默认设置」、主题「跟随系统」
  - 整章同时润色段数可调（默认 3，最大 8；逐段衔接时固定为 1）
  - 设置页提供「查看诊断信息」（只读）：数据库、向量模型、Worker、磁盘、后台任务、今日用量与最近错误，不包含密钥和小说原文
  - 移动端适配作品抽屉、章节分栏、结果对比、文段库和创作助手；弹窗支持 Esc 关闭与焦点返回
- **日志与诊断**
  - 每个 API 请求带请求 ID（响应头 `X-Request-ID`），出错时返回请求编号
  - 日志统一脱敏：隐藏 API Key / 数据库密码，超长小说文本自动截断
  - 只读诊断命令 `python scripts/diagnose.py`（或 `docker compose exec api python scripts/diagnose.py`）

## 实验能力（默认关闭）

以下能力不在普通用户常用路径上，默认关闭；高级用户可在设置页「高级设置」或调用参数中按需开启，并自行承担额外成本与风险：

- **润色后再检查一遍（`style_review`）**：初稿完成后再按文风卡 7 个维度打分，只对最弱的 2 项做最小修订。每段多调用一次模型（实测 24 段 Token 约增加 1.2 倍、费用约增加 1.2 倍）；代码层会拒收新增对白、占位词、改动系统面板或字数超过当前稿 1.15 倍的修订稿，降低「硬加戏/扩写」风险。适合对风格浓度要求高、愿意多花 Token 的段落。默认关闭。
- **多 Agent 编排（`multi_agent`）**：在单控制器之外增加风格审稿、连贯性审稿与总管汇总，仅用于对比实验，普通页面不提供开关。实测 8 段 Token 约 3.1 倍、费用约 4.2 倍，24 段 Token 约 2.7 倍、费用约 3.2 倍，且可能引入人称/凭空台词等副作用，**不建议日常使用**。如后续继续调优，应先补齐人称一致、新增台词拦截并重新做 24 段对照。

> 段落风格推荐分类器只用于「分析段落」时给出建议风格，不参与最终润色决策，润色阶段不会每段再调用分类器。
- **本地安全边界**
  - API 默认只监听 `127.0.0.1`
  - `/api/*` 与 `/api/web/*` 只允许本机 Host 访问
  - `/api/v1/*` 使用 API Key 鉴权，供脚本或高级用户调用

## 快速开始

### 方式一：一键部署（推荐，Windows / macOS / Linux 通用）

先安装并启动 Docker Desktop（Windows / macOS）或 Docker Engine（Linux），然后在项目根目录执行：

```bash
python scripts/quickstart.py
```

脚本会自动完成：

1. 检查 Docker 是否可用、8000 / 5433 端口是否被占用；
2. 没有 `.env` 时从 `.env.example` 生成，并自动写入随机数据库密码和随机 API Key；
3. 提示输入 DeepSeek Key（可回车跳过，但之后不能润色）；
4. 执行 `docker compose up -d --build`；
5. 等待 `/api/health` 就绪，并打印访问地址与 API Key。

启动完成后手动打开 <http://127.0.0.1:8000>。脚本**不会自动打开浏览器**；想自动打开可运行：

```bash
python scripts/quickstart.py --open
```

> 首次启动会下载 Python 依赖、可能拉取 Docker 镜像，并在首次运行时下载 BGE 向量模型；具体耗时取决于网络，终端停在下载步骤时请耐心等待（可另开终端执行 `docker compose build --progress plain` 查看构建进度）。已有缓存会自动离线加载。完全离线环境请在 `.env` 设置 `NOVEL_HF_OFFLINE=1` 并确保模型已缓存。

### 方式二：手动 Docker Compose

1. 复制环境变量模板并填写必填项：

   ```bash
   cp .env.example .env
   ```

   Windows 可用 `copy .env.example .env`。至少填写 `DEEPSEEK_API_KEY`、`NOVEL_DB_PASSWORD`；`AGENT_API_KEYS` 不填时 `/api/v1/*` 仅本机可用，远程调用或生产环境请填写随机 Key（`quickstart.py` 会自动生成）。

2. 构建并启动：

   ```bash
   docker compose up -d --build
   ```

   > 首次构建需要下载依赖和镜像，终端可能长时间停在某一步，这通常是正在下载；想看更详细的进度可改用 `docker compose build --progress plain` 再执行 `docker compose up -d`。

3. 检查服务：

   ```bash
   curl http://127.0.0.1:8000/api/health
   ```

   返回 `{"status":"ok", ...}` 即可。`/api/health` 的 `components` 会分别说明数据库、向量模型、DeepSeek Key、Worker 是否正常。

### 首次使用

1. 打开 <http://127.0.0.1:8000>，点右上角状态标签确认配置正常；
2. 按首页引导先建一个风格，再建一部作品；
3. 在「作品润色」粘贴整章正文，执行段落分析，确认风格后开始润色；
4. 检查润色结果，可逐段修改，确认后保存到作品；
5. 在「已保存章节」查看、编辑、导出整本 TXT。

全新环境没有内置风格库，这是正常的：请用你自己的参考范文或公版作品建风格，也可以导入已有的风格 JSON。

## 使用流程

### 建风格

进入「风格库」→「新建风格」，可以：

- 上传参考范文 TXT，筛选出风格相似的片段后勾选入库；
- 上传整本 TXT，自动切分并筛选；
- 手动添加文段。

至少建 2 个风格、每个风格 2 条以上语料后，可以在风格详情页生成或更新文风卡。

### 建作品与保存章节

进入「作品润色」→「新建作品」：

- 只填作品名即可创建；
- 上传已写正文时，可选「作为前文记忆（默认，不显示为章节）」或「按章节保存（自动按标题切分）」；
- 整章润色完成后点「确认并保存到作品」，可以另存为新章节，也可以覆盖已有章节。

### 导出与备份

- 作品整本 TXT：作品润色 →「已保存章节」→「导出整本 TXT」
- 单章 TXT：章节详情 →「导出」
- 风格 JSON：风格详情 →「导出 JSON」；之后可在其他电脑通过「导入 JSON」恢复
- 全量备份：运行 `python scripts/backup.py`，详见下一节

## 在线演示版部署

演示版与本地版共用代码，通过 `DEMO_MODE=1` 切换；使用独立的 `docker-compose.demo.yml`、`.env.demo`、数据库卷和端口。

### 演示版能力与限制

- 访客在页面填写自己的 DeepSeek Key，只存在浏览器 `sessionStorage`，随请求头 `X-DeepSeek-Key` 发送；后端只用不存、不写日志、不写数据库。
- 只开放 `/api/health`、`/api/demo/config`、`/api/demo/polish` 和演示页面静态资源；其余接口返回 403/404。
- 默认限额：每 IP 每日 20 次、单次最多 500 字 / 10 段、并发 2；可通过环境变量调整。
- 内置公版演示风格：《三国演义》《西游记》、鲁迅、萧红，共 48 条文段 + 4 张文风卡，以及只读演示作品《渡口》。
- 可选访问码 `DEMO_ACCESS_CODE`；页面带 `noindex,nofollow`，`robots.txt` 禁止抓取。
- 演示地址只放在简历等场景，不公开推广；安全边界依靠受限接口、只读数据和限额，而不是隐藏地址。

### 部署步骤

1. 复制配置模板并修改数据库密码（可选设置访问码）：

   ```bash
   cp .env.demo.example .env.demo
   ```

2. 构建并启动演示栈（默认只监听宿主机 `127.0.0.1:8001`）：

   ```bash
   docker compose --env-file .env.demo -f docker-compose.demo.yml up -d --build
   ```

3. 在本机验证：

   ```bash
   curl http://127.0.0.1:8001/api/health
   curl http://127.0.0.1:8001/api/demo/config
   ```

   `/api/health` 返回 `"demo_mode": true`、`"style_count": 4` 即正常。

4. 用 Nginx / Caddy 反向代理并配置 HTTPS，例如 Nginx：

   ```nginx
   server {
       listen 443 ssl http2;
       server_name demo.example.com;
       ssl_certificate     /etc/letsencrypt/live/demo.example.com/fullchain.pem;
       ssl_certificate_key /etc/letsencrypt/live/demo.example.com/privkey.pem;

       location / {
           proxy_pass http://127.0.0.1:8001;
           proxy_set_header Host $host;
           proxy_set_header X-Real-IP $remote_addr;
           proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
           proxy_set_header X-Forwarded-Proto $scheme;
       }
   }
   ```

   反向代理设置 `X-Forwarded-For` 时，在 `.env.demo` 里把 `DEMO_TRUST_PROXY=1`，限额才能按真实访客 IP 计算。

5. 把 HTTPS 地址填到 README 顶部的「在线演示」位置。

更详细的部署与排查说明见 [docs/DEPLOY_DEMO.md](docs/DEPLOY_DEMO.md)。

### 演示录屏 / GIF

- 上方 GIF 由干净新手引导图与在线演示页实拍组成，覆盖「建风格 → 建作品 → 整章润色 → 保存导出 → 演示结果」。
- 如需 2 分钟真人录屏版，可按 [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) 的镜头清单，用干净数据录制后替换 `docs/screenshots/` 中的文件。

## 备份与恢复

### 一键备份

```bash
python scripts/backup.py
```

脚本会把以下内容打包到 `backup/novel-polisher-backup-YYYYMMDD-HHMMSS.zip`：

- `db/novel_polisher.sql`：PostgreSQL 数据库导出（包含作品、章节、风格库、文风卡、任务和用量记录）
- `data/`：本地数据目录
- `core_assets/`：本地模型与风格资源目录
- `manifest.json`：备份清单

> 备份包**不包含 `.env`**（里面有密钥）。换电脑恢复时请自己另外保留 `.env` 或重新填写。
>
> 备份失败时脚本会给出中文原因；常见原因是数据库容器 `db` 没有运行，先执行 `docker compose up -d db` 或 `python scripts/quickstart.py` 再备份。

### 恢复步骤

1. 停止 API 和 Worker，避免恢复时还在写入：

   ```bash
   docker compose stop api worker
   ```

2. 解压备份包到临时目录，例如 `restore_tmp/`。

3. 恢复数据库（数据库容器需处于运行状态）：

   Linux / macOS：

   ```bash
   docker compose exec -T db psql -U postgres -d novel_polisher < restore_tmp/db/novel_polisher.sql
   ```

   Windows PowerShell：

   ```powershell
   cmd /c "docker compose exec -T db psql -U postgres -d novel_polisher < restore_tmp\db\novel_polisher.sql"
   ```

4. 把 `restore_tmp/data/` 和 `restore_tmp/core_assets/` 里的内容复制回项目根目录对应的 `data/`、`core_assets/`。

5. 重新启动：

   ```bash
   docker compose up -d api worker
   ```

6. 打开 <http://127.0.0.1:8000>，确认作品、章节和风格库都在。

如果数据库用户名或库名改过，请把上面的 `-U postgres -d novel_polisher` 换成 `.env` 里的 `NOVEL_DB_USER` / `NOVEL_DB_NAME`。

### 数据库与 schema 版本

- **唯一权威数据源**：Docker Compose 里的 PostgreSQL 容器（卷 `pgdata`，本机映射 `127.0.0.1:5433`）。本机不再需要另装 PostgreSQL；旧的本机 5432 数据库可以停用或卸载，不会影响本项目。
- **schema 版本**：`schema_meta` 表记录 `schema_version`（当前为 `2`），可用 `python scripts/diagnose.py` 查看。
- **迁移方式**：不需要手工执行 SQL。API / Worker / 本地脚本启动时都会调用 `database.py` 里的 `_ensure_schema()`，用 `CREATE TABLE IF NOT EXISTS` / `ADD COLUMN IF NOT EXISTS` 自动补齐新表和新列；升级代码后重启容器即可。
- **版本变化**：
  - v1：风格库、作品章节、前文记忆、文风卡、任务队列、用量与润色历史等基础表。
  - v2（2026-12-28）：新增 `work_memory_profiles`（作品结构化记忆）、`background_jobs`（后台任务持久化）、`assistant_pending` / `assistant_polish_jobs`（创作助手待确认操作与润色任务恢复）、`schema_meta`（schema 版本标记）。
- **备份恢复验证**：`scripts/backup.py` 生成备份后，可把 `db/novel_polisher.sql` 导入一个临时库（如 `restore_test`）比对作品/章节/风格/任务数量，确认无误后删除临时库；不要直接在正在使用的库上反复导入测试数据。

## 配置说明

配置写在项目根目录的 `.env`（本地版）或 `.env.demo`（演示版），模板见 `.env.example` / `.env.demo.example`。

| 变量 | 说明 | 默认 |
|---|---|---|
| `DEEPSEEK_API_KEY` | 本地版 DeepSeek API Key；留空可启动浏览，但不能润色 | 空 |
| `NOVEL_DB_PASSWORD` | 数据库密码（`quickstart.py` 会自动生成随机值） | 必填 |
| `NOVEL_DB_HOST` / `NOVEL_DB_PORT` | 数据库地址 / 端口；本地脚本和测试默认连 Docker 映射的 `127.0.0.1:5433`，容器内由 compose 覆盖为 `db:5432` | `127.0.0.1` / `5433` |
| `NOVEL_DB_USER` / `NOVEL_DB_NAME` | 数据库用户 / 库名 | `postgres` / `novel_polisher` |
| `AGENT_API_KEYS` | `/api/v1/*` 的 API Key，格式 `key:user` 或 `key`，逗号分隔；留空时仅本机免 Key，占位符会被视为未配置 | 空 |
| `AGENT_REQUIRE_AUTH` | 为 `1` 时未配置 API Key 一律拒绝；容器默认开启 | 容器 `1` |
| `AGENT_DAILY_TOKEN_CAP` | 每个用户每日 Token 上限；`0` 表示不限 | `0` |
| `AGENT_GLOBAL_DAILY_TOKEN_CAP` | 全局限每日 Token 上限；`0` 表示不限 | `0` |
| `AGENT_CHAPTER_TOKEN_CAP` | 单章 Token 上限，用于整章开始前提醒 | `400000` |
| `AGENT_DAILY_COST_CAP_USD` / `AGENT_GLOBAL_DAILY_COST_CAP_USD` | 每日成本上限（美元）；`0` 表示不限 | `0` |
| `DEEPSEEK_INPUT_PRICE_PER_M` 等 | 成本估算单价（美元 / 百万 Token）；只用于后台记录，界面不算钱 | `0` |
| `HF_ENDPOINT` | Hugging Face 模型下载镜像 | `https://hf-mirror.com` |
| `NOVEL_HF_OFFLINE` | `1` 强制离线；`0` 允许联网；留空自动判断 | 空 |
| `AGENT_INLINE_WORKER` | `1` 在 API 进程内起后台 Worker；独立 Worker 部署设为 `0` | 本地 `1` / 容器 `0` |
| `AGENT_WORKER_CONCURRENCY` | 单个 Worker 同时处理任务数 | `3` |
| `AGENT_LEASE_SECONDS` | 任务租约秒数，Worker 崩溃后超时自动重新入队 | `180` |
| `AGENT_RATE_LIMIT_PER_MINUTE` | 每分钟最多创建任务数；`0` 表示不限 | `30` |
| `HOST` / `PORT` | `scripts/launch.py` 本机直接启动时的监听地址 / 端口 | `127.0.0.1` / `8000` |
| `DEMO_MODE` | 演示模式开关，`1` 开启 | 本地版不设置 |
| `DEMO_DAILY_LIMIT` / `DEMO_MAX_CHARS` / `DEMO_MAX_PARAGRAPHS` / `DEMO_CONCURRENCY` | 演示版每 IP 每日次数 / 单次字数 / 段数 / 并发 | `20` / `500` / `10` / `2` |
| `DEMO_ACCESS_CODE` | 演示访问码；留空表示不开启 | 空 |
| `DEMO_TRUST_PROXY` | 由反向代理转发并信任 `X-Forwarded-For` 时设为 `1` | `0` |
| `DEMO_PORT` | 演示版映射到宿主机的端口（只绑定 `127.0.0.1`） | `8001` |

> 单价项默认是 `0`，所以默认不会估算金额；界面和用量接口只展示 Token 数量。需要后台成本统计时，按 DeepSeek 官网当前价格填写 `DEEPSEEK_*_PRICE_PER_M`。

## 接口概览

本地版启动后可在本机打开 <http://127.0.0.1:8000/docs> 查看自动生成的接口文档。

- `GET /api/health`：健康检查与配置诊断（服务 / 数据库 / 向量模型 / DeepSeek Key / Worker；演示模式返回 `demo_mode: true`）
- `GET /api/diagnostics`：只读诊断（数据库 / 模型 / Worker / 磁盘 / 后台任务 / 最近错误，已脱敏；仅本机）
- `/api/memory/*`：作品、前文记忆、已保存章节、整本导出；`/api/memory/profile` 查看/修正作品结构化记忆
- `/api/library/*`：风格库、文段、文风卡、风格 JSON 导出导入
- `/api/usage/*`：今日 Token 用量与整章额度检查
- `/api/web/*`：页面自用润色接口（只允许本机访问）
- `/api/v1/*`：脚本 / 高级接口，需要 `Authorization: Bearer <key>` 或 `X-API-Key`
- `/api/demo/config`：演示模式配置、公版风格、只读演示作品、限额（仅演示模式）
- `/api/demo/polish`：演示模式小段润色，Key 从 `X-DeepSeek-Key` 读取，不保存结果（仅演示模式）

管理接口和 `/api/web/*` 只允许 Host 为 `localhost` / `127.0.0.1` 的请求，非本机请求返回 403；`/api/v1/*` 保留独立 API Key 鉴权。演示模式下只放行 `/api/health` 和 `/api/demo/*`，其余接口返回 403，`/docs`、`/openapi.json`、调试页和旧版前端返回 404。

## 目录结构

```text
.
├── app.py                     # FastAPI 主应用、访问边界与页面/管理接口
├── demo.py                    # 演示模式开关、限额、公版演示数据与受限润色
├── api/                       # /api/v1、/api/web 与 /api/demo 路由
├── agent/                     # 运行状态、运行时、Worker、创作助手
├── db/                        # 任务队列、事件、审批、限流仓储
├── engine.py                  # DeepSeek 调用、检索、润色与风格卡
├── database.py                # PostgreSQL 表与读写函数（含 schema 版本与后台任务表）
├── models.py                  # 多视角 Stacking 分类器与结构特征
├── train_ensemble.py          # 集成分类器训练脚本（设置页重训时调用）
├── novel_import.py            # 整本小说导入与清洗任务
├── library_agent.py           # 风格库智能筛选任务
├── style_card_store.py        # 文风卡存储与冲突处理
├── retrieval_utils.py         # 检索融合与片段裁剪工具
├── work_memory.py             # 作品结构化记忆：人物/地点/关系/时间线/摘要与矛盾检查
├── context_guard.py           # 上下文串入确定性检查
├── diagnostics.py             # 只读诊断（数据库/模型/Worker/磁盘/最近错误）
├── logging_utils.py           # 日志脱敏与请求 ID 工具
├── library_manager.py         # 文段清洗、切分、编码、画像
├── style_retrieval.py         # 风格检索与路由
├── quality_gate.py            # 润色质量门禁
├── config.py                  # 环境变量与额度配置
├── scripts/
│   ├── quickstart.py          # 一键部署（检查 Docker、生成 .env、启动、健康检查）
│   ├── backup.py              # 一键备份数据库 + data + core_assets
│   ├── diagnose.py            # 只读诊断命令
│   ├── import_style_novel.py  # 手动导入整本参考范文到指定风格
│   └── launch.py              # 本机直接启动 API + Worker（开发用）
├── eval/                      # 作者离线评测脚本与指标（依赖本地评测文本/风格库，普通部署不需要运行）
├── web/                       # 原生前端（index.html / app.js / styles.css）
│   ├── demo.html / demo.js / demo.css  # 在线演示页面
│   └── assets/tutorial/       # 新手教程示意图
├── docs/
│   ├── DEPLOY_DEMO.md         # 在线演示版部署与排查
│   ├── DEMO_SCRIPT.md         # 2 分钟演示视频镜头清单
│   └── screenshots/           # 干净界面截图
├── tests/                     # pytest 测试
├── core_assets/               # 本地模型与风格资源（内容不入库）
├── data/                      # 本地数据目录（内容不入库）
├── backup/                    # 本地备份目录（不入库）
├── docker-compose.yml         # 本地完整版
├── docker-compose.demo.yml    # 在线演示版（独立数据库卷与端口）
├── Dockerfile
├── .env.example
├── .env.demo.example
└── .github/workflows/ci.yml
```

## 开发与测试

### 本机直接运行（开发用）

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux
pip install -r requirements-dev.txt
```

本项目只使用 Docker 里的 PostgreSQL（`docker compose up -d db`，映射到本机 `127.0.0.1:5433`），不再需要本机安装 PostgreSQL。准备好 `.env` 并启动数据库容器后：

```bash
python scripts/launch.py
```

### 检查与测试

```bash
ruff check .
pytest -q tests
node --check web/app.js
node --check web/demo.js
```

GitHub Actions 配置在 `.github/workflows/ci.yml`，会启动 `pgvector/pgvector:pg16` 服务容器，然后运行 ruff、前端 JS 语法检查和 pytest。

## 隐私与安全说明

- **原文会发送给 DeepSeek**：润色时你的小说原文、前文记忆片段和风格参考片段会发送给 DeepSeek 接口用于改写；请勿在未确认数据合规的情况下处理敏感内容。
- **数据保存在本机**：风格库、作品章节、记忆片段、润色历史与用量记录保存在本机 PostgreSQL（Docker 卷 `pgdata`）；未保存的整章草稿保存在浏览器本地。
- **默认只监听本机**：`docker-compose.yml` 将 API 绑定到 `127.0.0.1:8000`，数据库绑定到 `127.0.0.1:5433`，局域网其他机器无法直接访问。
- **管理接口仅本机可访问**：`/api/*` 与 `/api/web/*` 会校验 Host，必须是 `localhost` / `127.0.0.1`（或你在 `.env` 用 `NOVEL_LOCAL_HOSTS` 额外放行的本机域名），否则返回 403。
- **`/api/v1/*` 使用 API Key**：供脚本或高级用户调用，需携带 `Authorization: Bearer <key>` 或 `X-API-Key`；Key 来自 `.env` 的 `AGENT_API_KEYS`。
- **在线演示版隔离**：演示模式使用独立数据库卷、独立端口，不挂载本地 `data/`、`core_assets/`；访客 Key 只从请求头读取，仅用于本次调用，不落库、不写日志；管理接口、调试页和接口文档全部关闭。
- **不要直接暴露本地版公网**：本地完整版没有注册登录和多用户隔离。确需远程访问时，请自己在反向代理（Nginx / Caddy 等）上加鉴权和 HTTPS；公网展示请使用演示版。
- **不要提交密钥和个人数据**：`.env`、`.env.demo`、数据库卷、`backup/`、`data/`、`core_assets/`、小说原文和个人文档都已加入 `.gitignore`。

## 已知限制与后续计划

- 本地完整版定位为单人工具，不提供注册登录、多用户隔离和权限管理；演示版不提供账号系统和保存功能。
- 作品导出先支持 TXT；Word 等格式后续按需要添加。
- 演示版润色在 API 进程内完成，不提供整章批量；限额按单进程内存计数，部署时请保持 `--workers 1`。
- 本仓库暂未添加 `LICENSE` 文件；正式开源前请根据你的安排补充。
- 旧风格库数据和个人语料不会随仓库上传；新环境请自行建风格或导入风格 JSON。
- `eval/` 是作者离线评测脚本，默认读取本地评测文本和风格库（可用 `EVAL_STYLE` 等环境变量指定），别人克隆后需要自备评测集才能运行；普通部署和使用不需要运行这些脚本。
