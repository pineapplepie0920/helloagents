# HelloAgents 应用集合

本仓库采用“共享 Agent 框架 + 独立应用”的结构：根目录下的
`hello_agents` 提供 Agent、LLM、工具、记忆与协议能力，`trip_planner`
和 `deep_research` 在此基础上分别实现旅行规划与深度研究应用。

## 应用概览

| 应用 | 后端 | 前端 | 主要能力 |
| --- | --- | --- | --- |
| Trip Planner | FastAPI、HelloAgents、高德 MCP | Vue 3、TypeScript、Ant Design Vue | 景点、天气、酒店检索，逐日行程生成，地图路线与 PDF 导出 |
| Deep Research | FastAPI、HelloAgents、SSE | Vue 3、TypeScript | 子任务规划与执行、实时进度日志、来源整理、Markdown 最终报告 |

Deep Research 完成一次研究后，页面会展示：

- **任务列表**：所有研究子任务及其当前状态、总结和来源。
- **进度日志**：规划、搜索、总结、笔记和报告生成等操作记录。
- **最终报告**：结构化 Markdown 报告，包含子任务总结与来源引用。

## 目录结构

```text
.
├── hello_agents/                    # 共享 Agent 框架
├── trip_planner/
│   ├── backend/                     # Trip Planner FastAPI 后端
│   └── frontend/                    # Trip Planner Vue 3 前端
├── deep_research/
│   ├── backend/                     # Deep Research FastAPI 后端与测试
│   └── frontend/                    # Deep Research Vue 3 前端
├── demo/                            # HelloAgents 使用示例
├── deploy/                          # Nginx 与 systemd 部署模板
└── pytest.ini                       # 后端测试配置
```

## 环境要求

- Python 3.10 或更高版本
- Node.js 20.19 或更高版本
- npm
- 一个 OpenAI 兼容的模型服务
- Trip Planner：高德 Web 服务 Key
- Deep Research：Tavily 或 SerpApi Key，至少配置一种搜索服务

以下命令默认从仓库根目录执行。

## Trip Planner

### 启动后端

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r trip_planner/backend/requirements.txt
cp trip_planner/backend/.env.example trip_planner/backend/.env
```

编辑 `trip_planner/backend/.env`：

- 填写 `AMAP_API_KEY`。
- 填写 `LLM_API_KEY`、`LLM_BASE_URL` 和 `LLM_MODEL_ID`。
- `UNSPLASH_ACCESS_KEY` 可选；未配置时仍可生成行程，但不会自动补充图片。

启动服务：

```bash
PYTHONPATH=.:trip_planner/backend \
  uvicorn app.api.main:app --reload --host 127.0.0.1 --port 8000
```

- 健康检查：`http://127.0.0.1:8000/api/health`
- API 文档：`http://127.0.0.1:8000/docs`
- 行程接口：`POST http://127.0.0.1:8000/api/trip/plan`

### 启动前端

```bash
cd trip_planner/frontend
npm install
cp .env.example .env
npm run dev
```

在 `trip_planner/frontend/.env` 中填写：

- `VITE_AMAP_KEY`：高德 Web 端（JS API）Key。
- `VITE_AMAP_SECURITY_JS_CODE`：高德 JS API 安全密钥。
- `VITE_API_PROXY_TARGET`：可选，默认代理到本地 `8000` 端口。

开发页面默认位于 `http://localhost:5173`。

> 后端的 `AMAP_API_KEY` 是 Web 服务 Key，前端的 `VITE_AMAP_KEY`
> 是 Web 端（JS API）Key，需要在高德开放平台分别创建。

## Deep Research

### 启动后端

可以复用根目录的虚拟环境：

```bash
source .venv/bin/activate
pip install -r deep_research/backend/requirements.txt
cp deep_research/backend/.env.example deep_research/backend/.env
```

编辑 `deep_research/backend/.env`：

- 填写 `LLM_API_KEY`、`LLM_BASE_URL` 和 `LLM_MODEL_ID`。
- 填写 `TAVILY_API_KEY` 或 `SERPAPI_API_KEY`。
- `SEARCH_API=hybrid` 会组合已配置的搜索服务。
- `MAX_WEB_RESEARCH_LOOPS` 控制最多生成的研究子任务数。
- `ENABLE_NOTES=true` 时会把子任务笔记写入 `NOTES_WORKSPACE`。

启动服务：

```bash
python -m deep_research.backend.src.main
```

- 健康检查：`http://127.0.0.1:8000/healthz`
- 同步研究：`POST http://127.0.0.1:8000/research`
- 流式研究：`POST http://127.0.0.1:8000/research/stream`

流式接口使用 Server-Sent Events 推送任务创建、任务开始、研究操作、任务完成、
报告生成和流程结束等事件。

### 启动前端

```bash
cd deep_research/frontend
npm install
npm run dev
```

开发环境会把 `/api` 代理到本地后端，并自动移除 `/api` 前缀。
如果前后端分别部署，可复制 `.env.example` 为 `.env.local`，并通过
`VITE_API_BASE_URL` 指定 API 地址。

开发页面默认位于 `http://localhost:5173`。

## 验证

运行全部 Python 测试：

```bash
source .venv/bin/activate
python -m pytest -q
```

构建两个前端：

```bash
cd trip_planner/frontend
npm ci
npm run build

cd ../../deep_research/frontend
npm ci
npm run build
```

Deep Research 前端还可以单独执行类型检查：

```bash
cd deep_research/frontend
npm run type-check
```

## 部署

`deploy/` 中包含两个应用的 Nginx 和 systemd 模板：

- `helloagents-trip-planner.nginx`
- `helloagents-trip-planner.service`
- `helloagents-deep-research.nginx`
- `helloagents-deep-research.service`

仓库中只保存 `example.com` 域名和示例端口。部署时需要在服务器上替换域名、
证书路径、监听端口、程序目录和环境变量文件路径，并保证 Nginx 的
`proxy_pass` 端口与对应 systemd 服务的启动端口一致。

## 安全说明

- 不要提交 `.env`、API Key、密码、Token 或证书私钥。
- 只复制并提交 `.env.example`，真实配置保留在本机或服务器。
- 前端环境变量会进入浏览器构建产物，不能存放后端密钥。
- `node_modules`、`dist`、运行时缓存、研究笔记和生成报告均不应提交。
- 如果凭据曾进入 Git 历史，应先撤销或轮换凭据，再清理历史记录。
