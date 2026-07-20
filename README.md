# HelloAgents 应用集合

仓库采用“共享框架 + 独立应用”的目录结构，便于多个 Agent 应用复用根目录下的
`hello_agents`：

```text
.
├── hello_agents/              # 共享 Agent 框架
├── trip_planner/
│   ├── backend/               # FastAPI 后端
│   └── frontend/              # Vue 3 前端
├── demo/                      # HelloAgents 示例
└── deploy/                    # Trip Planner 部署配置
```

后续可以在根目录新增与 `trip_planner` 并列的 `deep_research`，并直接导入共享的
`hello_agents` 包。

Trip Planner 后端通过 HelloAgents、LLM 与高德 MCP 检索真实景点、天气和酒店，
再生成结构化逐日行程；前端负责需求收集、地图路线展示和 PDF 导出。

## 1. 配置并启动后端

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r trip_planner/backend/requirements.txt
cp trip_planner/backend/.env.example trip_planner/backend/.env
```

填写 `trip_planner/backend/.env` 中的 `AMAP_API_KEY` 和 LLM 配置，然后从仓库根目录启动：

```bash
PYTHONPATH=.:trip_planner/backend \
  uvicorn app.api.main:app --reload --host 0.0.0.0 --port 8000
```

健康检查：`http://127.0.0.1:8000/api/health`，接口文档：
`http://127.0.0.1:8000/docs`。

## 2. 配置并启动前端

另开终端执行：

```bash
cd trip_planner/frontend
npm install
cp .env.example .env
npm run dev
```

前端地图需要在 `trip_planner/frontend/.env` 中配置高德 Web 端（JS API）Key 和安全密钥。
打开 `http://localhost:5173` 即可使用。

## 3. 验证

```bash
python -m pytest -q
cd trip_planner/frontend && npm run build
```

后端的 `AMAP_API_KEY` 是 Web 服务 Key；前端的 `VITE_AMAP_KEY` 是 Web 端
（JS API）Key，两者应在高德开放平台分别创建。
