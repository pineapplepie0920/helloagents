# 寻迹前端

基于 Vue 3、TypeScript、Vite、Ant Design Vue 的智能旅行规划前端。

## 本地启动

1. 复制 `.env.example` 为 `.env`。
2. 在 `.env` 中填写高德地图 Web 端（JS API）的 Key 和安全密钥。
3. 确保后端运行在 `http://127.0.0.1:8000`，或修改 `VITE_API_PROXY_TARGET`。
4. 执行：

```bash
npm install
npm run dev
```

默认访问地址为 `http://localhost:5173`。

## 环境变量

| 变量 | 用途 |
| --- | --- |
| `VITE_API_BASE_URL` | 后端 API 基础地址；本地开发可留空 |
| `VITE_API_PROXY_TARGET` | Vite 开发代理目标，默认 `http://127.0.0.1:8000` |
| `VITE_AMAP_KEY` | 高德地图 Web 端（JS API）Key |
| `VITE_AMAP_SECURITY_JS_CODE` | 高德地图 JS API 安全密钥 |

结果页数据保存在 `sessionStorage` 中，刷新结果页不会丢失；关闭浏览器会话后会自动清除。
