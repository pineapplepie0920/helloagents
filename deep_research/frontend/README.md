# Deep Research Frontend

Vue 3 + TypeScript research workspace for the Deep Research backend.

## Local development

1. Start the backend from the repository root:

   ```bash
   .venv/bin/python -m deep_research.backend.src.main
   ```

2. Start the frontend:

   ```bash
   cd deep_research/frontend
   npm install
   npm run dev
   ```

Vite proxies `/api` to `http://127.0.0.1:8000`. For a separately hosted API,
copy `.env.example` to `.env.local` and set `VITE_API_BASE_URL`.

## Production build

```bash
npm run build
```
