from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routers import trip
from app.config import get_settings

settings = get_settings()

# 创建FastAPI应用
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="基于HelloAgents框架的智能旅行规划助手API",
    docs_url="/docs",
    redoc_url="/redoc"
)

# 配置CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.get_cors_origins_list(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
app.include_router(trip.router, prefix="/api")


@app.get("/api/health", tags=["系统"])
def health_check():
    """轻量健康检查，不主动连接外部服务。"""
    return {
        "status": "ok",
        "version": settings.app_version,
        "services": {
            "amap_configured": bool(settings.amap_api_key),
            "unsplash_configured": bool(settings.unsplash_access_key),
        },
    }
