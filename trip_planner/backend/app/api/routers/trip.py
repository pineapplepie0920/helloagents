"""旅行规划 API。"""

from concurrent.futures import ThreadPoolExecutor

from fastapi import APIRouter, HTTPException, status
from loguru import logger

from app.agents.trip_planner_agent import (
    TripPlanningConfigurationError,
    TripPlanningError,
    TripPlanningTimeoutError,
    get_trip_planner_agent,
)
from app.config import get_settings
from app.models.schemas import Attraction, TripPlan, TripPlanRequest
from app.services.unsplash_service import UnsplashService

settings = get_settings()

router = APIRouter(prefix="/trip", tags=["旅行规划"])
unsplash_service = UnsplashService(
    access_key=settings.unsplash_access_key,
    timeout=settings.unsplash_timeout,
)


def _fill_attraction_images(trip_plan: TripPlan) -> None:
    """并行补齐图片；图片服务不可用时不影响核心行程。"""
    if not unsplash_service.is_configured:
        return

    pending: list[tuple[Attraction, str]] = [
        (attraction, f"{attraction.name} {trip_plan.city}")
        for day in trip_plan.days
        for attraction in day.attractions
        if not attraction.image_url
    ]
    if not pending:
        return

    unique_queries = list(dict.fromkeys(query for _, query in pending))
    worker_count = min(settings.unsplash_max_workers, len(unique_queries))
    with ThreadPoolExecutor(max_workers=max(1, worker_count), thread_name_prefix="trip-image") as executor:
        urls = dict(zip(unique_queries, executor.map(unsplash_service.get_photo_url, unique_queries)))

    for attraction, query in pending:
        attraction.image_url = urls.get(query)


@router.post("/plan", response_model=TripPlan)
def create_trip_plan(request: TripPlanRequest) -> TripPlan:
    """生成旅行计划。

    使用普通同步路由，让 FastAPI 自动在线程池执行同步 LLM/MCP 调用，避免阻塞事件循环。
    """
    try:
        trip_plan = get_trip_planner_agent().plan_trip(request)
    except TripPlanningTimeoutError as exc:
        logger.warning("旅行规划超时: {}", exc)
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=str(exc),
        ) from exc
    except TripPlanningConfigurationError as exc:
        logger.error("旅行规划配置错误: {}", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except TripPlanningError as exc:
        logger.warning("旅行规划失败: {}", exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("旅行规划发生未预期错误")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="旅行规划服务暂时不可用，请稍后重试",
        ) from exc

    _fill_attraction_images(trip_plan)
    return trip_plan
