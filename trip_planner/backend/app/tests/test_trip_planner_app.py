import inspect
import json

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from app.agents.trip_planner_agent import (
    TripPlanParseError,
    TripPlannerAgent,
    TripPlanningTimeoutError,
)
from app.api.routers import trip as trip_router
from app.models.schemas import TripPlanRequest, WeatherInfo
from app.services.unsplash_service import UnsplashService


def make_request(days: int = 1) -> TripPlanRequest:
    return TripPlanRequest(
        city="杭州",
        preferences="人文历史",
        accommodation="舒适型",
        days=days,
        start_date="2026-08-01",
        end_date=f"2026-08-{days:02d}",
        transportation="公共交通",
    )


def make_plan_payload() -> dict:
    return {
        "city": "错误城市",
        "start_date": "2026-01-01",
        "end_date": "2026-01-01",
        "days": [
            {
                "date": "2026-01-01",
                "day_index": 9,
                "description": "西湖漫游",
                "transportation": "",
                "accommodation": "",
                "attractions": [
                    {
                        "name": "西湖",
                        "address": "杭州市西湖区",
                        "location": {"longitude": 120.15, "latitude": 30.25},
                        "visit_duration": 180,
                        "description": "湖滨漫步",
                    }
                ],
                "meals": [],
            }
        ],
        "weather_info": [
            {
                "date": "2026-01-01",
                "day_weather": "晴",
                "night_weather": "多云",
                "day_temp": "28℃",
                "night_temp": "20°C",
                "wind_direction": "东",
                "wind_power": "2",
            }
        ],
        "overall_suggestions": "注意防晒",
        "budget": {
            "total_attractions": 0,
            "total_hotels": 300,
            "total_meals": 150,
            "total_transportation": 50,
            "total": 0,
        },
    }


def test_request_rejects_inconsistent_date_range():
    with pytest.raises(ValidationError, match="days 必须与日期范围一致"):
        TripPlanRequest(
            city="杭州",
            preferences="人文",
            accommodation="舒适型",
            days=2,
            start_date="2026-08-01",
            end_date="2026-08-03",
            transportation="公共交通",
        )


def test_temperature_and_budget_are_normalized():
    payload = make_plan_payload()
    plan = TripPlannerAgent._parse_trip_plan(json.dumps(payload, ensure_ascii=False))
    assert plan.weather_info[0].day_temp == 28
    assert plan.weather_info[0].night_temp == 20
    assert plan.weather_info[0].temperature == 24
    assert plan.budget is not None
    assert plan.budget.total == 500


def test_fenced_json_is_parsed_and_request_fields_are_authoritative():
    response = "以下是计划：\n```json\n" + json.dumps(make_plan_payload(), ensure_ascii=False) + "\n```\n祝你愉快"
    plan = TripPlannerAgent._parse_trip_plan(response)
    normalized = TripPlannerAgent._normalize_plan(plan, make_request())
    assert normalized.city == "杭州"
    assert normalized.start_date == "2026-08-01"
    assert normalized.days[0].date == "2026-08-01"
    assert normalized.days[0].day_index == 0
    assert normalized.days[0].transportation == "公共交通"
    assert normalized.days[0].accommodation == "舒适型"


def test_invalid_model_output_has_a_safe_parse_error():
    with pytest.raises(TripPlanParseError, match="没有有效的 JSON"):
        TripPlannerAgent._parse_trip_plan("不是 JSON")


def test_weather_info_rejects_non_numeric_temperature():
    with pytest.raises(ValidationError, match="温度必须是数字"):
        WeatherInfo(
            date="2026-08-01",
            day_weather="晴",
            night_weather="晴",
            day_temp="炎热",
            night_temp="20",
            wind_direction="东",
            wind_power="2",
        )


def test_unsplash_without_key_never_sends_a_request(monkeypatch):
    service = UnsplashService("")
    monkeypatch.setattr(
        "app.services.unsplash_service.requests.get",
        lambda *args, **kwargs: pytest.fail("不应访问网络"),
    )
    assert service.search_photos("西湖") == []
    assert service.get_photo_url("西湖") is None


def test_image_enrichment_deduplicates_queries(monkeypatch):
    payload = make_plan_payload()
    payload["days"][0]["attractions"].append(payload["days"][0]["attractions"][0].copy())
    plan = TripPlannerAgent._parse_trip_plan(json.dumps(payload, ensure_ascii=False))

    class FakeUnsplash:
        is_configured = True

        def __init__(self):
            self.calls = []

        def get_photo_url(self, query):
            self.calls.append(query)
            return "https://images.example/photo.jpg"

    fake = FakeUnsplash()
    monkeypatch.setattr(trip_router, "unsplash_service", fake)
    trip_router._fill_attraction_images(plan)
    assert fake.calls == ["西湖 错误城市"]
    assert all(
        attraction.image_url == "https://images.example/photo.jpg"
        for attraction in plan.days[0].attractions
    )


def test_trip_route_is_sync_so_fastapi_can_offload_it():
    assert not inspect.iscoroutinefunction(trip_router.create_trip_plan)


def test_trip_route_returns_gateway_timeout_for_llm_timeout(monkeypatch):
    class TimeoutPlanner:
        @staticmethod
        def plan_trip(request):
            raise TripPlanningTimeoutError("模型生成行程超时，请稍后重试")

    monkeypatch.setattr(trip_router, "get_trip_planner_agent", lambda: TimeoutPlanner())

    with pytest.raises(HTTPException) as exc_info:
        trip_router.create_trip_plan(make_request())

    assert exc_info.value.status_code == 504
    assert exc_info.value.detail == "模型生成行程超时，请稍后重试"
