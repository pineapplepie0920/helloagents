from datetime import date
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


def _validate_iso_date(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("日期必须是 YYYY-MM-DD 字符串")
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError as exc:
        raise ValueError("日期格式必须为 YYYY-MM-DD") from exc


class Location(BaseModel):
    longitude: float = Field(..., ge=-180, le=180, description="经度")
    latitude: float = Field(..., ge=-90, le=90, description="纬度")

class Attraction(BaseModel):
    name: str = Field(..., min_length=1, max_length=100, description="景点名称")
    address: str = Field(default="", max_length=300, description="地址")
    location: Location = Field(..., description="经纬度坐标")
    rating: Optional[float] = Field(default=None, ge=0, le=5, description="评分")
    visit_duration: int = Field(default=120, ge=1, le=1440, description="游览时长（分钟）")
    description: str = Field(default="", max_length=1000, description="景点描述")
    category: Optional[str] = Field(default="景点", description="景点类别")
    image_url: Optional[str] = Field(default=None, description="图片URL")
    ticket_price: int = Field(default=0, ge=0, description="门票价格（元）")

class Meal(BaseModel):
    type: str = Field(..., description="餐饮类型：breakfast/lunch/dinner/snack")
    name: str = Field(..., description="餐饮名称")
    address: Optional[str] = Field(default=None, description="地址")
    location: Optional[Location] = Field(default=None, description="经纬度坐标")
    description: Optional[str] = Field(default=None, description="描述信息")
    estimated_cost: int = Field(default=0, ge=0, description="预估费用（元）")


class Hotel(BaseModel):
    name: str = Field(..., description="酒店名称")
    address: str = Field(default='', description="酒店地址")
    location: Optional[Location] = Field(default=None, description="经纬度坐标")
    price_range: str = Field(default='', description="价格范围")
    rating: Optional[float] = Field(default=None, ge=0, le=5, description="评分")
    distance: str = Field(default='', description="距离景点距离")
    type: str = Field(default='', description="酒店类型")
    estimated_cost: int = Field(default=0, ge=0, description="预估费用（元/晚）")

class Budget(BaseModel):
    total_attractions: int = Field(default=0, ge=0, description="景点门票总费用")
    total_hotels: int = Field(default=0, ge=0, description="酒店总费用")
    total_meals: int = Field(default=0, ge=0, description="餐饮总费用")
    total_transportation: int = Field(default=0, ge=0, description="交通总费用")
    total: int = Field(default=0, ge=0, description="总费用")

    @model_validator(mode="after")
    def fill_total_from_breakdown(self):
        subtotal = (
            self.total_attractions
            + self.total_hotels
            + self.total_meals
            + self.total_transportation
        )
        if self.total == 0 and subtotal:
            self.total = subtotal
        return self

class DayPlan(BaseModel):
    date: str = Field(..., description="日期")
    day_index: int = Field(..., ge=0, description="第几天（从0开始）")
    description: str = Field(default='', description="当天行程描述")
    transportation: str = Field(default="", description="交通方式")
    accommodation: str = Field(default="", description="住宿安排")
    attractions: List[Attraction] = Field(default_factory=list, description="景点列表")
    hotel: Optional[Hotel] = Field(default=None, description="酒店信息")
    meals: List[Meal] = Field(default_factory=list, description="餐饮安排")

    _normalize_date = field_validator("date", mode="before")(_validate_iso_date)

class WeatherInfo(BaseModel):
    date: str = Field(..., description="日期")
    day_weather: str = Field(..., description="白天天气")
    night_weather: str = Field(..., description="夜间天气")
    day_temp: int = Field(..., ge=-80, le=80, description="白天气温（摄氏度）")
    night_temp: int = Field(..., ge=-80, le=80, description="夜间气温（摄氏度）")
    wind_direction: str = Field(..., description="风向")
    wind_power: str = Field(..., description="风力")
    temperature: Optional[int] = Field(default=None, ge=-80, le=80)

    @field_validator('day_temp', 'night_temp', 'temperature', mode='before')
    @classmethod
    def parse_temperature(cls, v):
        """
        解析温度字符串
        :param v: 待解析的值
        :return: 解析结果
        """
        if v is None:
            return None
        if isinstance(v, str):
            v = v.replace('°C','').replace('℃','').strip()
            try:
                return int(v)
            except ValueError:
                raise ValueError("温度必须是数字")
        return v

    @model_validator(mode="after")
    def fill_average_temperature(self):
        if self.temperature is None:
            self.temperature = round((self.day_temp + self.night_temp) / 2)
        return self

    _normalize_date = field_validator("date", mode="before")(_validate_iso_date)

class TripPlan(BaseModel):
    city: str = Field(..., description="目的地城市")
    start_date: str = Field(..., description="开始日期")
    end_date: str = Field(..., description="结束日期")
    days: List[DayPlan] = Field(default_factory=list, description="每日行程")
    weather_info: List[WeatherInfo] = Field(default_factory=list, description="每日天气")
    overall_suggestions: str = Field(..., description="总体建议")
    budget: Optional[Budget] = Field(default=None, description="预算信息")

    _normalize_start_date = field_validator("start_date", mode="before")(_validate_iso_date)
    _normalize_end_date = field_validator("end_date", mode="before")(_validate_iso_date)

class TripPlanRequest(BaseModel):
    city: str = Field(..., min_length=1, max_length=80, description="目的地城市")
    preferences: str = Field(..., min_length=1, max_length=500, description="偏好")
    accommodation: str = Field(..., min_length=1, max_length=100, description="住宿类型")
    days: int = Field(..., ge=1, le=14, description="游玩天数")
    start_date: str = Field(..., description="开始日期")
    end_date: str = Field(..., description="结束日期")
    budget: Optional[Budget] = Field(default=None, description="预算信息")
    transportation: str = Field(..., min_length=1, max_length=100, description="交通方式")

    @field_validator("city", "preferences", "accommodation", "transportation")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("字段不能为空")
        return value

    _normalize_start_date = field_validator("start_date", mode="before")(_validate_iso_date)
    _normalize_end_date = field_validator("end_date", mode="before")(_validate_iso_date)

    @model_validator(mode="after")
    def validate_date_range(self):
        start = date.fromisoformat(self.start_date)
        end = date.fromisoformat(self.end_date)
        if end < start:
            raise ValueError("结束日期不能早于开始日期")
        actual_days = (end - start).days + 1
        if actual_days != self.days:
            raise ValueError(f"days 必须与日期范围一致，当前应为 {actual_days}")
        return self
