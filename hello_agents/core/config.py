import os
from typing import Optional, Dict, Any

from pydantic import BaseModel, Field


class Config(BaseModel):
    default_model: str = "qwen3.7-plus"
    default_provider: str = "qwen"
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=None, gt=0)

    # 系统配置
    debug: bool = False
    log_level: str = "INFO"

    # 其余配置
    max_history_length: int = Field(default=100, ge=0)

    @classmethod
    def from_env(cls) -> "Config":
        """从环境变量创建配置"""
        return cls(
            debug=os.getenv("DEBUG", "false").lower() == "true",
            log_level=os.getenv("LOG_LEVEL", "INFO"),
            temperature=float(os.getenv("TEMPERATURE", "0.7")),
            max_tokens=int(os.getenv("MAX_TOKENS")) if os.getenv("MAX_TOKENS") else None,
        )

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return self.model_dump()
