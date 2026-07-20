"""HelloAgents统一LLM接口 - 基于OpenAI原生API"""

import os
import math
from typing import Literal, Optional, Iterator
from openai import APITimeoutError, OpenAI


# 支持的LLM提供商
SUPPORTED_PROVIDERS = Literal[
    "openai", "deepseek", "qwen", "modelscope",
    "kimi", "zhipu", "ollama", "vllm", "local", "auto"
]
PROVIDER_NAMES = {
    "openai", "deepseek", "qwen", "modelscope", "kimi", "zhipu",
    "ollama", "vllm", "local", "auto",
}


class LLMError(RuntimeError):
    """所有大模型调用异常的基类。"""


class LLMTimeoutError(LLMError):
    """大模型在配置的等待时间内没有完成响应。"""


class HelloAgentsLLM:
    """
    为HelloAgents定制的LLM客户端。
    它用于调用任何兼容OpenAI接口的服务，并默认使用流式响应。

    设计理念：
    - 参数优先，环境变量兜底
    - 流式响应为默认，提供更好的用户体验
    - 支持多种LLM提供商
    - 统一的调用接口
    """

    def __init__(
            self,
            model: Optional[str] = None,
            api_key: Optional[str] = None,
            base_url: Optional[str] = None,
            provider: Optional[SUPPORTED_PROVIDERS] = None,
            temperature: float = 0.7,
            max_tokens: Optional[int] = None,
            timeout: Optional[int] = None,
            max_retries: Optional[int] = None,
            streaming: Optional[bool] = None,
            enable_thinking: Optional[bool] = None,
            **kwargs
    ):
        """
        初始化客户端。优先使用传入参数，如果未提供，则从环境变量加载。
        支持自动检测provider或使用统一的LLM_*环境变量配置。

        Args:
            model: 模型名称，如果未提供则从环境变量LLM_MODEL_ID读取
            api_key: API密钥，如果未提供则从环境变量读取
            base_url: 服务地址，如果未提供则从环境变量LLM_BASE_URL读取
            provider: LLM提供商，如果未提供则自动检测
            temperature: 温度参数
            max_tokens: 最大token数
            timeout: 单次调用超时时间，从环境变量LLM_TIMEOUT读取，默认120秒
            max_retries: 失败后的最大重试次数，从环境变量LLM_MAX_RETRIES读取，默认1次
            streaming: invoke 是否在内部使用流式接收，从LLM_STREAMING读取，默认开启
            enable_thinking: 是否启用混合思考模型的思考模式；未设置时不发送该参数
        """
        # 优先使用传入参数，如果未提供，则从环境变量加载
        self.model = model or os.getenv("LLM_MODEL_ID")
        if isinstance(temperature, bool):
            raise ValueError("temperature 必须是 0 到 2 之间的有限数值")
        try:
            parsed_temperature = float(temperature)
        except (TypeError, ValueError) as exc:
            raise ValueError("temperature 必须是 0 到 2 之间的有限数值") from exc
        if not math.isfinite(parsed_temperature) or not 0.0 <= parsed_temperature <= 2.0:
            raise ValueError("temperature 必须是 0 到 2 之间的有限数值")
        if max_tokens is not None and (
                isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0
        ):
            raise ValueError("max_tokens 必须大于 0")
        self.temperature = parsed_temperature
        self.max_tokens = max_tokens
        raw_timeout = os.getenv("LLM_TIMEOUT", "120") if timeout is None else timeout
        if isinstance(raw_timeout, bool):
            raise ValueError("timeout 必须是大于 0 的整数")
        try:
            self.timeout = int(raw_timeout)
        except (TypeError, ValueError) as exc:
            raise ValueError("timeout 必须是大于 0 的整数") from exc
        if self.timeout <= 0:
            raise ValueError("timeout 必须大于 0")
        raw_max_retries = os.getenv("LLM_MAX_RETRIES", "1") if max_retries is None else max_retries
        if isinstance(raw_max_retries, bool):
            raise ValueError("max_retries 必须是大于或等于 0 的整数")
        try:
            self.max_retries = int(raw_max_retries)
        except (TypeError, ValueError) as exc:
            raise ValueError("max_retries 必须是大于或等于 0 的整数") from exc
        if self.max_retries < 0:
            raise ValueError("max_retries 必须大于或等于 0")
        self.streaming = self._resolve_bool_setting(
            streaming,
            env_name="LLM_STREAMING",
            default=True,
        )
        self.enable_thinking = self._resolve_bool_setting(
            enable_thinking,
            env_name="LLM_ENABLE_THINKING",
            default=None,
        )
        self.kwargs = kwargs

        # 自动检测provider或使用指定的provider
        if provider is not None and provider not in PROVIDER_NAMES:
            raise ValueError(f"不支持的 provider: {provider}")
        self.provider = provider or self._auto_detect_provider(api_key, base_url)

        # 根据provider确定API密钥和base_url
        self.api_key, self.base_url = self._resolve_credentials(api_key, base_url)

        # 验证必要参数
        if not self.model:
            self.model = self._get_default_model()
        if not all([self.api_key, self.base_url]):
            raise ValueError("API密钥和服务地址必须被提供或在.env文件中定义。")

        # 创建OpenAI客户端
        self._client = self._create_client()

    @staticmethod
    def _resolve_bool_setting(
            explicit: Optional[bool],
            *,
            env_name: str,
            default: Optional[bool],
    ) -> Optional[bool]:
        raw_value = os.getenv(env_name) if explicit is None else explicit
        if raw_value is None or raw_value == "":
            return default
        if isinstance(raw_value, bool):
            return raw_value
        normalized = str(raw_value).strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
        raise ValueError(f"{env_name} 必须是布尔值")

    def _auto_detect_provider(self, api_key: Optional[str], base_url: Optional[str]) -> str:
        """
        自动检测LLM提供商

        显式参数和统一配置优先于进程中可能无关的提供商密钥，避免
        把一个提供商的凭据误发到另一个调用方显式指定的服务地址。
        """
        if base_url:
            detected = self._detect_provider_from_base_url(base_url, api_key)
            # An explicitly supplied, unknown endpoint must not inherit an
            # unrelated provider-specific key from the process environment.
            # Keep it generic and only resolve explicit/LLM_* credentials.
            return detected or "auto"
        if api_key:
            detected = self._detect_provider_from_api_key(api_key)
            if detected:
                return detected

        configured = os.getenv("LLM_PROVIDER", "").strip().lower()
        if configured:
            if configured not in PROVIDER_NAMES:
                raise ValueError(f"不支持的 LLM_PROVIDER: {configured}")
            return configured

        general_base_url = os.getenv("LLM_BASE_URL")
        general_api_key = os.getenv("LLM_API_KEY")
        if general_base_url:
            detected = self._detect_provider_from_base_url(general_base_url, general_api_key)
            if detected:
                return detected

        if os.getenv("OPENAI_API_KEY"):
            return "openai"
        if os.getenv("DEEPSEEK_API_KEY"):
            return "deepseek"
        if os.getenv("DASHSCOPE_API_KEY"):
            return "qwen"
        if os.getenv("MODELSCOPE_API_KEY"):
            return "modelscope"
        if os.getenv("KIMI_API_KEY") or os.getenv("MOONSHOT_API_KEY"):
            return "kimi"
        if os.getenv("ZHIPU_API_KEY") or os.getenv("GLM_API_KEY"):
            return "zhipu"
        if os.getenv("OLLAMA_API_KEY") or os.getenv("OLLAMA_HOST"):
            return "ollama"
        if os.getenv("VLLM_API_KEY") or os.getenv("VLLM_HOST"):
            return "vllm"

        detected = self._detect_provider_from_api_key(general_api_key)
        if detected:
            return detected
        return "auto"

    @staticmethod
    def _detect_provider_from_api_key(api_key: Optional[str]) -> Optional[str]:
        if not api_key:
            return None
        key_lower = api_key.lower()
        if api_key.startswith("ms-"):
            return "modelscope"
        if key_lower in {"ollama", "vllm", "local"}:
            return key_lower
        if api_key.endswith(".") or "." in api_key[-20:]:
            return "zhipu"
        # Most sk-* formats are shared by several providers; the endpoint is
        # the only reliable discriminator, so keep the generic provider.
        return None

    @staticmethod
    def _detect_provider_from_base_url(
            base_url: str,
            api_key: Optional[str] = None,
    ) -> Optional[str]:
        value = base_url.lower()
        known_hosts = {
            "api.openai.com": "openai",
            "api.deepseek.com": "deepseek",
            "dashscope.aliyuncs.com": "qwen",
            "api-inference.modelscope.cn": "modelscope",
            "api.moonshot.cn": "kimi",
            "open.bigmodel.cn": "zhipu",
        }
        for host, provider in known_hosts.items():
            if host in value:
                return provider
        if "localhost" in value or "127.0.0.1" in value or "[::1]" in value:
            key_provider = HelloAgentsLLM._detect_provider_from_api_key(api_key)
            if ":11434" in value or "ollama" in value:
                return "ollama"
            if "vllm" in value or key_provider == "vllm":
                return "vllm"
            return key_provider or "local"
        if any(port in value for port in (":8080", ":7860", ":5000")):
            return "local"
        return None

    def _resolve_credentials(self, api_key: Optional[str], base_url: Optional[str]) -> tuple[str, str]:
        """根据provider解析API密钥和base_url"""
        if self.provider == "openai":
            resolved_api_key = api_key or os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY")
            resolved_base_url = base_url or os.getenv("LLM_BASE_URL") or "https://api.openai.com/v1"
            return resolved_api_key, resolved_base_url

        elif self.provider == "deepseek":
            resolved_api_key = api_key or os.getenv("DEEPSEEK_API_KEY") or os.getenv("LLM_API_KEY")
            resolved_base_url = base_url or os.getenv("LLM_BASE_URL") or "https://api.deepseek.com"
            return resolved_api_key, resolved_base_url

        elif self.provider == "qwen":
            resolved_api_key = api_key or os.getenv("DASHSCOPE_API_KEY") or os.getenv("LLM_API_KEY")
            resolved_base_url = base_url or os.getenv(
                "LLM_BASE_URL") or "https://dashscope.aliyuncs.com/compatible-mode/v1"
            return resolved_api_key, resolved_base_url

        elif self.provider == "modelscope":
            resolved_api_key = api_key or os.getenv("MODELSCOPE_API_KEY") or os.getenv("LLM_API_KEY")
            resolved_base_url = base_url or os.getenv("LLM_BASE_URL") or "https://api-inference.modelscope.cn/v1/"
            return resolved_api_key, resolved_base_url

        elif self.provider == "kimi":
            resolved_api_key = api_key or os.getenv("KIMI_API_KEY") or os.getenv("MOONSHOT_API_KEY") or os.getenv(
                "LLM_API_KEY")
            resolved_base_url = base_url or os.getenv("LLM_BASE_URL") or "https://api.moonshot.cn/v1"
            return resolved_api_key, resolved_base_url

        elif self.provider == "zhipu":
            resolved_api_key = api_key or os.getenv("ZHIPU_API_KEY") or os.getenv("GLM_API_KEY") or os.getenv(
                "LLM_API_KEY")
            resolved_base_url = base_url or os.getenv("LLM_BASE_URL") or "https://open.bigmodel.cn/api/paas/v4"
            return resolved_api_key, resolved_base_url

        elif self.provider == "ollama":
            resolved_api_key = api_key or os.getenv("OLLAMA_API_KEY") or os.getenv("LLM_API_KEY") or "ollama"
            resolved_base_url = base_url or os.getenv("OLLAMA_HOST") or os.getenv(
                "LLM_BASE_URL") or "http://localhost:11434/v1"
            return resolved_api_key, resolved_base_url

        elif self.provider == "vllm":
            resolved_api_key = api_key or os.getenv("VLLM_API_KEY") or os.getenv("LLM_API_KEY") or "vllm"
            resolved_base_url = base_url or os.getenv("VLLM_HOST") or os.getenv(
                "LLM_BASE_URL") or "http://localhost:8000/v1"
            return resolved_api_key, resolved_base_url

        elif self.provider == "local":
            resolved_api_key = api_key or os.getenv("LLM_API_KEY") or "local"
            resolved_base_url = base_url or os.getenv("LLM_BASE_URL") or "http://localhost:8000/v1"
            return resolved_api_key, resolved_base_url

        else:
            # auto或其他情况：使用通用配置，支持任何OpenAI兼容的服务
            resolved_api_key = api_key or os.getenv("LLM_API_KEY")
            resolved_base_url = base_url or os.getenv("LLM_BASE_URL")
            return resolved_api_key, resolved_base_url

    def _create_client(self) -> OpenAI:
        """创建OpenAI客户端"""
        return OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=self.timeout,
            max_retries=self.max_retries,
        )

    def _get_default_model(self) -> str:
        """获取默认模型"""
        if self.provider == "openai":
            return "gpt-3.5-turbo"
        elif self.provider == "deepseek":
            return "deepseek-chat"
        elif self.provider == "qwen":
            return "qwen-plus"
        elif self.provider == "modelscope":
            return "Qwen/Qwen2.5-72B-Instruct"
        elif self.provider == "kimi":
            return "moonshot-v1-8k"
        elif self.provider == "zhipu":
            return "glm-4"
        elif self.provider == "ollama":
            return "llama3.2"  # Ollama常用模型
        elif self.provider == "vllm":
            return "meta-llama/Llama-2-7b-chat-hf"  # vLLM常用模型
        elif self.provider == "local":
            return "local-model"  # 本地模型占位符
        else:
            # auto或其他情况：根据base_url智能推断默认模型
            base_url = self.base_url or ""
            base_url_lower = base_url.lower()
            if "modelscope" in base_url_lower:
                return "Qwen/Qwen2.5-72B-Instruct"
            elif "deepseek" in base_url_lower:
                return "deepseek-chat"
            elif "dashscope" in base_url_lower:
                return "qwen-plus"
            elif "moonshot" in base_url_lower:
                return "moonshot-v1-8k"
            elif "bigmodel" in base_url_lower:
                return "glm-4"
            elif "ollama" in base_url_lower or ":11434" in base_url_lower:
                return "llama3.2"
            elif ":8000" in base_url_lower or "vllm" in base_url_lower:
                return "meta-llama/Llama-2-7b-chat-hf"
            elif "localhost" in base_url_lower or "127.0.0.1" in base_url_lower:
                return "local-model"
            else:
                return "gpt-3.5-turbo"

    def _build_request(self, messages: list[dict[str, str]], stream: bool, **overrides) -> dict:
        """Build one consistent request for both streaming and non-streaming calls."""
        if not isinstance(messages, list) or not messages or not all(
                isinstance(message, dict)
                and isinstance(message.get("role"), str)
                and "content" in message
                for message in messages
        ):
            raise ValueError("messages 必须是包含 role/content 的字典列表")
        request = dict(self.kwargs)
        request.update(overrides)
        for reserved in ("model", "messages", "stream"):
            request.pop(reserved, None)

        request.setdefault("temperature", self.temperature)
        if self.max_tokens is not None:
            request.setdefault("max_tokens", self.max_tokens)

        try:
            request_temperature = float(request["temperature"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("temperature 必须是 0 到 2 之间的有限数值") from exc
        if not math.isfinite(request_temperature) or not 0.0 <= request_temperature <= 2.0:
            raise ValueError("temperature 必须是 0 到 2 之间的有限数值")
        request["temperature"] = request_temperature

        if request.get("max_tokens") is None:
            request.pop("max_tokens", None)
        elif (
                isinstance(request["max_tokens"], bool)
                or not isinstance(request["max_tokens"], int)
                or request["max_tokens"] <= 0
        ):
            raise ValueError("max_tokens 必须是大于 0 的整数")

        if self.enable_thinking is not None:
            extra_body = request.get("extra_body") or {}
            if not isinstance(extra_body, dict):
                raise ValueError("extra_body 必须是字典")
            request["extra_body"] = {
                **extra_body,
                "enable_thinking": self.enable_thinking,
            }

        request.update({"model": self.model, "messages": messages, "stream": stream})
        return request

    def think(
            self,
            messages: list[dict[str, str]],
            temperature: Optional[float] = None,
            **kwargs
    ) -> Iterator[str]:
        """
        调用大语言模型进行思考，并返回流式响应。
        这是主要的调用方法，默认使用流式响应以获得更好的用户体验。

        Args:
            messages: 消息列表
            temperature: 温度参数，如果未提供则使用初始化时的值

        Yields:
            str: 流式响应的文本片段
        """
        print(f"🧠 正在调用 {self.model} 模型...")
        try:
            if temperature is not None:
                kwargs["temperature"] = temperature
            response = self._client.chat.completions.create(
                **self._build_request(messages, stream=True, **kwargs)
            )

            # 处理流式响应
            print("✅ 大语言模型响应成功:")
            for chunk in response:
                if not chunk.choices:
                    continue
                content = chunk.choices[0].delta.content or ""
                if content:
                    print(content, end="", flush=True)
                    yield content
            print()  # 在流式输出结束后换行

        except APITimeoutError as e:
            print(f"❌ LLM API响应超时: {e}")
            raise LLMTimeoutError(f"大模型响应超过 {self.timeout} 秒") from e
        except Exception as e:
            print(f"❌ 调用LLM API时发生错误: {e}")
            raise LLMError(f"LLM调用失败: {str(e)}") from e

    def invoke(self, messages: list[dict[str, str]], **kwargs) -> str:
        """
        非流式调用LLM，返回完整响应。
        适用于不需要流式输出的场景。
        """
        try:
            response = self._client.chat.completions.create(
                **self._build_request(messages, stream=self.streaming, **kwargs)
            )
            if not self.streaming:
                return response.choices[0].message.content or ""

            content_parts = []
            for chunk in response:
                if not chunk.choices:
                    continue
                content = chunk.choices[0].delta.content
                if content:
                    content_parts.append(content)
            return "".join(content_parts)
        except APITimeoutError as e:
            raise LLMTimeoutError(f"大模型响应超过 {self.timeout} 秒") from e
        except Exception as e:
            raise LLMError(f"LLM调用失败: {str(e)}") from e

    def stream_invoke(self, messages: list[dict[str, str]], **kwargs) -> Iterator[str]:
        """
        流式调用LLM的别名方法，与think方法功能相同。
        保持向后兼容性。
        """
        yield from self.think(messages, **kwargs)
