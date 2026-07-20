import os
from typing import Optional, Dict, Any, List

from hello_agents.tools.base import Tool, ToolParameter

class SearchTool(Tool):
    """
    智能混合搜索工具

    支持多种搜索引擎后端，智能选择最佳搜索源:
    1. 混合模式 (hybrid) - 智能选择TAVILY或SERPAPI
    2. Tavily API (tavily) - 专业AI搜索
    3. SerpApi (serpapi) - 传统Google搜索
    """

    def __init__(self, backend: str = "hybrid", tavily_key: Optional[str] = None, serpapi_key:Optional[str] = None):
        super().__init__(tool_name="search", description="一个智能网页搜索引擎。支持混合搜索模式，自动选择最佳搜索源。")
        self.backend = backend
        self.tavily_key = tavily_key or os.getenv("TAVILY_API_KEY")
        self.serpapi_key = serpapi_key or os.getenv("SERPAPI_API_KEY")
        self.available_backends = []
        self._setup_backends()

    def _setup_backends(self):
        if self.tavily_key:
            try:
                from tavily import TavilyClient
                self.tavily_client = TavilyClient(api_key=self.tavily_key)
                self.available_backends.append("tavily")
                print("✅ Tavily搜索源已启用")
            except ImportError:
                print("⚠️ 已配置 TAVILY_API_KEY，但未安装 tavily-python")
        if self.serpapi_key:
            try:
                import serpapi  # noqa: F401
                self.available_backends.append("serpapi")
                print("✅ SerpApi搜索源已启用")
            except ImportError:
                print("⚠️ 已配置 SERPAPI_API_KEY，但未安装 google-search-results")

        # 确定最终使用的后端
        if self.backend == "hybrid":
            if self.available_backends:
                print(f"🔧 混合搜索模式已启用，可用后端: {', '.join(self.available_backends)}")
            else:
                print("⚠️ 没有可用的搜索后端，请配置API密钥")
        elif self.backend == "tavily" and "tavily" not in self.available_backends:
            print("⚠️ Tavily不可用，请检查TAVILY_API_KEY配置")
        elif self.backend == "serpapi" and "serpapi" not in self.available_backends:
            print("⚠️ SerpApi不可用，请检查SERPAPI_API_KEY配置")
        elif self.backend not in ["tavily", "serpapi", "hybrid"]:
            print("⚠️ 不支持的搜索后端，将使用hybrid模式")
            self.backend = "hybrid"


    def run(self, parameters: Dict[str, Any]) -> str:
        """
        执行搜索

        Args:
            parameters: 包含input参数的字典

        Returns:
            搜索结果
        """
        if not isinstance(parameters, dict):
            return "错误：搜索参数必须是字典"

        query = parameters.get("input", "")
        if not isinstance(query, str):
            return "错误：搜索查询必须是字符串"
        query = query.strip()
        if not query:
            return "错误：搜索查询不能为空"
        if len(query) > 2000:
            return "错误：搜索查询过长（最多 2000 个字符）"

        print(f"🔍 正在执行搜索: {query}")

        try:
            if self.backend == "hybrid":
                return self._search_hybrid(query)
            elif self.backend == "tavily":
                if "tavily" not in self.available_backends:
                    return self._get_api_config_message()
                return self._search_tavily(query)
            elif self.backend == "serpapi":
                if "serpapi" not in self.available_backends:
                    return self._get_api_config_message()
                return self._search_serpapi(query)
            else:
                return self._get_api_config_message()
        except Exception as e:
            return self._backend_error("搜索", e)

    def get_parameters(self) -> List[ToolParameter]:
        """获取工具参数定义"""
        return [
            ToolParameter(
                name="input",
                type="string",
                description="搜索查询关键词",
                required=True
            )
        ]

    def _search_hybrid(self, query: str) -> str:
        """ 混合模式  -智能选择最佳搜索源"""
        # 优先使用Tavily（AI优化的搜索）
        if "tavily" in self.available_backends:
            try:
                return self._search_tavily(query)
            except Exception as e:
                print(f"⚠️ Tavily搜索失败（{type(e).__name__}）")
                if "serpapi" in self.available_backends:
                    # 降级为使用serpapi
                    print("切换到SerpApi搜索")
                    try:
                        return self._search_serpapi(query)
                    except Exception as e:
                        print(f"⚠️ 降级为 SerpApi 依然失败（{type(e).__name__}）")
                        return self._backend_error("Tavily 与 SerpApi", e)
                else:
                    return self._backend_error("Tavily", e)
        elif "serpapi" in self.available_backends:
            try:
                return self._search_serpapi(query)
            except Exception as e:
                print(f"⚠️ SerpApi 搜索失败（{type(e).__name__}）")
                return self._backend_error("SerpApi", e)
        else:
            return "❌没有可用的搜索源，请配置$TAVILY_API_KEY或$SERPAPI_API_KEY环境变量"

    def _search_serpapi(self, query):

        try:
            from serpapi import SerpApiClient
        except ImportError:
            return "错误：SerpApi未安装，请运行 pip install serpapi"

        try:
            params = {
                "engine": "google",
                "q": query,
                "key": self.serpapi_key,
                "gl": "cn",
                "hl": "zh-CN",
            }

            client = SerpApiClient(params)
            results = client.get_dict()

            result = ''
            # 解析搜索结果
            if "organic_results" in results:
                for i, res in enumerate(results["organic_results"][:3], 1):
                    result += f"[{i}] {res.get('title', '')}\n"
                    result += f"    {res.get('snippet', '')}\n\n"

                return result
            return f"对不起，没有找到关于 '{query}' 的信息。"
        except Exception as e:
            return self._backend_error("SerpApi", e)

    def _search_tavily(self, query):
        """使用tavily搜索"""
        response = self.tavily_client.search(
            query=query,
            search_depth="basic",
            include_answer=True,
            max_results=3
        )

        result = f"🎯 Tavily AI搜索结果：{response.get('answer', '未找到直接答案')} \n\n"

        for i, item in enumerate(response.get("results", [])[:3], 1):
            result += f"{i}. {item.get('title', '')} \n"
            result += f"    {str(item.get('content', ''))[:200]}... \n"
            result += f"    来源：{item.get('url', '')}\n\n"

        return result

    @staticmethod
    def _backend_error(backend: str, error: Exception) -> str:
        """Do not echo request URLs because some SDKs put API keys in them."""
        return f"搜索时发生错误：{backend} 不可用（{type(error).__name__}）"

    def _get_api_config_message(self) -> str:
        """获取API配置提示信息"""
        tavily_key = self.tavily_key
        serpapi_key = self.serpapi_key

        message = "❌ 没有可用的搜索源，请检查以下配置：\n\n"

        # 检查Tavily
        message += "1. Tavily API:\n"
        if not tavily_key:
            message += "   ❌ 环境变量 TAVILY_API_KEY 未设置\n"
            message += "   📝 获取地址: https://tavily.com/\n"
        else:
            try:
                import tavily
                message += "   ✅ API密钥已配置，包已安装\n"
            except ImportError:
                message += "   ❌ API密钥已配置，但需要安装包: pip install tavily-python\n"

        message += "\n"

        # 检查SerpAPI
        message += "2. SerpAPI:\n"
        if not serpapi_key:
            message += "   ❌ 环境变量 SERPAPI_API_KEY 未设置\n"
            message += "   📝 获取地址: https://serpapi.com/\n"
        else:
            try:
                import serpapi
                message += "   ✅ API密钥已配置，包已安装\n"
            except ImportError:
                message += "   ❌ API密钥已配置，但需要安装包: pip install google-search-results\n"

        message += "\n配置方法：\n"
        message += "- 在.env文件中添加: TAVILY_API_KEY=your_key_here\n"
        message += "- 或在环境变量中设置: export TAVILY_API_KEY=your_key_here\n"
        message += "\n配置后重新运行程序。"

        return message
