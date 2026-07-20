import os

from serpapi import SerpApiClient
from loguru import logger

def search(query: str) -> str:
    logger.info(f"🔍正在执行 [SerpApi] 网页搜索: {query}")
    try:
        api_key = os.getenv("SERPAPI_API_KEY")
        if not api_key:
            raise ValueError("错误：SERPAPI_API_KEY 未在 .env 文件中配置。")

        params = {
            "engine": "google",
            "q": query,
            "key": api_key,
            "gl": "cn",
            "hl": "zh-CN",
        }

        client = SerpApiClient(params)
        res = client.get_dict()

        # 解析搜索结果
        if "answer_box_list" in res:
            return "\n".join(res["answer_box_list"])
        if "answer_boxes" in res and "answer" in res["answer_boxes"]:
            return res["answer_boxes"]["answer"]
        if "knowledge_graph" in res and "description" in res["knowledge_graph"]:
            return res["knowledge_graph"]["description"]
        if "organic_results" in res and res["organic_results"]:
            # 如果没有答案，则返回前三个有机结果的摘要
            snippets = [
                f"[{i+1}] {res.get('title', '')} \n{res.get('snippet', '')}" for i, res in enumerate(res["organic_results"])
            ]
            return "\n\n".join(snippets)
        return f"对不起，没有找到关于 '{query}' 的信息。"
    except Exception as e:
        return f"搜索时发生错误：{e}"
