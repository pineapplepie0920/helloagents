from functools import lru_cache
from typing import Dict, List, Optional

import requests
from loguru import logger


class UnsplashService:

    def __init__(self, access_key: str, timeout: float = 8.0):
        self.access_key = access_key.strip()
        self.timeout = timeout
        self.base_url = 'https://api.unsplash.com'

    @property
    def is_configured(self) -> bool:
        return bool(self.access_key)

    def search_photos(self, query: str, page: int = 10) -> List[Dict]:
        if not self.is_configured or not query.strip():
            return []
        try:
            url = f'{self.base_url}/search/photos'
            params = {
                'query': query,
                "per_page": page,
                "client_id": self.access_key,
            }
            response = requests.get(url, params=params, timeout=self.timeout)
            response.raise_for_status()

            data = response.json()
            result = data.get("results", [])

            # 提取图片URL
            photos = []
            for photo in result:
                urls = photo.get("urls") or {}
                user = photo.get("user") or {}
                image_url = urls.get("small") or urls.get("regular")
                if not image_url:
                    continue
                photos.append({
                    "url": image_url,
                    "description": photo.get("description") or photo.get("alt_description") or query,
                    "photographer": user.get("name") or "Unsplash",
                })

            return photos
        except Exception as e:
            logger.warning("Unsplash 图片搜索失败: {}", type(e).__name__)
            return []

    @lru_cache(maxsize=256)
    def get_photo_url(self, query: str) -> Optional[str]:
        photos = self.search_photos(query, page=1)
        return photos[0]["url"] if photos else None
