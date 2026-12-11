"""Bocha Web Search over HTTP."""

import asyncio
from http.client import HTTPException
import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from ..cabin.knowledge import KnowledgeSearchError, KnowledgeSource


_SEARCH_URL = "https://api.bocha.cn/v1/web-search"
_RESULT_COUNT = 5
_MAX_RESPONSE_BYTES = 1024 * 1024


class _RejectRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _text(value: object, limit: int) -> str:
    return " ".join(value.split())[:limit] if isinstance(value, str) else ""


def _source(item: object) -> KnowledgeSource | None:
    if not isinstance(item, dict):
        return None
    title = _text(item.get("name"), 180)
    excerpt = _text(item.get("summary"), 900) or _text(item.get("snippet"), 900)
    url = item.get("url")
    if not title or not excerpt or not isinstance(url, str) or len(url) > 2048:
        return None
    if any(char.isspace() or not char.isprintable() for char in url):
        return None
    try:
        address = urlsplit(url)
        if address.scheme not in {"http", "https"} or not address.hostname or address.username is not None:
            return None
    except ValueError:
        return None
    return KnowledgeSource(title, url, excerpt)


class BochaSearch:
    def __init__(self, api_key: str, *, timeout: float) -> None:
        self._api_key = api_key
        self.timeout = timeout

    async def search(self, query: str) -> tuple[KnowledgeSource, ...]:
        return await asyncio.wait_for(asyncio.to_thread(self._search, query), timeout=self.timeout)

    def _search(self, query: str) -> tuple[KnowledgeSource, ...]:
        request = Request(
            _SEARCH_URL,
            data=json.dumps({"query": query, "summary": True, "count": _RESULT_COUNT}, ensure_ascii=False).encode(),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json; charset=utf-8",
            },
            method="POST",
        )
        try:
            with build_opener(_RejectRedirects()).open(request, timeout=self.timeout) as response:
                body = response.read(_MAX_RESPONSE_BYTES + 1)
        except HTTPError as error:
            status = error.code
            error.close()
            if status == 401:
                raise KnowledgeSearchError("authorization", "博查鉴权失败，请检查 API Key 和服务权限。") from None
            if status == 403:
                raise KnowledgeSearchError("quota_exhausted", "博查账户余额或搜索套餐额度不足，请在博查控制台查看。") from None
            if status == 429:
                raise KnowledgeSearchError("rate_limited", "博查搜索请求过多，请稍后再试。") from None
            raise KnowledgeSearchError("http_error", f"博查搜索服务返回 HTTP {status}，请稍后再试。") from None
        except URLError as error:
            if isinstance(error.reason, TimeoutError):
                raise TimeoutError from None
            raise KnowledgeSearchError("connection_error", "暂时连不上博查搜索服务。") from None
        except TimeoutError:
            raise
        except (OSError, HTTPException):
            raise KnowledgeSearchError("connection_error", "暂时连不上博查搜索服务。") from None

        if len(body) > _MAX_RESPONSE_BYTES:
            raise KnowledgeSearchError("response_too_large", "博查搜索返回的数据过大。")
        try:
            result = json.loads(body)
        except (ValueError, RecursionError):
            raise KnowledgeSearchError("invalid_response", "博查搜索返回了无法读取的数据。") from None
        if not isinstance(result, dict) or result.get("code") != 200:
            raise KnowledgeSearchError("search_rejected", "博查搜索未成功，请检查服务权限或调用额度。")
        data = result.get("data")
        pages = data.get("webPages") if isinstance(data, dict) else None
        if pages is None and isinstance(data, dict):
            return ()
        items = pages.get("value") if isinstance(pages, dict) else None
        if not isinstance(items, list):
            raise KnowledgeSearchError("invalid_response", "博查搜索返回了无效的网页结果。")

        sources = {}
        for item in items:
            if source := _source(item):
                sources.setdefault(source.url, source)
                if len(sources) == _RESULT_COUNT:
                    break
        return tuple(sources.values())
