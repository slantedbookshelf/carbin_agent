"""AMap Web Service adapter for places and previewable driving routes."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from http.client import HTTPException
import json
import math
import re
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener


class AmapAPIError(RuntimeError):
    """AMap rejected the request or returned unusable data."""


class PlaceConfirmationRequired(ValueError):
    """A place query returned candidates without a unique reliable match."""


_SERVICE_URL = "https://restapi.amap.com"
_MAX_RESPONSE_BYTES = 2 * 1024 * 1024
_POI_LIMIT = 10
_MAX_WAYPOINTS = 16
_NUMBERED_ADDRESS = re.compile(r"[0-9０-９]+\s*(?:号|弄|栋|幢|单元)")
_COORDINATE_TEXT = re.compile(r"[+-]?[0-9]+(?:\.[0-9]+)?\s*[,，]\s*[+-]?[0-9]+(?:\.[0-9]+)?")
_PARENTHESES = str.maketrans("", "", "()（）")
_COARSE_GEOCODES = {"国家", "省", "市", "区县", "开发区", "乡镇", "村庄", "热点商圈", "道路", "道路交叉口"}
_USER_ALIASES = {"家", "公司", "当前位置"}
_ACCESS_ERRORS = {10001, 10002, 10005, 10006, 10007, 10009, 10012, 10013, 10026, 10041}
_QUOTA_ERRORS = {10003, 10004, 10010, 10014, 10019, 10020, 10021, 10029, 10044, 10045, 40000, 40002, 40003}
_ROUTE_ERRORS = {20011, 20800, 20801, 20802, 20803}


class _RejectRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _place_text(value: Any) -> str:
    text = _text(value)
    if not text or len(text) > 100 or not text.isprintable():
        raise ValueError("导航地点需要是 1 至 100 个可显示字符")
    return text


def _coordinate(value: Any) -> list[float] | None:
    if not isinstance(value, str):
        return None
    try:
        lng, lat = map(float, value.replace("，", ",").split(","))
    except ValueError:
        return None
    if -180 <= lng <= 180 and -90 <= lat <= 90:
        return [lng, lat]
    return None


def _coordinate_param(point: Sequence[float]) -> str:
    return ",".join(f"{value:.6f}".rstrip("0").rstrip(".") for value in point)


def _canonical(text: str) -> str:
    return "".join(text.casefold().split())


def _quantity(value: Any) -> int:
    text = str(value)
    if not re.fullmatch(r"[0-9]{1,12}", text):
        raise AmapAPIError("高德返回的路线距离或预计用时无效")
    return int(text)


def _route_polyline(steps: Any) -> list[list[float]]:
    if not isinstance(steps, list):
        raise AmapAPIError("高德返回的驾车路线缺少分段数据")
    points: list[list[float]] = []
    for step in steps:
        polyline = _text(step.get("polyline")) if isinstance(step, dict) else ""
        if not polyline:
            raise AmapAPIError("高德返回的驾车路线缺少坐标")
        for value in polyline.strip(";").split(";"):
            point = _coordinate(value)
            if point is None:
                raise AmapAPIError("高德返回的驾车路线包含无效坐标")
            if not points or point != points[-1]:
                points.append(point)
    if len(points) < 2:
        raise AmapAPIError("高德返回的驾车路线坐标不足")
    return points


class AmapProvider:
    def __init__(self, api_key: str, *, city: str, aliases: Mapping[str, str], timeout: float) -> None:
        self._key = _text(api_key)
        if not self._key or any(not 33 <= ord(char) <= 126 for char in self._key):
            raise ValueError("高德 Web 服务 API Key 格式无效")
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("高德 API 超时必须是有限的正数")
        self.timeout = timeout
        self._city = _place_text(city) if city != "" else ""
        self._aliases = {_place_text(label): _place_text(place) for label, place in aliases.items()}

    async def search_places(self, query: str, city: str | None = None) -> list[dict[str, Any]]:
        """Find up to ten POIs within the requested or configured city."""
        query = _place_text(query)
        region = self._city if city is None else _place_text(city)
        params = {"keywords": query, "offset": str(_POI_LIMIT), "page": "1"}
        if region:
            params.update(city=region, citylimit="true")
        data = await self._get("/v3/place/text", params)
        pois = data.get("pois")
        if not isinstance(pois, list):
            raise AmapAPIError("高德地点搜索响应缺少有效的地点列表")
        places = []
        seen: set[str] = set()
        for poi in pois:
            if not isinstance(poi, dict):
                continue
            identifier, name = _text(poi.get("id")), _text(poi.get("name"))
            location = _coordinate(poi.get("location"))
            if identifier and name and location is not None and identifier not in seen:
                places.append({
                    "id": identifier, "name": name,
                    "address": _text(poi.get("address")), "location": location,
                })
                seen.add(identifier)
                if len(places) == _POI_LIMIT:
                    break
        if pois and not places:
            raise AmapAPIError("高德地点搜索结果没有有效的地点坐标")
        return places

    async def plan_route(self, origin: str, stops: Sequence[str]) -> dict[str, Any]:
        """Resolve ordered stops, then request the recommended driving route."""
        if isinstance(stops, (str, bytes)) or not isinstance(stops, Sequence) or not stops:
            raise ValueError("请指定导航目的地")
        if len(stops) > _MAX_WAYPOINTS + 1:
            raise ValueError(f"高德驾车路线最多支持 {_MAX_WAYPOINTS} 个途经点")
        labels = [_place_text(place) for place in (origin, *stops)]
        unique_labels = tuple(dict.fromkeys(labels))
        results = await asyncio.gather(
            *(self._resolve_place(place) for place in unique_labels), return_exceptions=True,
        )
        resolved: dict[str, dict[str, Any]] = {}
        for place, result in zip(unique_labels, results, strict=True):
            if isinstance(result, BaseException):
                raise result
            resolved[place] = result
        locations = [resolved[place] for place in labels]
        coords = [_coordinate_param(place["location"]) for place in locations]
        params = {"origin": coords[0], "destination": coords[-1], "show_fields": "cost,polyline"}
        if len(coords) > 2:
            params["waypoints"] = ";".join(coords[1:-1])
        data = await self._get("/v5/direction/driving", params)
        route = data.get("route")
        paths = route.get("paths") if isinstance(route, dict) else None
        if not isinstance(paths, list):
            raise AmapAPIError("高德驾车路线响应格式无效")
        if not paths:
            raise AmapAPIError("未找到连接这些地点的驾车路线")
        path = paths[0]
        if not isinstance(path, dict) or not isinstance(path.get("cost"), dict):
            raise AmapAPIError("高德驾车路线缺少路线详情或预计用时")
        return {
            "source": "amap",
            "distance_m": _quantity(path.get("distance")),
            "duration_s": _quantity(path["cost"].get("duration")),
            "polyline": _route_polyline(path.get("steps")),
            "locations": locations,
            "collected_at": datetime.now(timezone.utc).isoformat(),
        }

    async def _resolve_place(self, label: str) -> dict[str, Any]:
        if label in _USER_ALIASES and label not in self._aliases:
            raise ValueError(f"请为「{label}」配置导航地址或经纬度")
        query = self._aliases.get(label, label)
        if _COORDINATE_TEXT.fullmatch(query):
            point = _coordinate(query)
            if point is None:
                raise ValueError(f"「{label}」的坐标超出有效经纬度范围")
            return {"name": label, "address": "", "location": point}

        places = await self.search_places(query)
        keyword = _canonical(query)
        exact = [place for place in places if _canonical(place["name"]) == keyword]
        if not exact and (without_parentheses := keyword.translate(_PARENTHESES)):
            exact = [
                place for place in places
                if _canonical(place["name"]).translate(_PARENTHESES) == without_parentheses
            ]
        if len(exact) == 1:
            place = exact[0]
            return {key: place[key] for key in ("name", "address", "location")}

        if not exact and _NUMBERED_ADDRESS.search(query):
            matches = await self._geocode(query)
            if len(matches) == 1:
                return matches[0]
            if matches:
                places = matches

        if not exact and len(places) == 1 and keyword in _canonical(places[0]["name"]):
            return {key: places[0][key] for key in ("name", "address", "location")}
        candidates = exact or places
        if candidates:
            choices = "、".join(
                f"{place['name']}（{place['address'] or _coordinate_param(place['location'])}）"
                for place in candidates[:3]
            )
            raise PlaceConfirmationRequired(f"「{label}」需要确认具体地点：{choices}。请输入完整地址或经纬度")
        region = f"在{self._city}" if self._city else ""
        raise ValueError(f"{region}未找到「{label}」，请核对地点名称、城市或经纬度")

    async def _geocode(self, address: str) -> list[dict[str, Any]]:
        params = {"address": address}
        if self._city:
            params["city"] = self._city
        data = await self._get("/v3/geocode/geo", params)
        records = data.get("geocodes")
        if not isinstance(records, list):
            raise AmapAPIError("高德地理编码响应缺少地址列表")
        matches = []
        seen: set[tuple[float, ...]] = set()
        for record in records:
            if not isinstance(record, dict) or _text(record.get("level")) in _COARSE_GEOCODES:
                continue
            point = _coordinate(record.get("location"))
            if point is not None and tuple(point) not in seen:
                parts = dict.fromkeys(
                    _text(record.get(field)) for field in ("province", "city", "district", "street", "number")
                )
                formatted = _text(record.get("formatted_address")) or "".join(parts) or address
                matches.append({"name": address, "address": formatted, "location": point})
                seen.add(tuple(point))
        return matches

    async def _get(self, path: str, params: dict[str, str]) -> dict[str, Any]:
        return await asyncio.to_thread(self._request, path, params)

    def _request(self, path: str, params: dict[str, str]) -> dict[str, Any]:
        url = f"{_SERVICE_URL}{path}?{urlencode({**params, 'key': self._key, 'output': 'JSON'})}"
        request = Request(url, headers={"Accept": "application/json"}, method="GET")
        try:
            with build_opener(_RejectRedirects()).open(request, timeout=self.timeout) as response:
                body = response.read(_MAX_RESPONSE_BYTES + 1)
        except HTTPError as error:
            code = error.code
            error.close()
            if code == 408:
                raise TimeoutError("高德 API 请求超时") from None
            if code == 429:
                raise AmapAPIError("高德 API 调用频率已超限") from None
            if 500 <= code <= 599:
                raise ConnectionError(f"高德服务暂时不可用（HTTP {code}）") from None
            raise AmapAPIError(f"高德 API 请求失败（HTTP {code}）") from None
        except TimeoutError:
            raise TimeoutError("高德 API 请求超时") from None
        except URLError as error:
            if isinstance(error.reason, TimeoutError):
                raise TimeoutError("高德 API 请求超时") from None
            raise ConnectionError("无法连接高德 API") from None
        except (OSError, HTTPException):
            raise ConnectionError("高德 API 连接中断") from None

        if len(body) > _MAX_RESPONSE_BYTES:
            raise AmapAPIError("高德 API 响应超过大小上限")
        try:
            data = json.loads(body)
        except (ValueError, RecursionError):
            raise AmapAPIError("高德 API 未返回有效的 JSON 数据") from None
        if not isinstance(data, dict):
            raise AmapAPIError("高德 API 响应格式无效")
        if str(data.get("status")) != "1":
            raw_code = str(data.get("infocode"))
            code = int(raw_code) if re.fullmatch(r"[0-9]{5}", raw_code) else None
            if code in _ACCESS_ERRORS:
                raise AmapAPIError(f"高德 Web 服务 API Key 或访问权限有误（{code}）")
            if code in _QUOTA_ERRORS:
                raise AmapAPIError(f"高德 API 调用频率或配额已超限（{code}）")
            if code in _ROUTE_ERRORS:
                raise AmapAPIError(f"高德无法规划该驾车路线，请核对所选地点（{code}）")
            if code in {10015, 10016}:
                raise ConnectionError(f"高德服务暂时繁忙（{code}）")
            raise AmapAPIError(f"高德 API 请求失败（{code}）" if code else "高德 API 请求失败")
        return data
