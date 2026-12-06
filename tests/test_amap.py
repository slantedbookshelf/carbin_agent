import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

from carbin_agent.adapters.amap import AmapAPIError, AmapProvider


def success(**data):
    return io.BytesIO(json.dumps({"status": "1", **data}).encode())


def driving_to(coordinate):
    return success(route={"paths": [{
        "distance": "15000", "cost": {"duration": "1320"},
        "steps": [{"polyline": f"121.49,31.22;{coordinate}"}],
    }]})


class AmapProviderTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.provider = AmapProvider(
            "test-provider-key", city="上海市",
            aliases={"公司": "上海科技馆", "家": "121.49,31.22"}, timeout=2,
        )
        self.opener = self.enterContext(patch("carbin_agent.adapters.amap.build_opener"))
        self.open = self.opener.return_value.open

    def requests(self):
        return [urlsplit(call.args[0].full_url) for call in self.open.call_args_list]

    async def test_resolves_exact_poi_address_and_ordered_waypoints(self):
        responses = {
            ("/v3/place/text", "上海科技馆"): success(pois=[
                {"id": "duplicate-like", "name": "上海科技馆地铁站", "location": "121.50,31.22"},
                {"id": "museum", "name": "上海科技馆", "address": "世纪大道2000号", "location": "121.544,31.219"},
            ]),
            ("/v3/place/text", "静安区南京西路1266号"): success(pois=[]),
            ("/v3/geocode/geo", ""): success(geocodes=[{"location": "121.451,31.228", "level": "门牌号"}]),
            ("/v5/direction/driving", ""): success(route={"paths": [{
                "distance": "15000", "cost": {"duration": "1320"},
                "steps": [
                    {"polyline": "121.544,31.219;121.451,31.228"},
                    {"polyline": "121.451,31.228;121.49,31.22"},
                ],
            }]}),
        }

        def respond(request, *, timeout):
            url = urlsplit(request.full_url)
            keyword = parse_qs(url.query).get("keywords", [""])[0]
            return responses[url.path, keyword]

        self.open.side_effect = respond

        result = await self.provider.plan_route("公司", ["静安区南京西路1266号", "家"])
        self.assertEqual(result["source"], "amap")
        self.assertEqual(result["distance_m"], 15000)
        self.assertEqual(result["duration_s"], 1320)
        self.assertEqual([item["name"] for item in result["locations"]], ["上海科技馆", "静安区南京西路1266号", "家"])
        self.assertEqual(result["polyline"], [[121.544, 31.219], [121.451, 31.228], [121.49, 31.22]])

        requests = self.requests()
        self.assertEqual(len(requests), 4)
        self.assertTrue(all(request.scheme == "https" and request.netloc == "restapi.amap.com" for request in requests))
        poi = next(request for request in requests if parse_qs(request.query).get("keywords") == ["上海科技馆"])
        self.assertEqual(parse_qs(poi.query)["citylimit"], ["true"])
        geocode = next(request for request in requests if request.path == "/v3/geocode/geo")
        self.assertEqual(parse_qs(geocode.query)["city"], ["上海市"])
        driving = requests[-1]
        self.assertEqual(driving.path, "/v5/direction/driving")
        params = parse_qs(driving.query)
        self.assertEqual(params["origin"], ["121.544,31.219"])
        self.assertEqual(params["destination"], ["121.49,31.22"])
        self.assertEqual(params["waypoints"], ["121.451,31.228"])
        self.assertEqual(params["show_fields"], ["cost,polyline"])
        self.assertEqual(self.open.call_args.kwargs["timeout"], 2)

    async def test_same_named_places_need_confirmation_before_driving(self):
        self.open.return_value = success(pois=[
            {"id": "one", "name": "图书馆", "address": "一区一号", "location": "121.50,31.22"},
            {"id": "two", "name": "图书馆", "address": "二区二号", "location": "121.51,31.23"},
        ])
        with self.assertRaisesRegex(ValueError, "图书馆.*一区一号.*二区二号"):
            await self.provider.plan_route("121.49,31.22", ["图书馆"])
        self.assertEqual([item.path for item in self.requests()], ["/v3/place/text"])

    async def test_campus_name_matches_across_parenthesis_variants(self):
        for query, campus_name in (
            ("测试大学南校区", "测试大学(南校区)"),
            ("测试大学 (南校区)", "测试大学（南校区）"),
            ("测试大学（南校区）", "测试大学南校区"),
        ):
            with self.subTest(query=query, campus_name=campus_name):
                self.open.side_effect = [
                    success(pois=[
                        {"id": "exit", "name": "测试大学(南校区)停车场出口", "location": "121.51,31.23"},
                        {"id": "campus", "name": campus_name, "location": "121.5,31.22"},
                    ]),
                    driving_to("121.5,31.22"),
                ]
                result = await self.provider.plan_route("家", [query])
                self.assertEqual(result["locations"][-1]["name"], campus_name)
                self.assertEqual(parse_qs(self.requests()[-1].query)["destination"], ["121.5,31.22"])

    async def test_normalized_duplicate_names_need_confirmation(self):
        self.open.return_value = success(pois=[
            {"id": "one", "name": "测试大学(南校区)", "address": "一区一号", "location": "121.50,31.22"},
            {"id": "two", "name": "测试大学（南校区）", "address": "二区二号", "location": "121.51,31.23"},
            {"id": "exit", "name": "测试大学(南校区)停车场出口", "address": "停车场", "location": "121.52,31.24"},
        ])
        with self.assertRaisesRegex(ValueError, "一区一号.*二区二号") as raised:
            await self.provider.plan_route("家", ["测试大学南校区"])
        self.assertNotIn("停车场", str(raised.exception))
        self.assertEqual([request.path for request in self.requests()], ["/v3/place/text"])

    async def test_parenthesis_normalization_preserves_exact_name_priority(self):
        self.open.side_effect = [
            success(pois=[
                {"id": "normalized", "name": "测试大学（南校区）", "location": "121.51,31.23"},
                {"id": "exact", "name": "测试大学(南校区)", "location": "121.5,31.22"},
            ]),
            driving_to("121.5,31.22"),
        ]

        result = await self.provider.plan_route("家", ["测试大学(南校区)"])
        self.assertEqual(result["locations"][-1]["name"], "测试大学(南校区)")
        self.assertEqual(parse_qs(self.requests()[-1].query)["destination"], ["121.5,31.22"])

    async def test_search_normalizes_missing_optional_address_and_uses_city_override(self):
        self.open.return_value = success(pois=[
            {"id": "invalid", "name": "无坐标", "location": []},
            {"id": "library", "name": "杭州图书馆", "address": [], "location": "120.211,30.249"},
        ])
        result = await self.provider.search_places("图书馆", city="杭州市")
        self.assertEqual(result, [
            {"id": "library", "name": "杭州图书馆", "address": "", "location": [120.211, 30.249]},
        ])
        self.assertEqual(parse_qs(self.requests()[0].query)["city"], ["杭州市"])

    async def test_coarse_geocode_cannot_route_to_a_numbered_address(self):
        self.open.side_effect = [
            success(pois=[]),
            success(geocodes=[{"location": "121.451,31.228", "level": "道路"}]),
        ]
        with self.assertRaisesRegex(ValueError, "未找到"):
            await self.provider.plan_route("家", ["某路1266号"])
        self.assertEqual([item.path for item in self.requests()], ["/v3/place/text", "/v3/geocode/geo"])

    async def test_provider_and_redirect_failures_do_not_reveal_key(self):
        self.open.side_effect = [
            io.BytesIO(b'{"status":"0","infocode":"10001","info":"test-provider-key"}'),
            HTTPError(
                "https://restapi.amap.com/v3/place/text?key=test-provider-key", 302,
                "test-provider-key", {}, None,
            ),
        ]
        for pattern in ("访问权限有误", "HTTP 302"):
            with self.assertRaisesRegex(AmapAPIError, pattern) as raised:
                await self.provider.search_places("图书馆")
            self.assertNotIn("test-provider-key", str(raised.exception))
        handler = self.opener.call_args.args[0]
        self.assertIsNone(handler.redirect_request(None, None, 302, "", {}, "https://elsewhere.example"))

    async def test_malformed_polyline_cannot_be_returned_as_a_route(self):
        self.open.return_value = success(route={"paths": [{
            "distance": "15000", "cost": {"duration": "1320"},
            "steps": [{"polyline": "121.544,31.219;invalid;121.49,31.22"}],
        }]})
        with self.assertRaisesRegex(AmapAPIError, "无效坐标"):
            await self.provider.plan_route("121.544,31.219", ["家"])
