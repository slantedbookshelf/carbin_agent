"""Local configuration for the command line and model adapter."""

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
import tomllib
from typing import TYPE_CHECKING, Any

from .adapters.model_api import OpenAICompatibleModel
from .agents.experiment import ExperimentConfig
from .agents.roles import ModelPort
from .cabin.intent_context import INTENT_CONTEXT_TOKEN_BUDGET

if TYPE_CHECKING:
    from .adapters.amap import AmapProvider
    from .adapters.bocha import BochaSearch


_DEMO_CITY = "杭州"
_HANGZHOU_ALIASES = {
    "公司": "杭州市民中心",
    "家": "杭州东站",
    "超市": "杭州万象城",
    "商场": "杭州大厦购物城",
}


@dataclass(frozen=True)
class LocalConfig:
    backend: str = "fake"
    db: Path = Path(".carbin.sqlite3")
    model: dict[str, Any] = field(default_factory=dict, repr=False)
    navigation: dict[str, Any] = field(default_factory=dict, repr=False)
    experiment: ExperimentConfig | None = None
    knowledge: dict[str, Any] = field(default_factory=dict, repr=False)


def load_local_config(path: Path = Path("carbin.local.toml")) -> LocalConfig:
    try:
        values = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return LocalConfig()
    except (tomllib.TOMLDecodeError, UnicodeError):
        raise ValueError(f"{path.name} 格式无效，请检查 TOML 语法") from None
    except OSError:
        raise ValueError(f"无法读取 {path.name}") from None

    backend = values.get("backend", "fake")
    if not isinstance(backend, str) or backend not in {"fake", "api"}:
        raise ValueError("配置项 backend 需要是 fake 或 api")
    db = values.get("db", ".carbin.sqlite3")
    if not isinstance(db, str) or not db.strip():
        raise ValueError("配置项 db 需要是数据库文件路径")
    model = values.get("model", {})
    if not isinstance(model, dict):
        raise ValueError("配置项 model 需要使用 [model] 表")
    navigation = values.get("navigation", {})
    if not isinstance(navigation, dict):
        raise ValueError("配置项 navigation 需要使用 [navigation] 表")
    knowledge = values.get("knowledge", {})
    if not isinstance(knowledge, dict):
        raise ValueError("配置项 knowledge 需要使用 [knowledge] 表")
    experiment = ExperimentConfig.from_dict(values["experiment"]) if "experiment" in values else None
    return LocalConfig(
        backend=backend, db=Path(db), model=model, navigation=navigation, experiment=experiment, knowledge=knowledge,
    )


def load_knowledge_search(config: LocalConfig) -> "BochaSearch | None":
    from .adapters.bocha import BochaSearch

    key = os.environ.get("BOCHA_API_KEY", "").strip() or config.knowledge.get("bocha_api_key", "")
    if not isinstance(key, str):
        raise ValueError("配置项 knowledge.bocha_api_key 需要是字符串")
    key = key.strip()
    if not key:
        return None
    if any(char.isspace() or not char.isascii() or not char.isprintable() for char in key):
        raise ValueError("博查 API Key 格式无效")
    timeout = config.knowledge.get("timeout_seconds", 10)
    if type(timeout) not in {int, float} or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("配置项 knowledge.timeout_seconds 需要是有限的正数")
    return BochaSearch(key, timeout=timeout)


def navigation_origin(config: LocalConfig) -> str:
    origin = config.navigation.get("origin", "公司")
    if not isinstance(origin, str) or not origin.strip():
        raise ValueError("配置项 navigation.origin 需要是地点名称或经纬度")
    return origin.strip()


def load_amap_provider(config: LocalConfig) -> "AmapProvider | None":
    from .adapters.amap import AmapProvider

    key = os.environ.get("CARBIN_AMAP_KEY", "").strip() or config.navigation.get("amap_key", "")
    if not isinstance(key, str):
        raise ValueError("配置项 navigation.amap_key 需要是字符串")
    if not key.strip():
        return None
    city = config.navigation.get("city", _DEMO_CITY)
    if not isinstance(city, str) or not city.strip():
        raise ValueError("配置项 navigation.city 需要是城市名称或编码")
    city = city.strip()
    aliases = config.navigation.get("aliases", {})
    if not isinstance(aliases, dict) or any(not isinstance(value, str) or not value.strip() for value in aliases.values()):
        raise ValueError("配置项 navigation.aliases 需要把地点别名映射到地点名称或经纬度")
    defaults = _HANGZHOU_ALIASES if city in {_DEMO_CITY, "杭州市", "330100", "0571"} else {}
    timeout = config.navigation.get("timeout_seconds", 5.0)
    if type(timeout) not in {int, float} or not math.isfinite(timeout) or timeout <= 0 or not math.isfinite(6 * timeout + 30):
        raise ValueError("配置项 navigation.timeout_seconds 需要是有限的正数")
    return AmapProvider(key.strip(), city=city, aliases=defaults | aliases, timeout=float(timeout))


def _model_setting(config: LocalConfig, key: str, env: str, default: Any) -> Any:
    return os.environ.get(env, "").strip() or config.model.get(key, default)


def load_api_model(config: LocalConfig) -> tuple[ModelPort, float]:
    required = {
        "base_url": "CARBIN_BASE_URL",
        "api_key": "CARBIN_API_KEY",
        "name": "CARBIN_MODEL",
    }
    values = {}
    missing = []
    for key, env in required.items():
        value = _model_setting(config, key, env, "")
        if not isinstance(value, str):
            raise ValueError(f"配置项 model.{key} 需要是字符串")
        if value.strip():
            values[key] = value.strip()
        else:
            missing.append(f"model.{key} 或 {env}")
    if missing:
        raise ValueError("请设置 " + "、".join(missing))

    configured_timeout = _model_setting(
        config, "timeout_seconds", "CARBIN_MODEL_TIMEOUT_SECONDS", 30
    )
    if type(configured_timeout) not in {str, int, float}:
        raise ValueError("模型请求超时需要是有限的正数")
    try:
        timeout = float(configured_timeout)
    except (ValueError, OverflowError):
        raise ValueError("模型请求超时需要是有限的正数") from None
    if not math.isfinite(timeout) or timeout <= 0 or not math.isfinite(6 * timeout + 15):
        raise ValueError("模型请求超时需要是有限的正数")

    json_mode = _model_setting(config, "json_mode", "CARBIN_MODEL_JSON_MODE", "json_object")
    if json_mode not in ("json_object", "prompt"):
        raise ValueError("模型 JSON 模式需要是 json_object 或 prompt")
    model = OpenAICompatibleModel(
        base_url=values["base_url"],
        api_key=values["api_key"],
        model=values["name"],
        timeout=timeout,
        json_mode=json_mode == "json_object",
        intent_context_token_budget=config.model.get("intent_context_token_budget", INTENT_CONTEXT_TOKEN_BUDGET),
    )
    return model, timeout
