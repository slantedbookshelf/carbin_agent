"""Project session facts into a bounded context for one intent request."""

from dataclasses import replace
import json
import re

from .intent import IntentContext


INTENT_CONTEXT_TOKEN_BUDGET = 1200

_DOMAIN_TERMS = {
    "vehicle": re.compile(r"空调|车窗|车控|车内温度|座舱温度|调[高低]|升高|降低|[高低冷暖凉热](?:一?点|一些)|[0-9一二两三四五六七八九十]+\s*(?:度|℃)"),
    "media": re.compile(r"播放|放歌|听歌|听.{0,20}的歌|音乐|歌曲|歌手|专辑|版本|换一首|暂停音乐|现场版"),
    "navigation": re.compile(r"导航|行程|路线|目的地|下一站|到站|路程|回家|还[有剩].{0,8}(?:公里|多远)"),
    "weather": re.compile(r"天气|下雨|降雨|雨量|气温|降温预报|天气预报"),
}
_FOLLOW_UP = re.compile(r"^(?:那|那么|刚才|刚刚|之前|上次|还是|不对|不是|再|接着|继续)|刚才|刚刚|上次|那个|这个|那版|那一版|改回|换回")
_CONTROL = re.compile(r"(?:继续|接着来|暂停(?:一下)?|取消|停止)(?:吧|一下)?")
_ORDINAL = re.compile(r"(?:选|播放|就播)?\s*第\s*[0-9一二三四]+\s*(?:个|首|版)")
_NEW_ROUTE = re.compile(r"^(?:请|帮我|请帮我)?\s*(?:开始导航|导航(?:到|去)|带我去|从.+出发)")
_NAV_EDIT = re.compile(r"把.+(?:换成|换回|改为|改成)")
_EXPLICIT_DEVICE = re.compile(r"空调|车窗|车控|车内温度|座舱温度")
_RELATIVE_TEMPERATURE = re.compile(r"调[高低]|升高|降低|[高低冷暖凉热](?:一?点|一些)")
_NEW_QUERY = re.compile(
    r"^(?:(?:请(?:帮我)?|帮我|给我)\s*|查|搜|解释|介绍|讲|告诉我|打开|关闭|设置|去|前往|你好|谢谢)"
    r"|什么|为什么|多少|怎么|如何|区别|怎么样"
)
_SPECIFIC_SONG = re.compile(r"(?:播放|放|听)[^，,。！？]{1,64}的\s*《[^》]+》")
_MEDIA_CONTROL = re.compile(r"换一首|暂停|停止|下一首")
_TASK_DOMAINS = {"vehicle", "media", "navigation"}


def estimate_intent_context_tokens(context: IntentContext) -> int:
    payload = json.dumps(context.model_view(), ensure_ascii=False)
    ascii_chars = sum(char.isascii() for char in payload)
    return (ascii_chars + 2) // 3 + len(payload) - ascii_chars + 4


def _domains(text: str) -> set[str]:
    domains = {domain for domain, pattern in _DOMAIN_TERMS.items() if pattern.search(text)}
    if "weather" in domains and not _EXPLICIT_DEVICE.search(text):
        domains.discard("vehicle")
    return domains


def select_intent_context(
    text: str, available: IntentContext, *, token_budget: int = INTENT_CONTEXT_TOKEN_BUDGET,
) -> IntentContext:
    query = text.strip().rstrip("。！？?! ")
    domains = _domains(query)
    follow_up = bool(_FOLLOW_UP.search(query))
    control = bool(_CONTROL.fullmatch(query))
    if control:
        domains.update(("navigation", "media"))
    if _ORDINAL.fullmatch(query):
        domains.add("media")
    versions = available.task_facts.get("media", {}).get("versions", ())
    if not domains and any(option["label"].casefold() in query.casefold() for option in versions if len(option["label"]) >= 2):
        domains.add("media")
    if not domains and _NAV_EDIT.fullmatch(query):
        domains.add("navigation")
    if not domains and "recent_knowledge" in available.targets and (follow_up or (len(query) <= 16 and query.endswith("呢"))):
        domains.add("general_qa")

    active_domains = set(domains)
    if not domains and len(query) <= 24 and (follow_up or not _NEW_QUERY.search(query)):
        # Bare answers may resolve an open frame. Other recent tasks need a matching reference.
        active_domains.update(target.action.split(".", 1)[0] for ref, target in available.targets.items()
                              if ref.startswith("pending_"))
        if follow_up:
            active_domains.update(target.action.split(".", 1)[0] for target in available.targets.values())
            if versions:
                active_domains.add("media")
    if _NEW_ROUTE.search(query) and not follow_up:
        active_domains.discard("navigation")
    if not follow_up and _SPECIFIC_SONG.search(query):
        active_domains.discard("media")

    relevant = []
    for ref, target in available.targets.items():
        domain = target.action.split(".", 1)[0]
        if domain not in active_domains:
            continue
        if ref == "recent_climate" and not follow_up and not _RELATIVE_TEMPERATURE.search(query):
            continue
        if ref == "recent_media" and not (follow_up or control or _MEDIA_CONTROL.search(query)):
            continue
        relevant.append((ref, target))
    relevant.sort(key=lambda item: not item[0].startswith("pending_"))

    selected = IntentContext(targets={ref: replace(target, facts={}) for ref, target in relevant})
    if estimate_intent_context_tokens(selected) > token_budget:
        # Keep the whole set of reference candidates so a budget cannot hide a competing interpretation.
        return IntentContext()
    for ref, target in relevant:
        if target.facts:
            candidate = replace(selected, targets=selected.targets | {ref: target})
            if estimate_intent_context_tokens(candidate) <= token_budget:
                selected = candidate
    for domain, facts in available.task_facts.items():
        if domain in active_domains:
            candidate = replace(selected, task_facts=selected.task_facts | {domain: facts})
            if domain == "navigation" and estimate_intent_context_tokens(candidate) > token_budget:
                remaining = facts.get("remaining", ())
                compact = {key: facts[key] for key in ("status", "destination") if key in facts}
                if remaining:
                    compact.update(next_stop=remaining[0], remaining_count=len(remaining))
                candidate = replace(selected, task_facts=selected.task_facts | {domain: compact})
            if estimate_intent_context_tokens(candidate) <= token_budget:
                selected = candidate
            elif control and domain == "media" and facts.get("status") == "waiting_user":
                return IntentContext()

    if follow_up and not selected.targets and not selected.task_facts:
        for turn in reversed(available.recent_messages):
            if turn["user"] == "个人记忆请求":
                continue
            prior_domains = _domains(turn["user"])
            if prior_domains & _TASK_DOMAINS or (domains and not prior_domains.intersection(domains)):
                continue
            candidate = replace(selected, recent_messages=({"user": turn["user"][:160], "assistant": turn["assistant"][:160]},))
            if estimate_intent_context_tokens(candidate) <= token_budget:
                return candidate
    return selected
