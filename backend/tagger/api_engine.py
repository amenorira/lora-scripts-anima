"""Vision API engine for the Tagger workspace.

Supports three request protocols: OpenAI Chat Completions, OpenAI Responses,
and Anthropic Messages. Sends one request per image (base64 PNG or JPEG),
validates MOSS JSON and retries transient failures. Credentials are excluded
from task snapshots and logs.
"""
from __future__ import annotations

import base64
import io
import ipaddress
import json
import math
import os
import socket
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from backend.tagger.image_prep import flatten_to_white

if TYPE_CHECKING:
    import httpx
    from PIL import Image

DEFAULT_TIMEOUT = 600.0
MAX_RETRIES = 3
MIN_CONCURRENCY = 1
MAX_CONCURRENCY = 128
DEFAULT_MAX_TOKENS = 16384
DEFAULT_TEMPERATURE = 1.0
PROTOCOL_CHAT = "chat-completions"
PROTOCOL_RESPONSES = "responses"
PROTOCOL_ANTHROPIC = "anthropic"
PROTOCOLS = (PROTOCOL_CHAT, PROTOCOL_RESPONSES, PROTOCOL_ANTHROPIC)
ANTHROPIC_VERSION = "2023-06-01"

class ApiAuthError(RuntimeError):
    """Authentication/authorization failure (401/403). Abort the whole task."""


class ApiBadRequestError(RuntimeError):
    """Non-retryable 4xx, e.g. the model does not accept images."""


class ApiTransientError(RuntimeError):
    """Retryable failure: 429, 5xx, network, or an unusable response body."""


@dataclass(frozen=True)
class ApiConfig:
    base_url: str
    api_key: str
    model: str
    prompt: str
    protocol: str = PROTOCOL_CHAT  # PROTOCOL_CHAT | PROTOCOL_RESPONSES | PROTOCOL_ANTHROPIC
    max_edge: int = 1536
    concurrency: int = 1
    max_tokens: int = DEFAULT_MAX_TOKENS
    temperature: float = DEFAULT_TEMPERATURE
    timeout: float = DEFAULT_TIMEOUT
    top_p: float | None = None
    max_retries: int = MAX_RETRIES
    jpeg_quality: int | None = None
    extra_body: dict = field(default_factory=dict)


def _clamp_int(value: Any, default: int, low: int, high: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = default
    return max(low, min(high, number))


_BLOCKED_METADATA_HOSTS = frozenset({"metadata.google.internal", "metadata.goog"})
_BLOCKED_METADATA_IPS = frozenset({
    ipaddress.ip_address("100.100.100.200"),
    ipaddress.ip_address("fd00:ec2::254"),
})
_NAT64_PREFIX = ipaddress.ip_network("64:ff9b::/96")


def _parse_nonstandard_ipv4(host: str) -> ipaddress.IPv4Address | None:
    """Parse decimal/hex/octal/short-form IPv4 literals accepted by getaddrinfo."""
    if not host or not host.isascii():
        return None
    try:
        return ipaddress.IPv4Address(socket.inet_aton(host))
    except OSError:
        return None


def _is_blocked_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if ip.is_link_local or ip in _BLOCKED_METADATA_IPS:
        return True
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None and _is_blocked_ip(ip.ipv4_mapped):
            return True
        if ip.sixtofour is not None and _is_blocked_ip(ip.sixtofour):
            return True
        if ip in _NAT64_PREFIX:
            embedded = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
            if _is_blocked_ip(embedded):
                return True
    return False


def _parse_api_url(raw_url: str):
    import httpx

    url = str(raw_url or "").strip()
    if not url:
        raise ValueError("API base URL must include a valid host / API 地址缺少有效主机名")
    if "\\" in url or any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in url):
        raise ValueError("API base URL contains invalid characters / API 地址包含非法字符")
    try:
        parsed = httpx.URL(url)
    except httpx.InvalidURL as exc:
        raise ValueError("API base URL is invalid / API 地址格式无效") from exc
    if parsed.scheme.lower() not in {"http", "https"}:
        raise ValueError("API base URL must start with http(s):// / API 地址必须以 http(s):// 开头")
    if parsed.userinfo or parsed.query or parsed.fragment:
        raise ValueError("API base URL must not contain userinfo, query or fragment / API 地址不能包含认证信息、查询参数或片段")
    return parsed


def redact_secret(text: Any, secret: str | None) -> str:
    value = str(text or "")
    key = str(secret or "").strip()
    if key and key != "none":
        value = value.replace(key, "[redacted]")
    return value


def validate_base_url(base_url: str) -> str:
    """Validate API base URL with httpx.URL and block cloud metadata / link-local addresses."""
    parsed = _parse_api_url(base_url)
    host = (parsed.host or "").strip().lower().rstrip(".")
    if not host:
        raise ValueError("API base URL must include a valid host / API 地址缺少有效主机名")
    if host in _BLOCKED_METADATA_HOSTS:
        raise ValueError("Metadata service address is not allowed / 不允许访问云元数据服务地址")
    bare_host = host.split("%", 1)[0]
    try:
        ip = ipaddress.ip_address(bare_host)
    except ValueError:
        ip = _parse_nonstandard_ipv4(bare_host)
    if ip is not None and _is_blocked_ip(ip):
        raise ValueError("Link-local or metadata address is not allowed / 不允许访问链路本地或元数据地址")
    return str(parsed).rstrip("/")


def resolve_api_key(explicit_key: Any, base_url: str = "") -> str:
    """Use explicit key, or fall back to OPENAI_API_KEY."""
    return str(explicit_key or "").strip() or str(os.environ.get("OPENAI_API_KEY") or "").strip() or "none"


def validate_config(payload: dict[str, Any]) -> ApiConfig:
    base_url = validate_base_url(payload.get("base_url") or "")
    api_key = resolve_api_key(payload.get("api_key"), base_url)
    model = str(payload.get("model") or "").strip()
    if not model:
        raise ValueError("Model name is required / 请填写模型名称")
    prompt = str(payload.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("Prompt is required / 请填写提示词")
    protocol = str(payload.get("protocol") or PROTOCOL_CHAT).strip()
    if protocol not in PROTOCOLS:
        raise ValueError("Invalid API protocol / 无效的接口协议")
    def number(key, default, low, high):
        raw = payload.get(key)
        if raw in (None, ""):
            value = float(default)
        elif isinstance(raw, bool):
            raise ValueError(f"Invalid {key} / 参数 {key} 无效")
        else:
            try:
                value = float(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid {key} / 参数 {key} 无效") from exc
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"Invalid {key} / 参数 {key} 超出范围")
        return value

    extra = payload.get("extra_body") or {}
    if isinstance(extra, str):
        extra = json.loads(extra)
    if not isinstance(extra, dict):
        raise ValueError("Extra body must be a JSON object / 附加请求参数必须是 JSON 对象")
    jpeg = payload.get("jpeg_quality")
    top_p_raw = payload.get("top_p")
    return ApiConfig(
        base_url=base_url,
        api_key=api_key,
        model=model,
        prompt=prompt,
        protocol=protocol,
        max_edge=_clamp_int(payload.get("max_edge"), 1536, 0, 65536),
        concurrency=_clamp_int(payload.get("concurrency"), 1, MIN_CONCURRENCY, MAX_CONCURRENCY),
        max_tokens=_clamp_int(payload.get("max_tokens"), DEFAULT_MAX_TOKENS, 1, 1048576),
        temperature=number("temperature", DEFAULT_TEMPERATURE, 0, 2),
        timeout=number("timeout", DEFAULT_TIMEOUT, .1, 86400),
        top_p=None if top_p_raw in (None, "") else number("top_p", .95, 0, 1),
        max_retries=_clamp_int(payload.get("max_retries"), MAX_RETRIES, 0, 100),
        jpeg_quality=None if jpeg in {None, ""} else int(number("jpeg_quality", 90, 1, 100)),
        extra_body=extra,
    )


_PROTOCOL_PATHS = {
    PROTOCOL_CHAT: "/chat/completions",
    PROTOCOL_RESPONSES: "/responses",
    PROTOCOL_ANTHROPIC: "/messages",
}


def request_url(base_url: str, protocol: str) -> str:
    url = base_url.rstrip("/")
    path = _PROTOCOL_PATHS.get(protocol, _PROTOCOL_PATHS[PROTOCOL_CHAT])
    if not url.endswith(path):
        url += path
    return url


def _auth_headers(api_key: str, protocol: str) -> dict[str, str]:
    if protocol == PROTOCOL_ANTHROPIC:
        return {"x-api-key": api_key, "anthropic-version": ANTHROPIC_VERSION}
    return {"Authorization": f"Bearer {api_key}"}


def _request_options(payload: dict, config: ApiConfig) -> dict:
    if config.top_p is not None:
        payload["top_p"] = config.top_p
    return payload | config.extra_body


def _build_payload(config: ApiConfig, data_url: str) -> dict[str, Any]:
    if config.protocol == PROTOCOL_ANTHROPIC:
        # data_url is "data:image/jpeg;base64,<...>"; Anthropic wants raw base64.
        image_data = data_url.split(",", 1)[1] if "," in data_url else data_url
        return _request_options({
            "model": config.model,
            "max_tokens": config.max_tokens,
            "temperature": config.temperature,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": data_url.split(":", 1)[1].split(";", 1)[0], "data": image_data},
                        },
                        {"type": "text", "text": config.prompt},
                    ],
                }
            ],
        }, config)
    if config.protocol == PROTOCOL_RESPONSES:
        return _request_options({
            "model": config.model,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": config.prompt},
                        {"type": "input_image", "image_url": data_url},
                    ],
                }
            ],
            "max_output_tokens": config.max_tokens,
            "temperature": config.temperature,
        }, config)
    return _request_options({
        "model": config.model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": config.prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
        "max_tokens": config.max_tokens,
        "temperature": config.temperature,
        "stream": False,
    }, config)


def models_url(base_url: str) -> str:
    url = base_url.rstrip("/")
    if not url.endswith("/models"):
        url += "/models"
    return url


def create_client(config: ApiConfig) -> httpx.Client:
    import httpx

    return httpx.Client(timeout=config.timeout, follow_redirects=True)


def _error_text(response, key: str, limit: int = 300) -> str:
    return redact_secret(response.text, key)[:limit]


def encode_image(image: Image.Image, max_edge: int, jpeg_quality: int | None = 90) -> str:
    """Honor image orientation, resize and encode the request copy."""
    from PIL import Image, ImageOps

    oriented = ImageOps.exif_transpose(image)
    work = flatten_to_white(oriented)
    if work is not oriented:
        oriented.close()
    width, height = work.size
    longest = max(width, height)
    if max_edge > 0 and longest > max_edge:
        scale = max_edge / longest
        resized = work.resize((max(1, round(width * scale)), max(1, round(height * scale))), Image.LANCZOS)
        work.close()
        work = resized
    buffer = io.BytesIO()
    if jpeg_quality is None:
        work.save(buffer, format="PNG")
    else:
        work.save(buffer, format="JPEG", quality=jpeg_quality)
    work.close()
    return ("data:image/png;base64," if jpeg_quality is None else "data:image/jpeg;base64,") + base64.b64encode(buffer.getvalue()).decode("ascii")


def parse_response_text(text: str) -> dict:
    from tools.caption_images_moss import extract_json_object, validate_response
    result = extract_json_object(text)
    validate_response(result)
    return result


def _extract_content(body: dict[str, Any], protocol: str = PROTOCOL_CHAT) -> str:
    if protocol == PROTOCOL_ANTHROPIC:
        parts = [
            str(block.get("text") or "")
            for block in body.get("content") or []
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        if parts:
            return "".join(parts).strip()
        raise ApiTransientError("Response has no text content / 响应中没有文本内容")
    if protocol == PROTOCOL_RESPONSES:
        output_text = body.get("output_text")
        if output_text:
            return str(output_text).strip()
        parts = []
        for item in body.get("output") or []:
            if not isinstance(item, dict) or item.get("type") != "message":
                continue
            for block in item.get("content") or []:
                if isinstance(block, dict) and block.get("type") == "output_text":
                    parts.append(str(block.get("text") or ""))
        if parts:
            return "".join(parts).strip()
        raise ApiTransientError("Response has no output text / 响应中没有输出文本")
    choices = body.get("choices") or []
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ApiTransientError("Response has no choices / 响应中没有 choices")
    message = choices[0].get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, list):
        content = "".join(
            str(block.get("text") or "") for block in content if isinstance(block, dict)
        )
    return str(content or "").strip()


def _retry_delay(attempt: int, retry_after: str = "") -> float:
    if retry_after:
        try:
            wait = float(retry_after)
            if math.isfinite(wait) and wait >= 0:
                return min(wait, 60.0)
        except ValueError:
            pass
    return min(2.0 * (2 ** attempt), 30.0)


def _sleep_with_cancel(delay: float, cancel_event: threading.Event | None) -> None:
    if cancel_event is not None:
        if cancel_event.wait(delay):
            raise InterruptedError("cancelled")
    else:
        time.sleep(delay)


def interrogate(
    config: ApiConfig,
    image: Image.Image,
    client: httpx.Client | None = None,
    cancel_event: threading.Event | None = None,
    metadata: dict | None = None,
) -> tuple[dict, str]:
    """Return the validated MOSS JSON and original response text."""
    import httpx

    data_url = encode_image(image, config.max_edge, config.jpeg_quality)
    payload = _build_payload(config, data_url)
    headers = _auth_headers(config.api_key, config.protocol)
    own_client = client is None
    http_client = client or create_client(config)
    last_error: Exception = ApiTransientError("Request failed / 请求失败")
    try:
        for attempt in range(config.max_retries + 1):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("cancelled")
            try:
                response = http_client.post(request_url(config.base_url, config.protocol), json=payload, headers=headers)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = ApiTransientError(f"Network error: {type(exc).__name__}")
            else:
                status = response.status_code
                if status in (401, 403):
                    raise ApiAuthError(f"HTTP {status}: {_error_text(response, config.api_key)}")
                if status == 429 or status >= 500:
                    last_error = ApiTransientError(f"HTTP {status}: {_error_text(response, config.api_key)}")
                    if attempt < config.max_retries:
                        _sleep_with_cancel(_retry_delay(attempt, response.headers.get("Retry-After", "")), cancel_event)
                    continue
                if status >= 400:
                    raise ApiBadRequestError(f"HTTP {status}: {_error_text(response, config.api_key)}")
                try:
                    body = response.json()
                    raw = _extract_content(body, config.protocol)
                    parsed = parse_response_text(raw)
                except Exception as exc:
                    last_error = ApiTransientError(f"Malformed response / 响应格式无效: {redact_secret(str(exc), config.api_key)[:200]}")
                else:
                    if raw and parsed:
                        if metadata is not None:
                            choices = body.get("choices")
                            first_choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
                            metadata.update(
                                usage=body.get("usage"),
                                finish_reason=first_choice.get("finish_reason") or body.get("stop_reason"),
                                attempts=attempt + 1,
                            )
                        return parsed, raw
                    last_error = ApiTransientError("Empty response from model / 模型返回为空")
            if attempt < config.max_retries:
                _sleep_with_cancel(_retry_delay(attempt), cancel_event)
        raise last_error
    finally:
        if own_client:
            http_client.close()


def list_models(
    base_url: str,
    api_key: str,
    protocol: str = PROTOCOL_CHAT,
    timeout: float = 30.0,
) -> list[str]:
    """Probe GET {base_url}/models to verify connectivity and auth.

    Anthropic's /v1/models answers with the same {"data": [{"id": ...}]}
    shape, so one parser covers all protocols.
    """
    base = validate_base_url(base_url)
    key = api_key.strip()
    if not key:
        raise ValueError("API key is required / 请填写 API 密钥")
    import httpx

    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        try:
            response = client.get(models_url(base), headers=_auth_headers(key, protocol))
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise ApiTransientError(f"Network error: {type(exc).__name__}") from exc
    if response.status_code in (401, 403):
        raise ApiAuthError(f"HTTP {response.status_code}: {_error_text(response, key)}")
    if response.status_code >= 400:
        raise ApiBadRequestError(f"HTTP {response.status_code}: {_error_text(response, key)}")
    try:
        data = response.json().get("data") or []
    except Exception as exc:
        raise ApiTransientError(f"Malformed response: {type(exc).__name__}") from exc
    return sorted(str(item["id"]) for item in data if isinstance(item, dict) and item.get("id"))
