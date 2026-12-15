"""最小化的 OpenAI 兼容对话接口封装（只依赖标准库）。

参数从环境变量读取，避免把凭据写进仓库：
    LLM_BASE_URL   默认 https://maas.qianwenaiapi.com/compatible-mode/v1
    QWEN_API_KEY   接口密钥

调用方只拿到文本、耗时和 token 用量，便于把"模型耗时"和"真实评估耗时"放在
同一张表里比较。
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Dict, List, Optional

DEFAULT_BASE_URL = "https://maas.qianwenaiapi.com/compatible-mode/v1"
API_KEY_ENV = "QWEN_API_KEY"


def base_url() -> str:
    return os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL).rstrip("/")


def have_key() -> bool:
    return bool(os.environ.get(API_KEY_ENV))


def chat(
    messages: List[Dict[str, str]],
    model: str,
    temperature: float = 0.2,
    max_tokens: int = 900,
    timeout: float = 300.0,
    retries: int = 2,
    extra: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    key = os.environ.get(API_KEY_ENV)
    if not key:
        raise RuntimeError(f"environment variable {API_KEY_ENV} is not set")
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if extra:
        payload.update(extra)
    data = json.dumps(payload).encode("utf-8")
    url = base_url() + "/chat/completions"
    last: Optional[Exception] = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer " + key,
            },
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            latency = time.perf_counter() - t0
            if body.get("success") is True and "choices" not in body:
                body = body["data"]
            choice = body["choices"][0]["message"]
            return {
                "text": choice.get("content") or "",
                "latency_s": latency,
                "usage": body.get("usage", {}),
                "model": body.get("model", model),
                "finish_reason": body["choices"][0].get("finish_reason"),
            }
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:400]
            last = RuntimeError(f"HTTP {e.code}: {detail}")
        except Exception as e:  # 网络或解析错误
            last = e
        if attempt < retries:
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"chat failed after {retries + 1} attempts: {last}")