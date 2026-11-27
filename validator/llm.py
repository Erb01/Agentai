"""Small HTTP clients with bounded retries, schema validation and no key logging."""

import json
import hashlib
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, TypeVar
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class Settings:
    provider: str
    model: str
    key: str
    base_url: str
    timeout: float
    retries: int
    interval: float
    max_chars: int
    extraction_chars: int
    batch_size: int
    context: int

    @classmethod
    def from_env(cls) -> "Settings":
        provider = os.getenv("LLM_PROVIDER", "gemini").lower()
        if provider not in {"gemini", "ollama"}:
            raise ValueError("LLM_PROVIDER должен быть gemini или ollama.")
        key = os.getenv("GEMINI_API_KEY", "").strip()
        if provider == "gemini" and (not key or key.startswith(("your_", "YOUR_", "<"))):
            raise ValueError("Добавьте GEMINI_API_KEY в .env или выберите LLM_PROVIDER=ollama.")
        model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite") if provider == "gemini" else os.getenv("OLLAMA_MODEL", "qwen3:8b")
        if not re.fullmatch(r"[A-Za-z0-9_.:/-]+", model):
            raise ValueError("Недопустимое имя модели.")
        base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        parsed = urlparse(base)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("OLLAMA_BASE_URL должен быть HTTP(S) URL без паролей и query-параметров.")
        result = cls(provider, model, key, base,
                     float(os.getenv("LLM_TIMEOUT", "240")), int(os.getenv("LLM_RETRIES", "3")),
                     float(os.getenv("LLM_MIN_INTERVAL", "5")), int(os.getenv("MAX_DOCUMENT_CHARS", "100000")),
                     int(os.getenv("EXTRACTION_BATCH_CHARS", "7000")), int(os.getenv("REVIEW_BATCH_SIZE", "5")),
                     int(os.getenv("OLLAMA_CONTEXT", "32768")))
        if not (1 <= result.retries <= 6 and 1 <= result.timeout <= 1800 and 0 <= result.interval <= 60
                and 1000 <= result.max_chars <= 500000 and 500 <= result.extraction_chars <= 20000
                and 1 <= result.batch_size <= 15 and 4096 <= result.context <= 262144):
            raise ValueError("Параметры .env выходят за допустимые пределы; см. README.")
        return result


class LLMError(RuntimeError):
    pass


class Client:
    def __init__(self, settings: Settings, log: Callable[[str], None] = print,
                 cache_dir: Path | None = None, resume: bool = False, fingerprint: str = "",
                 compatible_fingerprints: tuple[str, ...] = ()):
        self.settings = settings
        self.http = httpx.Client(timeout=settings.timeout, follow_redirects=False)
        self.log = log
        self.last_call = 0.0
        self.calls: list[dict] = []
        self.cache_dir, self.resume, self.fingerprint = cache_dir, resume, fingerprint
        self.compatible_fingerprints = compatible_fingerprints

    def close(self) -> None:
        self.http.close()

    def _request(self, system: str, prompt: str, schema: dict) -> tuple[str, dict]:
        s = self.settings
        wait = s.interval - (time.monotonic() - self.last_call)
        if wait > 0:
            time.sleep(wait)
        self.last_call = time.monotonic()
        if s.provider == "gemini":
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{s.model}:generateContent"
            response = self.http.post(url, headers={"x-goog-api-key": s.key}, json={
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"responseMimeType": "application/json", "responseJsonSchema": schema,
                                     "maxOutputTokens": 24000},
            })
        else:
            # No truncation: reject a clearly inadequate configured context before requesting.
            # Conservative bound for multilingual text, schemas and output budget.
            if (len(system) + len(prompt) + len(json.dumps(schema))) // 2 + 12000 > s.context:
                raise LLMError("Контекст Ollama слишком мал. Увеличьте OLLAMA_CONTEXT или уменьшите размер пакета.")
            response = self.http.post(f"{s.base_url}/api/chat", json={
                "model": s.model, "stream": False, "format": schema,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                "options": {"temperature": 0, "num_ctx": s.context, "num_predict": 20000},
            })
        if response.status_code >= 400:
            code = response.status_code
            # Never expose response body/URL; third-party servers may echo credentials.
            if code in {401, 403}:
                raise LLMError(f"HTTP {code}: проверьте ключ, доступ к модели и регион.")
            if code == 404:
                raise LLMError("HTTP 404: модель или API endpoint недоступны; проверьте конфигурацию.")
            if code not in {408, 429, 500, 502, 503, 504}:
                raise LLMError(f"HTTP {code}: API отклонил запрос. Проверьте поддержку JSON Schema моделью.")
            raise httpx.HTTPStatusError(f"HTTP {code}", request=response.request, response=response)
        data = response.json()
        if s.provider == "gemini":
            candidates = data.get("candidates", [])
            if not candidates or candidates[0].get("finishReason") != "STOP":
                raise ValueError("Модель заблокировала или не завершила ответ; уменьшите пакет.")
            text = "".join(p.get("text", "") for p in candidates[0].get("content", {}).get("parts", []) if not p.get("thought"))
            meta = {"model": data.get("modelVersion", s.model), "usage": data.get("usageMetadata", {})}
        else:
            if not data.get("done") or data.get("done_reason") == "length":
                raise ValueError("Ollama не завершила ответ; уменьшите пакет.")
            text = data["message"]["content"]
            meta = {"model": data.get("model", s.model), "usage": {
                "prompt_tokens": data.get("prompt_eval_count"), "output_tokens": data.get("eval_count")}}
        return text, meta

    def ask(self, stage: str, system: str, prompt: str, contract: type[T], validate: Callable[[T], None]) -> T:
        def digest_for(fingerprint: str) -> str:
            return hashlib.sha256(json.dumps([fingerprint, self.settings.provider, self.settings.model,
                                             self.settings.base_url, self.settings.context, system, prompt,
                                             contract.model_json_schema()], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        digest = digest_for(self.fingerprint)
        cache = self.cache_dir / f"{digest}.json" if self.cache_dir else None
        candidates = [(self.fingerprint, cache)]
        if self.cache_dir:
            candidates.extend((fp, self.cache_dir / f"{digest_for(fp)}.json") for fp in self.compatible_fingerprints)
        for cached_version, candidate in candidates if self.resume else []:
            if not candidate or not candidate.is_file():
                continue
            try:
                saved = json.loads(candidate.read_text(encoding="utf-8"))
                result = contract.model_validate(saved["response"])
                validate(result)
                self.calls.append(dict(stage=stage, cached=True, cached_code_sha256=cached_version,
                                       validated=True, **saved["meta"]))
                self.log("  Использован проверенный результат предыдущего обращения к LLM.")
                return result
            except (ValueError, KeyError, TypeError):
                self.log("  Кеш не прошёл проверку; выполняется новый запрос.")
        correction = ""
        for attempt in range(1, self.settings.retries + 1):
            started = time.monotonic()
            meta: dict = {}
            try:
                raw, meta = self._request(system, prompt + correction, contract.model_json_schema())
                self.calls.append(dict(stage=stage, attempt=attempt, seconds=round(time.monotonic()-started, 2), **meta))
                # Some local models wrap even schema-constrained JSON in a code fence.
                raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
                result = contract.model_validate_json(raw)
                validate(result)
                self.calls[-1]["validated"] = True
                if cache:
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    temp = cache.with_suffix(".tmp")
                    temp.write_text(json.dumps(dict(response=result.model_dump(), meta=meta), ensure_ascii=False), encoding="utf-8")
                    temp.replace(cache)
                return result
            except LLMError:
                raise
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                if not meta:
                    self.calls.append(dict(stage=stage, attempt=attempt, seconds=round(time.monotonic()-started, 2), validated=False))
                else:
                    self.calls[-1]["validated"] = False
                if isinstance(exc, ValidationError):
                    # Do not echo model input values, only field paths and error types.
                    detail = "; ".join(f"{e['loc']}: {e['type']}" for e in exc.errors())[:1200]
                elif isinstance(exc, httpx.HTTPStatusError):
                    detail = f"HTTP {exc.response.status_code}"
                elif isinstance(exc, httpx.HTTPError):
                    detail = "Сетевая ошибка или таймаут"
                elif isinstance(exc, (KeyError, TypeError)):
                    detail = "Неожиданная структура API-ответа"
                else:
                    detail = str(exc)[:1200]
                if attempt == self.settings.retries:
                    raise LLMError(f"Этап {stage}: {detail}. Исчерпаны {attempt} попытки; отчёт не создан.") from None
                self.log(f"  Повтор {attempt}/{self.settings.retries}: {detail}")
                if not isinstance(exc, httpx.HTTPError):
                    correction += "\nИсправь ошибку структуры/ссылок и верни ПОЛНЫЙ ответ заново, " \
                                  "соблюдая также ВСЕ предыдущие замечания: " + detail
                else:
                    time.sleep(min(2 ** attempt, 30))
        raise AssertionError("unreachable")
