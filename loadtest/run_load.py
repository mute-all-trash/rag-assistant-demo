from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import httpx

PROFILES = {
    "baseline": {"rate": 0.5, "duration": 60.0, "abort": False, "description": "30 requests per minute"},
    "burst": {"rate": 2.0, "duration": 30.0, "abort": False, "description": "120 requests per minute for 30 seconds"},
    "abort": {"rate": 1.0, "duration": 15.0, "abort": True, "description": "client disconnects after first token"},
}


@dataclass
class RequestResult:
    index: int
    http_status: int
    error_code: str | None = None
    first_event_ms: float | None = None
    ttft_ms: float | None = None
    total_ms: float | None = None
    queue_position: int | None = None
    done_status: str | None = None
    fallback: bool = False
    aborted: bool = False
    error: str | None = None
    tokens: list[str] = field(default_factory=list)


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return round(ordered[int(position)], 2)
    weight = position - lower
    return round(ordered[lower] * (1 - weight) + ordered[upper] * weight, 2)


async def run_request(client: httpx.AsyncClient, base_url: str, run_id: str, index: int, abort_after_first_token: bool, timeout: float) -> RequestResult:
    started = time.perf_counter()
    result = RequestResult(index=index, http_status=0)
    payload = {
        "request_id": f"load-{run_id}-{index}",
        "session_id": f"load-session-{run_id}-{index}",
        "message": "Сколько заявок в месяц входит в тариф Team?",
    }
    try:
        async with client.stream("POST", f"{base_url}/api/chat", json=payload, timeout=timeout) as response:
            result.http_status = response.status_code
            if response.status_code != 200:
                body = await response.aread()
                try:
                    result.error_code = json.loads(body.decode("utf-8")).get("error", f"http_{response.status_code}")
                except Exception:
                    result.error_code = f"http_{response.status_code}"
                result.total_ms = round((time.perf_counter() - started) * 1000, 2)
                return result
            async for line in response.aiter_lines():
                if not line.startswith("data: "):
                    continue
                event = json.loads(line[6:])
                if result.first_event_ms is None:
                    result.first_event_ms = round((time.perf_counter() - started) * 1000, 2)
                kind = event.get("type")
                if kind == "queue":
                    result.queue_position = event.get("position")
                elif kind == "token":
                    if result.ttft_ms is None:
                        result.ttft_ms = round((time.perf_counter() - started) * 1000, 2)
                    result.tokens.append(event.get("text", ""))
                    if abort_after_first_token:
                        result.aborted = True
                        result.total_ms = round((time.perf_counter() - started) * 1000, 2)
                        return result
                elif kind == "done":
                    result.done_status = event.get("status")
                    result.fallback = bool(event.get("fallback"))
            result.total_ms = round((time.perf_counter() - started) * 1000, 2)
    except httpx.HTTPError as exc:
        result.error = f"{type(exc).__name__}: {exc}"
        result.total_ms = round((time.perf_counter() - started) * 1000, 2)
    return result


def summarize(results: list[RequestResult], profile: dict, params: dict) -> dict:
    ok = [item for item in results if item.http_status == 200]
    status_429 = [item for item in results if item.http_status == 429]
    other_errors = [item for item in results if item.http_status not in (200, 429) or item.error]
    ttft = [item.ttft_ms for item in ok if item.ttft_ms is not None]
    totals = [item.total_ms for item in results if item.total_ms is not None]
    first_events = [item.first_event_ms for item in ok if item.first_event_ms is not None]
    done_ok = [item for item in ok if item.done_status in ("completed", "fallback", "step_limit")]
    aborted = [item for item in ok if item.aborted]
    fallback = [item for item in results if item.fallback]
    errors_by_code: dict[str, int] = {}
    for item in results:
        code = item.error_code or item.error
        if code:
            errors_by_code[code] = errors_by_code.get(code, 0) + 1
    return {
        "profile": profile,
        "params": params,
        "total_requests": len(results),
        "http_200": len(ok),
        "http_429": len(status_429),
        "other_errors": len(other_errors),
        "done_ok": len(done_ok),
        "aborted": len(aborted),
        "fallback_done": len(fallback),
        "errors_by_code": errors_by_code,
        "first_event_ms": {"p50": percentile(first_events, 0.5), "p95": percentile(first_events, 0.95), "max": max(first_events) if first_events else None},
        "ttft_ms": {"p50": percentile(ttft, 0.5), "p95": percentile(ttft, 0.95), "max": max(ttft) if ttft else None},
        "total_ms": {"p50": percentile(totals, 0.5), "p95": percentile(totals, 0.95), "max": max(totals) if totals else None},
    }


async def run_profile(args) -> dict:
    profile = dict(PROFILES[args.profile])
    rate = args.rate if args.rate is not None else profile["rate"]
    duration = args.duration if args.duration is not None else profile["duration"]
    abort = profile["abort"] or args.abort_after_first_token
    if args.requests is not None:
        count = args.requests
        schedule = [index / rate for index in range(count)]
    else:
        count = max(1, int(duration * rate))
        schedule = [index / rate for index in range(count) if index / rate < duration]

    run_id = uuid.uuid4().hex[:8]
    limits = httpx.Limits(max_connections=max(20, count + 5), max_keepalive_connections=max(20, count + 5))
    async with httpx.AsyncClient(limits=limits, timeout=httpx.Timeout(args.timeout, connect=5.0)) as client:
        tasks: list[asyncio.Task] = []
        start = time.perf_counter()
        for index, arrival in enumerate(schedule):
            delay = arrival - (time.perf_counter() - start)
            if delay > 0:
                await asyncio.sleep(delay)
            tasks.append(asyncio.create_task(run_request(client, args.base_url, run_id, index, abort, args.timeout)))
        results = await asyncio.gather(*tasks)

    params = {"rate_rps": rate, "requests_per_minute": round(rate * 60, 2), "duration_seconds": duration, "count": len(schedule), "abort_after_first_token": abort}
    summary = summarize(list(results), args.profile, params)
    summary["measured_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    summary["base_url"] = args.base_url
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="SSE load generator for Polka assistant")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--profile", choices=sorted(PROFILES), default="baseline")
    parser.add_argument("--rate", type=float, default=None, help="requests per second, overrides profile")
    parser.add_argument("--duration", type=float, default=None, help="seconds, overrides profile")
    parser.add_argument("--requests", type=int, default=None, help="send exactly N requests, overrides duration")
    parser.add_argument("--abort-after-first-token", action="store_true")
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--label", default="python-httpx")
    args = parser.parse_args()

    summary = asyncio.run(run_profile(args))
    summary["runner"] = args.label
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
