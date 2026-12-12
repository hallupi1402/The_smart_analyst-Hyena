"""Common file formats, HTTP retries and matching rules for Hyena evaluations."""

import json
import math
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as file:
        for line_no, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def post_json(
    url: str,
    payload: dict[str, Any],
    timeout: int = 120,
    max_rate_limit_retries: int = 3,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")

    for attempt in range(max_rate_limit_retries + 1):
        request = Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            if exc.code != 429 or attempt >= max_rate_limit_retries:
                raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc

            try:
                error_payload = json.loads(body)
            except json.JSONDecodeError:
                error_payload = {}

            retry_after = int(error_payload.get("retry_after") or 60)
            wait_seconds = retry_after + 1
            print(
                f"Rate limit reached. Waiting {wait_seconds}s "
                f"before retry {attempt + 1}/{max_rate_limit_retries}..."
            )
            time.sleep(wait_seconds)
        except URLError as exc:
            raise RuntimeError(f"Cannot connect to {url}: {exc.reason}") from exc
        except TimeoutError as exc:
            raise RuntimeError(
                f"Request to {url} timed out after {timeout}s"
            ) from exc

    raise RuntimeError(f"Rate-limit retries exhausted for {url}")


def normalize_text(value: Any) -> str:
    text = str(value or "").lower()
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_number(value: str) -> str:
    value = normalize_text(value)
    value = value.replace("%", "")
    value = value.replace(",", ".")
    return value.strip()


def number_variants(value: str) -> set[str]:
    raw = normalize_text(value)
    normalized = normalize_number(value)
    variants = {raw, normalized}

    if "." in normalized:
        variants.add(normalized.replace(".", ","))
        variants.add(normalized.replace(".", ""))
    if "," in raw:
        variants.add(raw.replace(",", "."))
    if "." in raw:
        variants.add(raw.replace(".", ","))

    return {variant for variant in variants if variant}


def latency_percentiles(items: list[dict[str, Any]]) -> dict[str, float | None]:
    values = sorted(float(item["latency_ms"]) for item in items)
    if not values:
        return {"p50_latency_ms": None, "p95_latency_ms": None}

    def percentile(percent: float) -> float:
        index = (len(values) - 1) * percent
        low = math.floor(index)
        high = math.ceil(index)
        return round(values[low] + (values[high] - values[low]) * (index - low), 2)

    return {"p50_latency_ms": percentile(0.5), "p95_latency_ms": percentile(0.95)}


def write_outputs(
    reports_dir: Path,
    summary: dict[str, Any],
    evaluations: list[dict[str, Any]],
    config: dict[str, Any],
    *,
    kind: str = "retrieval",
) -> Path:
    run_id = datetime.now().strftime(f"{kind}_%Y%m%d_%H%M%S")
    run_dir = reports_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (run_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_jsonl(run_dir / "cases.jsonl", evaluations)
    write_jsonl(
        run_dir / "failures.jsonl",
        [
            item
            for item in evaluations
            if not item.get("excluded_from_retrieval_metrics", False) and not item["passed"]
        ],
    )
    return run_dir
