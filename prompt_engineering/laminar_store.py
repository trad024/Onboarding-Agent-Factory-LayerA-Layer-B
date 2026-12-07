"""Laminar connection, trace export, and result lookup for the prompt lab."""
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).parent
SPAN_NAME = "prompt-lab-groq-attempt"


class LaminarError(RuntimeError):
    """Raised when Laminar cannot be initialized, queried, or flushed."""


def _setting(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    if value:
        return value
    env_file = HERE / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            key, sep, value = line.strip().partition("=")
            if sep and key.strip() == name and value.strip():
                return value.strip().strip("\"'")
    return default


def initialize():
    """Initialize the SDK for the local self-hosted Laminar instance."""
    key = _setting("LMNR_PROJECT_API_KEY")
    if not key:
        raise LaminarError("Set LMNR_PROJECT_API_KEY in the environment or .env file.")

    base_url = _setting("LMNR_BASE_URL", "http://localhost") or "http://localhost"
    parsed = urlsplit(base_url)
    if not parsed.scheme or not parsed.hostname or parsed.port is not None:
        raise LaminarError("LMNR_BASE_URL must be a scheme and host only; set LMNR_HTTP_PORT separately.")
    http_port = int(_setting("LMNR_HTTP_PORT", "8000") or "8000")
    grpc_port = int(_setting("LMNR_GRPC_PORT", "8001") or "8001")

    try:
        from lmnr import Laminar
    except ImportError as e:
        raise LaminarError("Laminar SDK missing. Install it with: pip install -r requirements.txt") from e

    Laminar.initialize(
        project_api_key=key,
        base_url=base_url,
        http_port=http_port,
        grpc_port=grpc_port,
        instruments=set(),
    )
    return Laminar


def flush(Laminar) -> None:
    """Wait for spans to reach the exporter; fail closed if export failed."""
    try:
        flushed = Laminar.force_flush()
    except Exception as e:
        raise LaminarError(f"Could not flush traces to Laminar: {e}") from e
    if flushed is False:
        raise LaminarError("Laminar did not confirm trace delivery; stopping to avoid losing results.")


def query(sql: str) -> list[dict]:
    """Run a read-only SQL query through the project's Laminar API."""
    key = _setting("LMNR_PROJECT_API_KEY")
    if not key:
        raise LaminarError("Set LMNR_PROJECT_API_KEY in the environment or .env file.")
    base_url = _setting("LMNR_BASE_URL", "http://localhost") or "http://localhost"
    http_port = _setting("LMNR_HTTP_PORT", "8000") or "8000"
    parsed = urlsplit(base_url)
    if not parsed.scheme or not parsed.hostname or parsed.port is not None or parsed.path not in ("", "/"):
        raise LaminarError("LMNR_BASE_URL must be a scheme and host only; set LMNR_HTTP_PORT separately.")
    endpoint = f"{parsed.scheme}://{parsed.netloc}:{http_port}/v1/sql/query"

    body = json.dumps({"query": sql, "parameters": {}}).encode("utf-8")
    request = urllib.request.Request(endpoint, body, {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    })
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            result = json.loads(response.read())
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")[:500]
        raise LaminarError(f"Laminar SQL query failed ({e.code}): {detail}") from e
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
        raise LaminarError(f"Could not query Laminar at {endpoint}: {e}") from e
    rows = result.get("data")
    if not isinstance(rows, list):
        raise LaminarError("Laminar SQL API returned an unexpected response (expected a data array).")
    return rows


def _json_value(value):
    if isinstance(value, (dict, list)):
        return value
    if not isinstance(value, str):
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return None


def recorded_answers() -> dict[tuple[str, str], dict]:
    """Return the latest successful prompt-lab result for each version and ID."""
    rows = query(
        "SELECT input, output FROM spans "
        f"WHERE name = '{SPAN_NAME}' ORDER BY start_time DESC LIMIT 50000"
    )
    answers = {}
    for row in rows:
        span_input = _json_value(row.get("input"))
        span_output = _json_value(row.get("output"))
        if not isinstance(span_input, dict) or not isinstance(span_output, dict):
            continue
        if span_input.get("kind") != "answer_attempt" or span_output.get("status") != "success":
            continue
        version, meeting_id = span_input.get("version"), str(span_input.get("meeting_id", ""))
        answer = span_output.get("answer")
        if version and meeting_id and isinstance(answer, dict):
            answers.setdefault((version, meeting_id), {
                "version": version,
                "id": int(meeting_id) if meeting_id.isdigit() else meeting_id,
                "model": span_input.get("model"),
                "prompt_sha": span_input.get("prompt_sha"),
                **span_input.get("settings", {}),
                **answer,
            })
    return answers
