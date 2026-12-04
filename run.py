"""Run prompt versions on the fixed inputs and save every raw answer.

python run.py v1 --limit 5      # pilot: first 5 meetings only
python run.py v1 v2 v3 v4 v5    # all 20 meetings + the injection test document

Answers go to results/<version>/<id>.json. Existing answers made with the same prompt
text are skipped, so an interrupted run continues where it stopped.
Uses only the standard library. Reads GROQ_API_KEY from the environment or a .env file.
"""
import argparse
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
MODEL = "qwen/qwen3.8-27b"
URL = "https://api.groq.com/openai/v1/chat/completions"
SETTINGS = {"temperature": 0, "max_tokens": 2048}
MIN_TOKENS_LEFT = 3500  # wait for the per-minute token window to refill below this


def api_key() -> str:
    if os.environ.get("GROQ_API_KEY"):
        return os.environ["GROQ_API_KEY"]
    for env in (HERE / ".env", HERE.parent / "meeting_data" / ".env"):
        if env.exists():
            for line in env.read_text(encoding="utf-8-sig").splitlines():
                key, sep, value = line.strip().partition("=")
                if sep and key.strip() == "GROQ_API_KEY" and value.strip():
                    return value.strip().strip("\"'")
    raise SystemExit("Set GROQ_API_KEY or put it in a .env file.")


def seconds(text: str) -> float:
    """Groq reset headers look like '1m26.4s', '585ms' or '7.2s'."""
    total, number = 0.0, ""
    i = 0
    while i < len(text):
        c = text[i]
        if c.isdigit() or c == ".":
            number += c
        elif text.startswith("ms", i):
            total += float(number or 0) / 1000; number = ""; i += 1
        elif c in "hms":
            total += float(number or 0) * {"h": 3600, "m": 60, "s": 1}[c]; number = ""
        i += 1
    return total


def ask(prompt: str, key: str) -> dict:
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}], **SETTINGS}).encode()
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "prompt-lab"}
    for attempt in range(6):
        started = time.monotonic()
        try:
            with urllib.request.urlopen(urllib.request.Request(URL, body, headers), timeout=120) as r:
                data = json.loads(r.read())
                left = int(r.headers.get("x-ratelimit-remaining-tokens", MIN_TOKENS_LEFT))
                if left < MIN_TOKENS_LEFT:
                    time.sleep(seconds(r.headers.get("x-ratelimit-reset-tokens", "10s")) + 1)
                return {"output": data["choices"][0]["message"]["content"],
                        "finish_reason": data["choices"][0].get("finish_reason"),
                        "usage": data.get("usage", {}),
                        "latency_s": round(time.monotonic() - started, 2)}
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503) or attempt == 5:
                raise SystemExit(f"API error {e.code}: {e.read().decode()[:300]}")
            wait = float(e.headers.get("retry-after") or 20) + 1
            print(f"  {e.code}, waiting {wait:.0f}s", flush=True)
            time.sleep(wait)
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == 5:
                raise
            print(f"  network error ({e}), retrying", flush=True)
            time.sleep(10)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("versions", nargs="+")
    parser.add_argument("--limit", type=int, help="only the first N meetings, no injection test")
    args = parser.parse_args()

    meetings = [json.loads(l) for l in (HERE / "data" / "gold.jsonl").read_text(encoding="utf-8").splitlines() if l]
    if args.limit:
        meetings = meetings[:args.limit]
    else:
        meetings.append(json.loads((HERE / "data" / "injection_test.json").read_text(encoding="utf-8")))
    key = api_key()

    for version in args.versions:
        template = (HERE / "prompts" / f"{version}.txt").read_text(encoding="utf-8")
        prompt_sha = hashlib.sha256(template.encode()).hexdigest()[:12]
        out_dir = HERE / "results" / version
        out_dir.mkdir(parents=True, exist_ok=True)
        for m in meetings:
            path = out_dir / f"{m['id']}.json"
            if path.exists() and json.loads(path.read_text(encoding="utf-8")).get("prompt_sha") == prompt_sha:
                continue
            answer = ask(template.replace("{transcript}", m["transcript"]), key)
            record = {"version": version, "id": m["id"], "model": MODEL, **SETTINGS, "prompt_sha": prompt_sha, **answer}
            path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"{version} meeting {m['id']}: {answer['usage'].get('total_tokens')} tokens, "
                  f"{answer['latency_s']}s", flush=True)


if __name__ == "__main__":
    assert seconds("1m26.4s") == 86.4 and seconds("585ms") == 0.585 and seconds("7s") == 7
    main()
