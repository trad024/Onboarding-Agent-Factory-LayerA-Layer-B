"""Run prompt versions on the fixed inputs and save every trace in Laminar.

python run.py v1 --limit 5      # pilot: first 5 meetings only
python run.py v1 v2 v3 v4 v5    # all 20 meetings + the injection test document

Successful answers and every API attempt are recorded in Laminar. Existing successful
traces made with the same prompt text are skipped, so an interrupted run resumes there.
Reads GROQ_API_KEY and LMNR_PROJECT_API_KEY from the environment or a .env file.
"""
import argparse
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from lmnr import Attributes

from laminar_store import LaminarError, SPAN_NAME, flush as flush_laminar, initialize as initialize_laminar, recorded_answers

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


def ask(prompt: str, key: str, Laminar, trace_input: dict, parent=None) -> dict:
    # parent: the run span's context. The flush between attempts drops the SDK's
    # implicit current span, so every attempt is attached to it explicitly.
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}], **SETTINGS}).encode()
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "prompt-lab"}
    for attempt in range(6):
        started = time.monotonic()
        failure = None
        answer = None
        retryable = False
        retry_wait = 0
        attempt_input = {"kind": "answer_attempt", **trace_input, "attempt": attempt + 1}
        try:
            with Laminar.start_as_current_span(name=SPAN_NAME, input=attempt_input, span_type="LLM",
                                                  parent_span_context=parent) as attempt_span:
                try:
                    with urllib.request.urlopen(urllib.request.Request(URL, body, headers), timeout=120) as r:
                        data = json.loads(r.read())
                        left = int(r.headers.get("x-ratelimit-remaining-tokens", MIN_TOKENS_LEFT))
                        answer = {"output": data["choices"][0]["message"]["content"],
                                  "finish_reason": data["choices"][0].get("finish_reason"),
                                  "usage": data.get("usage", {}),
                                  "latency_s": round(time.monotonic() - started, 2)}
                        usage = answer["usage"]
                        Laminar.set_span_attributes({
                            Attributes.PROVIDER: "groq",
                            Attributes.REQUEST_MODEL: MODEL,
                            Attributes.RESPONSE_MODEL: data.get("model", MODEL),
                            Attributes.INPUT_TOKEN_COUNT: usage.get("prompt_tokens", 0),
                            Attributes.OUTPUT_TOKEN_COUNT: usage.get("completion_tokens", 0),
                        })
                        if left < MIN_TOKENS_LEFT:
                            time.sleep(seconds(r.headers.get("x-ratelimit-reset-tokens", "10s")) + 1)
                except urllib.error.HTTPError as e:
                    detail = e.read().decode(errors="replace")[:1000]
                    failure = f"HTTP {e.code}: {detail}"
                    retryable = e.code in (429, 500, 502, 503) and attempt < 5
                    if retryable:
                        retry_wait = float(e.headers.get("retry-after") or 20) + 1
                except (urllib.error.URLError, TimeoutError) as e:
                    failure = f"Network error: {e}"
                    retryable = attempt < 5
                except Exception as e:
                    failure = f"{type(e).__name__}: {e}"

                if answer is not None:
                    attempt_span.set_output({"status": "success", "answer": answer})
                else:
                    attempt_span.set_output({"status": "retrying" if retryable else "failed",
                                             "error": failure,
                                             "latency_s": round(time.monotonic() - started, 2)})
            flush_laminar(Laminar)
        except urllib.error.HTTPError as e:
            # Defensive: exceptions thrown while leaving the SDK context must not
            # be mistaken for a Groq retry.
            raise LaminarError(f"Laminar tracing failed: {e}") from e
        if answer is not None:
            return answer
        if retryable:
            if failure.startswith("HTTP "):
                status = failure.split(":", 1)[0].removeprefix("HTTP ")
                print(f"  {status}, waiting {retry_wait:.0f}s", flush=True)
                time.sleep(retry_wait)
            else:
                print(f"  {failure}, retrying", flush=True)
                time.sleep(10)
            continue
        raise RuntimeError(failure or "Groq request failed")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("versions", nargs="+")
    parser.add_argument("--limit", type=int, help="only the first N meetings, no injection test")
    parser.add_argument("--force", action="store_true", help="re-run even if already recorded")
    args = parser.parse_args()

    meetings = [json.loads(l) for l in (HERE / "data" / "gold.jsonl").read_text(encoding="utf-8").splitlines() if l]
    if args.limit:
        meetings = meetings[:args.limit]
    else:
        injection_path = HERE / "data" / "injection_test.json"
        if injection_path.exists():
            meetings.append(json.loads(injection_path.read_text(encoding="utf-8")))
    key = api_key()
    try:
        Laminar = initialize_laminar()
        saved = recorded_answers()
    except LaminarError as e:
        raise SystemExit(str(e)) from e

    for version in args.versions:
        template = (HERE / "prompts" / f"{version}.txt").read_text(encoding="utf-8")
        prompt_sha = hashlib.sha256(template.encode()).hexdigest()[:12]
        for m in meetings:
            if not args.force and saved.get((version, str(m["id"])), {}).get("prompt_sha") == prompt_sha:
                continue
            prompt = template.replace("{transcript}", m["transcript"])
            record = {"version": version, "id": m["id"], "model": MODEL, **SETTINGS,
                      "prompt_sha": prompt_sha}
            try:
                with Laminar.start_as_current_span(
                    name="prompt-lab-run",
                    input={**record, "prompt": prompt, "transcript": m["transcript"]},
                ) as run_span:
                    try:
                        answer = ask(prompt, key, Laminar, {
                            "version": version, "meeting_id": str(m["id"]),
                            "prompt_sha": prompt_sha, "model": MODEL, "settings": SETTINGS,
                        }, Laminar.get_laminar_span_context())
                        run_span.set_output({"status": "success", **answer})
                    except Exception as e:
                        run_span.set_output({"status": "failed", "error": f"{type(e).__name__}: {e}"})
                        raise
                flush_laminar(Laminar)
            except LaminarError as e:
                raise SystemExit(str(e)) from e
            except Exception as e:
                # The child attempt has already been flushed. Flush the parent
                # too so its terminal failure is visible in the trace tree.
                try:
                    flush_laminar(Laminar)
                except LaminarError as trace_error:
                    raise SystemExit(str(trace_error)) from trace_error
                raise SystemExit(f"{version} meeting {m['id']} failed: {e}") from e
            print(f"{version} meeting {m['id']}: {answer['usage'].get('total_tokens')} tokens, "
                  f"{answer['latency_s']}s", flush=True)
            saved[(version, str(m["id"]))] = {**record, **answer}

    try:
        if Laminar.shutdown() is False:
            raise LaminarError("Laminar shutdown did not confirm trace delivery.")
    except Exception as e:
        raise SystemExit(f"Laminar shutdown failed: {e}") from e


if __name__ == "__main__":
    assert seconds("1m26.4s") == 86.4 and seconds("585ms") == 0.585 and seconds("7s") == 7
    main()
