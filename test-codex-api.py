#!/usr/bin/env python3
"""
Test suite for the OpenAI Responses API (/v1/responses) endpoint — also known as the Codex API.

This endpoint is not part of the default kiro-gateway. It was implemented as a custom
addition for Codex Desktop/CLI compatibility and can be re-enabled by restoring
kiro/routes_codex.py and registering it in main.py.

Usage:
    python3 test-responses-api.py [--url http://localhost:8001] [--key changeme]

Tests:
    1. Basic streaming text response
    2. Non-streaming text response
    3. Multi-turn conversation (previous_response_id)
    4. Tool call (function calling)
    5. Instructions field (system prompt)
    6. Input as plain string
"""

import argparse
import json
import sys
import time
import urllib.request
import urllib.error

# ── Config ────────────────────────────────────────────────────────────────────

DEFAULT_URL = "http://localhost:8001"
DEFAULT_KEY = "changeme"
DEFAULT_MODEL = "claude-haiku-4.5"

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
SKIP = "\033[33mSKIP\033[0m"

results = []


# ── Helpers ───────────────────────────────────────────────────────────────────

def post(base_url: str, api_key: str, payload: dict, stream: bool = False):
    """POST to /v1/responses. Returns (status_code, body_or_events)."""
    url = f"{base_url}/v1/responses"
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            if stream:
                events = []
                for raw_line in resp:
                    line = raw_line.decode().rstrip("\n")
                    if line.startswith("data: "):
                        try:
                            events.append(json.loads(line[6:]))
                        except json.JSONDecodeError:
                            pass
                return resp.status, events
            else:
                return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode()
        try:
            return e.code, json.loads(body)
        except Exception:
            return e.code, body
    except Exception as e:
        return 0, str(e)


def record(name: str, passed: bool, detail: str = ""):
    tag = PASS if passed else FAIL
    print(f"  [{tag}] {name}" + (f" — {detail}" if detail else ""))
    results.append((name, passed))


def assert_eq(label, actual, expected):
    ok = actual == expected
    if not ok:
        print(f"         expected {expected!r}, got {actual!r}")
    return ok


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_streaming_basic(base_url, api_key):
    """Codex always streams. Verify SSE event sequence and text content."""
    print("\n[1] Streaming basic response")
    payload = {
        "model": DEFAULT_MODEL,
        "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Reply with exactly: hello world"}]}],
        "stream": True,
    }
    status, events = post(base_url, api_key, payload, stream=True)

    if status != 200:
        record("streaming basic", False, f"HTTP {status}: {events}")
        return

    event_types = [e.get("type") for e in events]

    # Required event sequence
    required = ["response.created", "response.output_item.added", "response.output_text.delta", "response.completed"]
    for et in required:
        record(f"  event present: {et}", et in event_types)

    # response.created must have response object with status in_progress
    created = next((e for e in events if e.get("type") == "response.created"), None)
    if created:
        resp_obj = created.get("response", {})
        record("  response.created has response.id", bool(resp_obj.get("id")))
        record("  response.created status=in_progress", resp_obj.get("status") == "in_progress")

    # Collect streamed text
    text = "".join(
        e.get("delta", "") for e in events if e.get("type") == "response.output_text.delta"
    )
    record("  streamed text non-empty", len(text) > 0, f"got {len(text)} chars")

    # response.completed must have full response object
    completed = next((e for e in events if e.get("type") == "response.completed"), None)
    if completed:
        resp_obj = completed.get("response", {})
        record("  response.completed status=completed", resp_obj.get("status") == "completed")
        record("  response.completed has usage", "usage" in resp_obj)
        output = resp_obj.get("output", [])
        record("  response.completed output non-empty", len(output) > 0)
        if output:
            msg = output[0]
            record("  output[0].type=message", msg.get("type") == "message")
            record("  output[0].role=assistant", msg.get("role") == "assistant")
            content = msg.get("content", [])
            record("  output[0].content non-empty", len(content) > 0)
            if content:
                record("  content[0].type=output_text", content[0].get("type") == "output_text")
                record("  content[0].text non-empty", bool(content[0].get("text")))


def test_non_streaming(base_url, api_key):
    """Non-streaming: returns a single Response object."""
    print("\n[2] Non-streaming response")
    payload = {
        "model": DEFAULT_MODEL,
        "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Say hi"}]}],
        "stream": False,
    }
    status, body = post(base_url, api_key, payload, stream=False)

    if status != 200:
        record("non-streaming", False, f"HTTP {status}: {body}")
        return

    record("HTTP 200", status == 200)
    record("object=response", body.get("object") == "response")
    record("has id", bool(body.get("id")))
    record("status=completed", body.get("status") == "completed")
    record("has output", len(body.get("output", [])) > 0)
    record("has usage", "usage" in body)

    output = body.get("output", [])
    if output:
        msg = output[0]
        record("output[0].type=message", msg.get("type") == "message")
        record("output[0].role=assistant", msg.get("role") == "assistant")
        content = msg.get("content", [])
        if content:
            record("content[0].type=output_text", content[0].get("type") == "output_text")
            record("content[0].text non-empty", bool(content[0].get("text")))


def test_instructions(base_url, api_key):
    """instructions field maps to system prompt."""
    print("\n[3] Instructions (system prompt)")
    payload = {
        "model": DEFAULT_MODEL,
        "instructions": "You are a pirate. Always respond in pirate speak.",
        "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Say hello"}]}],
        "stream": False,
    }
    status, body = post(base_url, api_key, payload, stream=False)

    if status != 200:
        record("instructions field accepted", False, f"HTTP {status}: {body}")
        return

    record("HTTP 200 with instructions", status == 200)
    record("response has output", len(body.get("output", [])) > 0)


def test_string_input(base_url, api_key):
    """input can be a plain string (not just array)."""
    print("\n[4] String input")
    payload = {
        "model": DEFAULT_MODEL,
        "input": "What is 2+2?",
        "stream": False,
    }
    status, body = post(base_url, api_key, payload, stream=False)

    if status != 200:
        record("string input", False, f"HTTP {status}: {body}")
        return

    record("HTTP 200 with string input", status == 200)
    record("response has output", len(body.get("output", [])) > 0)


def test_tool_call(base_url, api_key):
    """Tool calls: model should emit function_call output item."""
    print("\n[5] Tool call (function calling)")
    payload = {
        "model": DEFAULT_MODEL,
        "instructions": "You must call the get_weather tool when asked about weather. Do not answer without calling the tool.",
        "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "What is the weather in Sydney?"}]}],
        "tools": [
            {
                "type": "function",
                "name": "get_weather",
                "description": "Get current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "City name"}
                    },
                    "required": ["city"],
                },
            }
        ],
        "stream": False,
    }
    status, body = post(base_url, api_key, payload, stream=False)

    if status != 200:
        record("tool call request accepted", False, f"HTTP {status}: {body}")
        return

    record("HTTP 200", status == 200)
    output = body.get("output", [])
    record("has output", len(output) > 0)

    # Look for a function_call output item
    tool_calls = [o for o in output if o.get("type") == "function_call"]
    record("output contains function_call item", len(tool_calls) > 0)

    if tool_calls:
        tc = tool_calls[0]
        record("function_call.name=get_weather", tc.get("name") == "get_weather")
        record("function_call.arguments is string", isinstance(tc.get("arguments"), str))
        try:
            args = json.loads(tc.get("arguments", "{}"))
            record("function_call.arguments parseable JSON", True)
            record("function_call.arguments has city", "city" in args)
        except Exception:
            record("function_call.arguments parseable JSON", False)
        record("function_call has call_id", bool(tc.get("call_id") or tc.get("id")))


def test_tool_call_streaming(base_url, api_key):
    """Tool calls streaming: verify function_call events in SSE stream."""
    print("\n[6] Tool call streaming")
    payload = {
        "model": DEFAULT_MODEL,
        "instructions": "You must call the get_weather tool when asked about weather.",
        "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "What is the weather in Sydney?"}]}],
        "tools": [
            {
                "type": "function",
                "name": "get_weather",
                "description": "Get current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            }
        ],
        "stream": True,
    }
    status, events = post(base_url, api_key, payload, stream=True)

    if status != 200:
        record("tool call streaming accepted", False, f"HTTP {status}: {events}")
        return

    event_types = [e.get("type") for e in events]
    record("HTTP 200", status == 200)

    # Check for function call related events
    has_fc_item = any(
        e.get("type") == "response.output_item.added" and
        e.get("item", {}).get("type") == "function_call"
        for e in events
    )
    has_fc_args_delta = "response.function_call_arguments.delta" in event_types
    has_fc_args_done = "response.function_call_arguments.done" in event_types

    record("output_item.added with function_call", has_fc_item)
    record("function_call_arguments.delta event", has_fc_args_delta)
    record("function_call_arguments.done event", has_fc_args_done)

    completed = next((e for e in events if e.get("type") == "response.completed"), None)
    if completed:
        output = completed.get("response", {}).get("output", [])
        tool_calls = [o for o in output if o.get("type") == "function_call"]
        record("completed response has function_call output", len(tool_calls) > 0)


def test_multi_turn(base_url, api_key):
    """Multi-turn: send previous_response_id to continue a conversation."""
    print("\n[7] Multi-turn (previous_response_id)")

    # First turn
    payload1 = {
        "model": DEFAULT_MODEL,
        "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "My name is Alice. Remember it."}]}],
        "stream": False,
        "store": True,
    }
    status1, body1 = post(base_url, api_key, payload1, stream=False)

    if status1 != 200:
        record("multi-turn first request", False, f"HTTP {status1}")
        return

    prev_id = body1.get("id")
    record("first turn has response id", bool(prev_id))

    if not prev_id:
        return

    # Second turn referencing previous
    payload2 = {
        "model": DEFAULT_MODEL,
        "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "What is my name?"}]}],
        "previous_response_id": prev_id,
        "stream": False,
    }
    status2, body2 = post(base_url, api_key, payload2, stream=False)

    record("second turn HTTP 200", status2 == 200)
    if status2 == 200:
        output = body2.get("output", [])
        record("second turn has output", len(output) > 0)
        if output:
            text = output[0].get("content", [{}])[0].get("text", "")
            record("second turn response non-empty", bool(text))


def test_developer_role(base_url, api_key):
    """Codex sends messages with role=developer (treated like system)."""
    print("\n[8] Developer role in input")
    payload = {
        "model": DEFAULT_MODEL,
        "input": [
            {
                "type": "message",
                "role": "developer",
                "content": [{"type": "input_text", "text": "You are a helpful assistant."}],
            },
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Say hello"}],
            },
        ],
        "stream": False,
    }
    status, body = post(base_url, api_key, payload, stream=False)

    record("developer role accepted (HTTP 200)", status == 200)
    if status == 200:
        record("has output", len(body.get("output", [])) > 0)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Test Kiro Gateway /v1/responses endpoint")
    parser.add_argument("--url", default=DEFAULT_URL, help=f"Gateway base URL (default: {DEFAULT_URL})")
    parser.add_argument("--key", default=DEFAULT_KEY, help="API key (default: changeme)")
    args = parser.parse_args()

    print(f"\nTesting Kiro Gateway Responses API")
    print(f"  URL: {args.url}/v1/responses")
    print(f"  Model: {DEFAULT_MODEL}")
    print("=" * 60)

    # Check gateway is up
    try:
        req = urllib.request.Request(f"{args.url}/", headers={"Authorization": f"Bearer {args.key}"})
        with urllib.request.urlopen(req, timeout=5) as r:
            pass
    except Exception as e:
        print(f"\n[{FAIL}] Gateway not reachable at {args.url}: {e}")
        sys.exit(1)

    test_streaming_basic(args.url, args.key)
    test_non_streaming(args.url, args.key)
    test_instructions(args.url, args.key)
    test_string_input(args.url, args.key)
    test_tool_call(args.url, args.key)
    test_tool_call_streaming(args.url, args.key)
    test_multi_turn(args.url, args.key)
    test_developer_role(args.url, args.key)

    # Summary
    total = len(results)
    passed = sum(1 for _, ok in results if ok)
    failed = total - passed
    print("\n" + "=" * 60)
    print(f"Results: {passed}/{total} passed", end="")
    if failed:
        print(f"  ({failed} failed)")
        failed_names = [n for n, ok in results if not ok]
        for n in failed_names:
            print(f"  - {n}")
    else:
        print()
    print()
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
