"""Exercise a changed tool argument against a fresh loopback NemoChonk Nano server."""

import argparse
import json
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}/v1"
    with urllib.request.urlopen(f"{base}/models", timeout=30) as response:
        model = json.load(response)["data"][0]["id"]

    messages = [{
        "role": "user",
        "content": (
            "Do these two steps in the same response, in order. Step one: show a numbered "
            "multiplication table for the integers 1 through 180 inclusive, one line per number "
            'formatted exactly like "1. 1 x 7 = 7". Print every line here, no skipping, no '
            "ellipses, no code. Step two: AFTER the table, call the record function once with "
            'count 180, the sum of all 180 products and note "table complete". You must actually '
            "call the function after printing the table."
        ),
    }]
    tool = {
        "name": "record",
        "description": "Save the computed summary after showing the numbered list.",
        "parameters": {
            "type": "object",
            "properties": {
                "count": {"type": "integer"},
                "sum": {"type": "integer"},
                "note": {"type": "string"},
            },
            "required": ["count", "sum", "note"],
        },
    }

    def chat(limit):
        body = {
            "model": model,
            "temperature": 0,
            "max_tokens": limit,
            "tools": [{"type": "function", "function": tool}],
            "messages": messages,
        }
        request = urllib.request.Request(
            f"{base}/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=600) as response:
            return json.load(response)

    first = chat(4000)
    assistant = first["choices"][0]["message"]
    calls = assistant.get("tool_calls") or []
    if len(calls) != 1 or first["usage"]["completion_tokens"] < 1100:
        print("SKIP The model did not produce the long reply and single tool call.")
        return 77
    call = calls[0]
    arguments = json.loads(call["function"]["arguments"])
    arguments["sum"] = 9999 if arguments.get("sum") != 9999 else 10000
    call["function"]["arguments"] = json.dumps(arguments)
    messages.extend([
        assistant,
        {"role": "tool", "tool_call_id": call["id"], "content": "Saved successfully"},
    ])
    usage = chat(35)["usage"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    prompt = first["usage"]["prompt_tokens"]
    print(f"original={prompt} continued={usage['prompt_tokens']} cached={cached}")
    if not prompt + 1024 <= cached < prompt + first["usage"]["completion_tokens"]:
        raise AssertionError("Expected the reply up to the call, excluding its changed arguments")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
