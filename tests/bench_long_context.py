#!/usr/bin/env python3
"""
Long-context A/B benchmark: decode speed with ManthanQuant on vs off.

Run the same vLLM launch twice (MANTHANQUANT_ENABLED=0, then =1), point this
script at it each time, and compare the two JSON files.

For each target context length it sends a unique long prompt (a nonce at the
start defeats prefix caching), streams the reply, and records:
  - prompt_tokens  (from the server's usage block, not an estimate)
  - ttft_s         time to first streamed token (≈ prefill time)
  - decode_tok_s   (completion_tokens - 1) / (t_last - t_first)

Sustained long prefill has power-faulted GB10 nodes before, so every request
is followed by a cooldown. Keep it.

Usage:
    python3 tests/bench_long_context.py --label off --out off.json
    python3 tests/bench_long_context.py --label on  --out on.json
Env:
    VLLM_URL  (default http://127.0.0.1:8200/v1/chat/completions)
    VLLM_KEY  bearer key, only if the server was started with --api-key
"""

import argparse, json, os, time, uuid
import urllib.request

URL = os.environ.get("VLLM_URL", "http://127.0.0.1:8200/v1/chat/completions")
VLLM_KEY = os.environ.get("VLLM_KEY", "")

# Filler with enough variety that the tokenizer doesn't collapse it. ~4 chars/token.
_PARA = (
    "Section {i}. The service ledger records request {i} arriving at shard {s} "
    "with latency {l} ms, retry count {r}, and payload checksum {c:08x}. "
    "Operators note that shard {s} rebalanced after event {e}, and the queue "
    "depth peaked at {q} before draining. "
)


def build_prompt(target_tokens: int) -> str:
    parts, i = [], 0
    while sum(len(p) for p in parts) < target_tokens * 4:
        parts.append(_PARA.format(i=i, s=i % 17, l=(i * 37) % 900, r=i % 5,
                                  c=(i * 2654435761) & 0xFFFFFFFF, e=i * 3 % 101, q=i % 64))
        i += 1
    return (f"[run {uuid.uuid4()}]\n" + "".join(parts) +
            "\n\nIn one paragraph, summarise what happened to shard 3 across the log above.")


def run_one(model: str, target: int, max_tokens: int) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": build_prompt(target)}],
        "max_tokens": max_tokens,
        "min_tokens": max_tokens,  # fixed decode length so runs are comparable
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {"Content-Type": "application/json"}
    if VLLM_KEY:
        headers["Authorization"] = f"Bearer {VLLM_KEY}"
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(), headers=headers)

    t0 = time.time()
    t_first = t_last = None
    usage = {}
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if chunk.get("usage"):
                usage = chunk["usage"]
            for ch in chunk.get("choices", []):
                d = ch.get("delta", {})
                if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                    now = time.time()
                    t_first = t_first or now
                    t_last = now

    n_out = usage.get("completion_tokens", 0)
    decode_s = (t_last - t_first) if (t_first and t_last) else 0.0
    return {
        "target_tokens": target,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": n_out,
        "ttft_s": round(t_first - t0, 3) if t_first else None,
        "decode_tok_s": round((n_out - 1) / decode_s, 2) if decode_s > 0 and n_out > 1 else None,
        "total_s": round(time.time() - t0, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="e.g. 'off' or 'on'")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen3.5-35B-A3B")
    ap.add_argument("--contexts", default="1000,4000,8000,16000,32000")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--cooldown", type=float, default=45.0,
                    help="seconds idle after each request (GB10 power-fault guard)")
    args = ap.parse_args()

    results = []
    print(f"[{args.label}] warmup")
    run_one(args.model, 500, 32)
    time.sleep(args.cooldown / 3)

    for target in [int(x) for x in args.contexts.split(",")]:
        for rep in range(args.reps):
            r = run_one(args.model, target, args.max_tokens)
            r["rep"] = rep
            results.append(r)
            print(f"[{args.label}] {json.dumps(r)}", flush=True)
            time.sleep(args.cooldown)

    with open(args.out, "w") as f:
        json.dump({"label": args.label, "model": args.model, "url": URL,
                   "max_tokens": args.max_tokens, "results": results}, f, indent=2)
    print(f"[{args.label}] wrote {args.out}")


if __name__ == "__main__":
    main()
