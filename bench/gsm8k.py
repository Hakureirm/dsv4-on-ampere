#!/usr/bin/env python3
"""GSM8K over the full test set against a running SGLang server.

Grading is by numeric match on the last number in the response, which is what the
GSM8K convention allows: answers are unique and numeric. Reasoning content is not
graded, only the final answer field.

Usage:
    python3 gsm8k.py --url http://127.0.0.1:30000 --model /path/to/checkpoint \\
                     --dataset gsm8k_test.jsonl [--limit N] [--concurrency 16]

The dataset is one JSON object per line with "question" and "answer", the latter
using the standard "#### <number>" convention.
"""
import argparse
import concurrent.futures
import json
import re
import sys
import time
import urllib.request


def gold(answer: str) -> str:
    return answer.split("####")[-1].strip().replace(",", "")


def predicted(text: str) -> str | None:
    nums = re.findall(r"-?\d[\d,]*\.?\d*", (text or "").replace(",", ""))
    return nums[-1].rstrip(".") if nums else None


def numeric_eq(g: str, p: str | None) -> bool:
    # 29 and 29.00 are the same answer; compare as numbers, not strings.
    if p is None:
        return False
    try:
        return abs(float(g) - float(p)) < 1e-6
    except ValueError:
        return g == p


def ask(args, row):
    body = json.dumps(
        {
            "model": args.model,
            "messages": [{"role": "user", "content": row["question"]}],
            "temperature": 0,
            "max_tokens": args.max_tokens,
        }
    ).encode()
    req = urllib.request.Request(
        f"{args.url}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=args.timeout) as r:
        d = json.loads(r.read())
    msg = d["choices"][0]["message"]
    # Reasoning models put the answer in `content` and the chain elsewhere; grade
    # only `content` so a number mentioned mid-reasoning cannot be picked up.
    text = msg.get("content") or ""
    used = d.get("usage", {}).get("completion_tokens", 0)
    return numeric_eq(gold(row["answer"]), predicted(text)), used, text


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--model", required=True, help="model name or path the server reports")
    ap.add_argument("--dataset", default="gsm8k_test.jsonl")
    ap.add_argument("--limit", type=int, default=0, help="0 = whole set")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--out", default="", help="write per-question detail here")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.dataset)]
    if args.limit:
        rows = rows[: args.limit]
    print(f"{len(rows)} questions, concurrency {args.concurrency}", flush=True)

    t0 = time.time()
    detail = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        for i, (ok, used, text) in enumerate(ex.map(lambda r: ask(args, r), rows)):
            detail.append({"i": i, "ok": ok, "tokens": used, "text": text})
    dt = time.time() - t0

    correct = sum(d["ok"] for d in detail)
    tokens = sum(d["tokens"] for d in detail)
    print(f"accuracy {correct}/{len(rows)} = {100 * correct / len(rows):.2f}%")
    print(
        f"{dt / 60:.1f} min, {tokens} tokens, "
        f"{tokens // max(len(rows), 1)} tok/question, {tokens / dt:.1f} tok/s aggregate"
    )
    if args.out:
        json.dump(detail, open(args.out, "w"), ensure_ascii=False)
        print(f"detail written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
