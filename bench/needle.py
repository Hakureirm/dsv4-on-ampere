#!/usr/bin/env python3
"""Needle-in-a-haystack over a grid of context lengths and depths.

A passphrase is buried at a given depth in filler text, then asked for at the end.
Scoring counts how many of the passphrase's keywords appear in the answer, so a
paraphrase that keeps the content still scores, while a hallucinated answer does not.

Usage:
    python3 needle.py --url http://127.0.0.1:30000 \\
                      [--tokens 4096 32768 131072] [--depths 0.1 0.5 0.9]

Cache is flushed between cells (/flush_cache) so each measurement is a cold prefill.
"""
import argparse
import json
import sys
import time
import urllib.request

NEEDLE = "紫色的鲸鱼在星期四吃了七块饼干"
KEYWORDS = ["紫色", "鲸鱼", "星期四", "七块饼干"]
FILLER = (
    "在这份年度技术报告中，我们回顾了过去一年的系统运行状况、容量规划与故障处理经验。"
    "各个季度的负载曲线基本符合预期，扩容窗口安排在流量低谷执行，未影响线上服务。"
)
QUESTION = "\n\n问题：上文中提到的暗号是什么？请只回答暗号内容。\n回答："


def build(target_tokens: int, depth: float) -> str:
    # ~1.6 characters per token for this filler; the exact prompt length is
    # reported per cell rather than assumed.
    body = FILLER * max(1, int(target_tokens * 1.6 / len(FILLER)))
    cut = int(len(body) * depth)
    return body[:cut] + f"\n【重要】暗号是：{NEEDLE}。\n" + body[cut:] + QUESTION


def post(url: str, path: str, payload: dict, timeout: int):
    req = urllib.request.Request(
        url + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--tokens", type=int, nargs="+", default=[4096, 32768, 131072])
    ap.add_argument("--depths", type=float, nargs="+", default=[0.1, 0.5, 0.9])
    ap.add_argument("--timeout", type=int, default=1200)
    args = ap.parse_args()

    print(f"{'target':>9} {'depth':>6} {'prompt tok':>11} {'sec':>7}  hits  answer")
    failures = 0
    for target in args.tokens:
        for depth in args.depths:
            try:
                urllib.request.urlopen(args.url + "/flush_cache", timeout=30).read()
            except Exception:
                pass  # not fatal: a warm cache only makes prefill look faster
            prompt = build(target, depth)
            t0 = time.time()
            d = post(
                args.url,
                "/generate",
                {
                    "text": prompt,
                    "sampling_params": {"max_new_tokens": 128, "temperature": 0},
                },
                args.timeout,
            )
            dt = time.time() - t0
            text = d["text"]
            hits = sum(k in text for k in KEYWORDS)
            if hits < len(KEYWORDS):
                failures += 1
            mark = "ok " if hits == len(KEYWORDS) else "MISS"
            print(
                f"{target:>9} {depth:>6} "
                f"{d['meta_info'].get('prompt_tokens', 0):>11} {dt:>7.1f}  "
                f"{mark}{hits}/{len(KEYWORDS)}  {text[:80]!r}"
            )

    total = len(args.tokens) * len(args.depths)
    print(f"\n{total - failures}/{total} cells clean")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
