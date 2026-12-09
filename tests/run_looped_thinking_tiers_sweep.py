#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""
Unlimited-Reasoning Thinking-Tier Sweep: Unlooped (T=1) vs Looped (T=3)
across ALL 4 native Qwen4 thinking tiers (off, low, high, xhigh).

- NEVER caps reasoning artificially (max_tokens=65536 default; lets both T=1 and T=3 emit
  until finish_reason == "stop").
- Records full shape: model, loop_depth, reasoning_effort, prompt_tokens, completion_tokens,
  reasoning_chars, content_chars, finish_reason, wall_s, tok_per_s, html_bytes, loc.
- Extracts every generated single-file HTML5 game for side-by-side browser & video inspection.
"""
import argparse, json, re, time, urllib.request
from pathlib import Path

GAMES = [
    (
        "asteroids",
        "Neon Vector Asteroids",
        "Build a complete, polished, single-file HTML5 Canvas game: Neon Vector Asteroids. "
        "Include glowing vector ship with thrust particles, wrapping space physics, 3 asteroid split sizes, "
        "wave progression, score/lives HUD, particle explosions, synthesized WebAudio SFX (muted until click/key), "
        "and an automatic AI autopilot attract mode on load (pressing any key or clicking takes human control). "
        "Return ONLY a single ```html``` code block containing the complete self-contained HTML file.",
    ),
    (
        "breakout",
        "Cyber Breakout Roguelike",
        "Build a complete, polished, single-file HTML5 Canvas game: Cyber Breakout Roguelike. "
        "Include neon glowing multi-HP bricks, ball trail physics, paddle control, falling powerups "
        "(multiball, wide paddle, laser), particle sparks, score/level/lives HUD, and an automatic AI attract mode "
        "playing immediately on load (moving mouse or pressing any key switches to human control). "
        "Return ONLY a single ```html``` code block containing the complete self-contained HTML file.",
    ),
    (
        "runner",
        "Neon Cyber Runner",
        "Build a complete, polished, single-file HTML5 Canvas game: Neon Cyber Runner. "
        "Include parallax neon skyscraper skyline, rooftop platforms with gaps, double-jump and dash cooldown bar, "
        "collectible energy orbs, spinning drone hazards, particle trails, distance/score HUD, auto-restart on death, "
        "and an automatic AI runner attract mode playing immediately on load (any key takes human control). "
        "Return ONLY a single ```html``` code block containing the complete self-contained HTML file.",
    ),
]

def extract_html(text: str) -> str:
    m = re.search(r"```(?:html)?\s*(<!DOCTYPE[\s\S]*?</html>|<html[\s\S]*?</html>)\s*```", text, re.I)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"(<!DOCTYPE[\s\S]*?</html>|<html[\s\S]*?</html>)", text, re.I)
    return m2.group(1).strip() if m2 else ""

def call_chat(url: str, prompt: str, effort: str, max_tokens: int, temp: float, timeout: int):
    payload = {
        "model": "qwen4",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "reasoning_effort": effort,
        "enable_thinking": (effort != "off"),
    }
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.loads(r.read().decode())
    dt = time.time() - t0
    ch = body["choices"][0]
    msg = ch["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    usage = body.get("usage") or {}
    ctok = usage.get("completion_tokens", 0)
    ptok = usage.get("prompt_tokens", 0)
    return {
        "finish_reason": ch.get("finish_reason", ""),
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "wall_s": round(dt, 2),
        "tok_per_s": round(ctok / dt, 1) if dt > 0 else 0.0,
        "reasoning_chars": len(reasoning),
        "content_chars": len(content),
        "content": content,
        "reasoning": reasoning,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--tag", required=True, help="e.g. T1_unlooped or T3_looped")
    ap.add_argument("--efforts", default="off,low,high,xhigh")
    ap.add_argument("--games", default="asteroids,breakout,runner")
    ap.add_argument("--max-tokens", type=int, default=65536)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted_games = set(args.games.split(","))
    efforts = [e.strip() for e in args.efforts.split(",") if e.strip()]

    summary = []
    for effort in efforts:
        for gid, gtitle, gprompt in GAMES:
            if gid not in wanted_games:
                continue
            print(f"[{args.tag}] effort={effort:5s} game={gid:10s} (max_tokens={args.max_tokens}) ...", flush=True)
            res = call_chat(args.url, gprompt, effort, args.max_tokens, args.temp, args.timeout)
            html = extract_html(res["content"])
            hpath = out_dir / f"{gid}_{effort}_{args.tag}.html"
            hpath.write_text(html)
            loc = len(html.splitlines()) if html else 0
            rec = {
                "tag": args.tag,
                "effort": effort,
                "game": gid,
                "title": gtitle,
                "finish_reason": res["finish_reason"],
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "wall_s": res["wall_s"],
                "tok_per_s": res["tok_per_s"],
                "reasoning_chars": res["reasoning_chars"],
                "content_chars": res["content_chars"],
                "html_bytes": len(html.encode()),
                "loc": loc,
                "html_file": hpath.name,
            }
            summary.append(rec)
            print(
                f"  -> {rec['finish_reason']:6s} | {rec['completion_tokens']:5d} tok | {rec['wall_s']:6.1f}s "
                f"| {rec['tok_per_s']:5.1f} tok/s | think={rec['reasoning_chars']:6d}ch | html={rec['html_bytes']:5d}B ({loc} LOC)",
                flush=True,
            )
    (out_dir / f"metrics_{args.tag}.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved {out_dir / f'metrics_{args.tag}.json'}", flush=True)

if __name__ == "__main__":
    main()
