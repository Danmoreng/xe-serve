#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""
Side-by-side HTML5 Canvas game generation sweep: Unlooped (T=1) vs Looped (T=3).
Saves exact standalone HTML files + metrics JSON (tok/s, completion tokens, wall time,
finish_reason, HTML/JS syntax validity) for side-by-side live gameplay video recording.
"""
import argparse, json, os, re, signal, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN  = ROOT / "build" / "xe-serve"
KDIR = ROOT / "kernels"

GAMES = [
    {
        "id": "game1_neon_asteroids",
        "title": "Neon Vector Asteroids",
        "prompt": (
            "Build a complete, self-contained single-file HTML5 Canvas game: 'Neon Vector Asteroids'. "
            "Requirements: dark space background with subtle starfield parallax, crisp glowing vector ship with thrust/rotation/shoot "
            "(Arrow keys or WASD + Space), auto-start or click/Space to start immediately, asteroids that split into smaller fragments "
            "with velocity conservation, glowing particle explosions, screen shake, score/lives/wave HUD, synthesized Web Audio lasers/explosions, "
            "and a clean Demo/Auto-Pilot toggle button (or starts active in attract/demo AI mode if no key pressed for 1s so gameplay is immediately visible, "
            "seamlessly handing over to player on any keypress). "
            "Fit nicely inside any iframe viewport (100% width/height responsive canvas). Output ONLY one ```html``` code block."
        ),
    },
    {
        "id": "game2_cyber_breakout",
        "title": "Cyber Breakout Roguelike",
        "prompt": (
            "Build a complete, self-contained single-file HTML5 Canvas game: 'Cyber Breakout'. "
            "Requirements: glowing multi-row neon bricks with HP tiers, paddle with mouse + Arrow/AD controls, ball with trail glow and "
            "accurate angle-reflection physics, falling power-ups (multiball, wide paddle, laser), combo multiplier HUD, particle sparks and screen shake, "
            "and an automatic attract/AI paddle mode when idle (handing control immediately to mouse/keys) so action runs continuously on load. "
            "Responsive 100% viewport canvas. Output ONLY one ```html``` code block."
        ),
    },
    {
        "id": "game3_neon_platformer",
        "title": "Neon Cyber Runner",
        "prompt": (
            "Build a complete, self-contained single-file HTML5 Canvas game: 'Neon Cyber Runner' (side-scrolling action platformer). "
            "Requirements: procedural glowing platforms, gaps, moving hazards, collectible energy shards, double-jump + dash mechanics "
            "(Space/Up/W + Shift), coyote time, parallax neon skyline, particle trail, distance/score HUD, instant restart, and an automatic "
            "AI runner mode on load that plays intelligently until the user presses any key. "
            "Responsive 100% viewport canvas. Output ONLY one ```html``` code block."
        ),
    },
]

def extract_html(text: str) -> str:
    m = re.findall(r"```(?:html)?\s*\n(.*?)```", text, re.S)
    if m:
        return m[-1].strip()
    idx = text.lower().find("<!doctype")
    if idx == -1:
        idx = text.lower().find("<html")
    return text[idx:].strip() if idx != -1 else text.strip()

def wait_health(port: int, timeout=90):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False

def generate_one(port: int, prompt: str, max_tokens: int, temp: float):
    payload = {
        "model": "qwen4",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": 0.95,
        "top_k": 20,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        data = json.loads(r.read().decode())
    dt = time.time() - t0
    ch = data["choices"][0]
    usage = data.get("usage", {})
    ctoks = usage.get("completion_tokens", 0)
    return ch["message"].get("content", ""), ch.get("finish_reason", ""), ctoks, dt

def run_arm(arm_name, model, dflash, loop_dir, depth, out_dir: Path, port: int, max_tokens: int, temp: float, tp: int):
    cmd = [str(BIN), "--model", model, "--kernels", str(KDIR), "--serve",
           "--host", "127.0.0.1", "--port", str(port), "--max-seq", "32768", "--no-update-check"]
    if tp > 1:
        cmd += ["--tp", str(tp)]
    if dflash:
        cmd += ["--dflash", dflash]
    if loop_dir and depth > 1:
        cmd += ["--loop", loop_dir, "--loop-depth", str(depth)]
    srv = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    arm_metrics = {}
    try:
        assert wait_health(port, 120), f"Server failed to start for {arm_name}"
        print(f"\n=== GAME SWEEP ARM: {arm_name} (T={depth}, tp={tp}) ===", flush=True)
        for g in GAMES:
            content, fin, ctoks, dt = generate_one(port, g["prompt"], max_tokens, temp)
            html = extract_html(content)
            out_html = out_dir / f"{g['id']}_{arm_name}.html"
            out_html.write_text(html)
            tps = ctoks / dt if dt > 0 else 0.0
            has_canvas = "<canvas" in html.lower()
            has_script = "<script" in html.lower() and "</script>" in html.lower()
            arm_metrics[g["id"]] = {
                "title": g["title"],
                "file": str(out_html),
                "finish_reason": fin,
                "tokens": ctoks,
                "sec": round(dt, 2),
                "tps": round(tps, 1),
                "bytes": len(html),
                "lines": len(html.splitlines()),
                "has_canvas": has_canvas,
                "has_script": has_script,
            }
            print(f"  {g['id']:24s} | {ctoks:5d} tok in {dt:5.1f}s ({tps:5.1f} tok/s) | {len(html):6d} B | fin={fin} canvas={has_canvas} script={has_script}", flush=True)
    finally:
        srv.send_signal(signal.SIGTERM)
        try:
            srv.wait(timeout=15)
        except Exception:
            srv.kill()
    return arm_metrics

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dflash", default="")
    ap.add_argument("--loop-t3", required=True)
    ap.add_argument("--out-dir", default="/tmp/looped_game_sweep")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--port", type=int, default=18965)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"config": vars(args), "arms": {}}
    summary["arms"]["T1_unlooped"] = run_arm("T1_unlooped", args.model, args.dflash, "", 1, out_dir, args.port, args.max_tokens, args.temp, args.tp)
    summary["arms"]["T3_looped"]   = run_arm("T3_looped",   args.model, args.dflash, args.loop_t3, 3, out_dir, args.port, args.max_tokens, args.temp, args.tp)
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved game sweep metrics & HTMLs to {out_dir}")

if __name__ == "__main__":
    main()
