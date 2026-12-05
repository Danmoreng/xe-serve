#!/usr/bin/env python3
"""Verify Qwen4 image content, ordering and prefix reuse against a running server."""

import argparse
import base64
import io
import json
import re
import urllib.request

from PIL import Image, ImageDraw


def image_part(purple_left: bool, large: bool = False) -> dict:
    image = Image.new("RGB", (384, 192), "white")
    draw = ImageDraw.Draw(image)
    square, circle = (40, 260) if purple_left else (260, 40)
    draw.rectangle((square, 45, square + 80, 125), fill="#824fd9")
    draw.ellipse((circle, 45, circle + 80, 125), fill="#21a351")
    if large:
        image = image.resize((1024, 768), Image.Resampling.NEAREST)
    encoded = io.BytesIO()
    image.save(encoded, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(encoded.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": url}}


def text_part(text: str) -> dict:
    return {"type": "text", "text": text}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="Qwen4-35B-A3B-XeBit4")
    args = parser.parse_args()

    def request(messages: list) -> tuple[str, int, int]:
        body = {
            "model": args.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": 64,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(
            args.base.rstrip("/") + "/v1/chat/completions",
            json.dumps(body).encode("utf-8"),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=90) as response:
            data = json.load(response)
        usage = data["usage"]
        return (data["choices"][0]["message"]["content"].lower(),
                usage["prompt_tokens"], usage["prompt_tokens_details"]["cached_tokens"])

    question = text_part(
        "Is the left shape a purple square or a green circle? Answer the exact color and shape only."
    )
    purple = image_part(True)
    green = image_part(False)
    user_a = {"role": "user", "content": [purple, question]}
    user_b = {"role": "user", "content": [green, question]}
    text_a, count_a, _ = request([user_a])
    text_b, count_b, cached_b = request([user_b])
    assert "purple square" in text_a and "green circle" in text_b, (text_a, text_b)
    assert count_a == count_b and cached_b == 0, (count_a, count_b, cached_b)
    print("[PASS] Same dimensions and token count, swapped colors and shapes")

    both, _, _ = request([{"role": "user", "content": [
        purple, green,
        text_part("Give the color of the left shape in the first image, then the second. Answer only the two colors."),
    ]}])
    assert re.search(r"purple.*green", both, re.S), both
    print("[PASS] Two images in the correct order")

    prefix = [user_a, {"role": "assistant", "content": "purple square"}, user_b]
    answer, _, _ = request(prefix)
    assert "green circle" in answer, answer
    next_answer, _, cached = request(prefix + [{"role": "assistant", "content": answer}, user_b])
    assert "green circle" in next_answer and cached > 0, (next_answer, cached)
    print(f"[PASS] Visual follow-up with {cached} cached tokens")

    # 768 image rows plus the chat template exercise the large MTP prefill.
    # Run twice to catch any overwrite of resident vision weights by the decoder.
    large = {"role": "user", "content": [image_part(True, large=True), question]}
    first, count, _ = request([large])
    second, _, _ = request([large])
    assert count > 768 and "purple square" in first and "purple square" in second, (count, first, second)
    print("[PASS] Repeated large image after MTP prefill")


if __name__ == "__main__":
    main()
