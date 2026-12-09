#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Build a raw little-endian int32 file for xe-serve ``--dflash-vocab-map``.

The compact draft head keeps the first ``--top-v`` ids in this file (32768 or 65536
are the useful sizes) and can seed its context ring from the ids that follow them.
Ranking is offline. xe-serve does not walk a tokenizer at startup. It loads this
file from ``--dflash-vocab-map <path>``, from ``--dflash-vocab-map auto``, or from
``dflash_vocab_map.i32`` sitting next to the drafter or the target model.

Priority, most useful first:

1. Special, control, and chat tokens (they stay in front even when a corpus is passed).
2. ASCII whitespace, indentation, single letters and digits, punctuation, and ``<0xNN>`` bytes.
3. BPE merges, earliest first. In a Qwen BPE the earliest merges are the highest-frequency pieces.
4. Every remaining vocab id, ascending.

``--corpus`` counts tokens in a code or text tree and moves ids in groups 3 and 4
forward by that count. Groups 1 and 2 stay put.

Stdlib only. ``python3 tools/build_dflash_vocab_map.py --self-test`` checks the order.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import string
import struct
import sys
import tempfile
from pathlib import Path


class VocabMapError(Exception):
    """The tokenizer or the requested map cannot be built. Fail closed."""


_MIN_TOP_V = 16
_MAX_FILE_BYTES = 2_000_000
_MAX_CORPUS_BYTES = 32_000_000
_SKIP_DIRS = {".git", ".hg", ".svn", "__pycache__", "node_modules"}
_TEXT_SUFFIXES = {
    ".asm", ".c", ".cc", ".cfg", ".cl", ".cmake", ".cpp", ".cs", ".css", ".cu",
    ".cxx", ".go", ".h", ".hh", ".hpp", ".htm", ".html", ".ini", ".java", ".js",
    ".json", ".jsx", ".kt", ".lua", ".md", ".metal", ".php", ".py", ".rb", ".rs",
    ".rst", ".s", ".sh", ".sql", ".swift", ".toml", ".ts", ".tsx", ".txt", ".xml",
    ".yaml", ".yml",
}
_TEXT_NAMES = {"makefile", "dockerfile", "cmakelists.txt"}
_CHAT_TOKENS = {
    "<|begin_of_text|>", "<|eot_id|>", "<|eot|>", "<|endoftext|>", "<|end|>",
    "<|file_sep|>", "<|fim_middle|>", "<|fim_pad|>", "<|fim_prefix|>", "<|fim_suffix|>",
    "<|im_end|>", "<|im_start|>", "<|object_ref_end|>", "<|object_ref_start|>",
    "<|repo_name|>", "<|start_header_id|>", "<|end_header_id|>",
}
_SPECIAL_RE = re.compile(r"<\|[^|]*\|>\Z")
_BYTE_RE = re.compile(r"<0x([0-9A-Fa-f]{2})>\Z")
_WS_BYTES = {9, 10, 11, 12, 13, 32}
_PUNCT = set(string.punctuation.encode("ascii"))
_ALNUM = set(range(48, 58)) | set(range(65, 91)) | set(range(97, 123))
# Stdlib stand-in for the GPT-2 / Qwen pretokenizer. \p{L} is not in the stdlib re engine.
_WORD_RE = re.compile(
    r"'s|'t|'re|'ve|'m|'ll|'d|"
    r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"
)


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2 byte → unicode map. Space (0x20) becomes U+0120 (Ġ)."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    present = set(bs)
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in present:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def _as_id(value, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise VocabMapError(f"{what} must be an integer id")
    if value < 0:
        raise VocabMapError(f"{what} is negative ({value})")
    return value


def _token_text(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value if value else None
    if isinstance(value, dict):
        content = value.get("content")
        if isinstance(content, str) and content:
            return content
    return None


def _dense_vocab(vocab: dict) -> tuple[list[str], dict[str, int]]:
    if not isinstance(vocab, dict) or not vocab:
        raise VocabMapError("tokenizer model.vocab is empty")
    cleaned: dict[str, int] = {}
    for token, raw in vocab.items():
        if not isinstance(token, str) or token == "":
            raise VocabMapError("tokenizer vocab has an empty token string")
        cleaned[token] = _as_id(raw, f"vocab id for {token!r}")
    ids = list(cleaned.values())
    if len(set(ids)) != len(ids):
        raise VocabMapError("tokenizer vocab maps two tokens to one id")
    if min(ids) != 0 or max(ids) != len(ids) - 1:
        raise VocabMapError(
            f"tokenizer vocab ids must be dense 0..{len(ids) - 1} (got {min(ids)}..{max(ids)}, {len(ids)} tokens)"
        )
    id_to_token = [""] * len(ids)
    for token, tid in cleaned.items():
        id_to_token[tid] = token
    return id_to_token, cleaned


def _parse_merges(raw) -> list[tuple[str, str]]:
    if not isinstance(raw, list):
        raise VocabMapError("tokenizer model.merges must be a list")
    merges: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for i, item in enumerate(raw):
        if isinstance(item, str):
            parts = item.split(" ")
        elif isinstance(item, list) and len(item) == 2 and all(isinstance(p, str) for p in item):
            parts = item
        else:
            raise VocabMapError(f"merge {i} must be 'left right' or [left, right]")
        if len(parts) != 2 or parts[0] == "" or parts[1] == "":
            raise VocabMapError(f"merge {i} must be two non-empty pieces")
        pair = (parts[0], parts[1])
        if pair in seen:
            raise VocabMapError(f"duplicate merge {pair[0]!r} {pair[1]!r}")
        seen.add(pair)
        merges.append(pair)
    return merges


def _merge_added_tokens(vocab: dict, added) -> tuple[dict, set[int]]:
    if not isinstance(vocab, dict) or not vocab:
        raise VocabMapError("tokenizer model.vocab is empty")
    merged = dict(vocab)
    specials: set[int] = set()
    if added is None:
        return merged, specials
    if not isinstance(added, list):
        raise VocabMapError("added_tokens must be a list")
    for i, item in enumerate(added):
        if not isinstance(item, dict):
            raise VocabMapError(f"added_tokens[{i}] must be an object")
        content = item.get("content")
        if not isinstance(content, str) or content == "":
            raise VocabMapError(f"added_tokens[{i}] needs a content string")
        tid = _as_id(item.get("id"), f"added_tokens[{i}].id")
        if content in merged:
            if merged[content] != tid:
                raise VocabMapError(
                    f"added token {content!r} id {tid} conflicts with model.vocab id {merged[content]}"
                )
        else:
            merged[content] = tid
        if item.get("special") is True or _SPECIAL_RE.fullmatch(content) or content in _CHAT_TOKENS:
            specials.add(tid)
    return merged, specials


def _special_ids(vocab: dict[str, int], added_specials: set[int], extra_strings: list[str]) -> set[int]:
    specials: set[int] = set(added_specials)
    for token, tid in vocab.items():
        if _SPECIAL_RE.fullmatch(token) or token in _CHAT_TOKENS:
            specials.add(tid)
    for text in extra_strings:
        tid = vocab.get(text)
        if tid is None:
            raise VocabMapError(f"tokenizer_config.json names {text!r}, which is not in the vocab")
        specials.add(tid)
    return specials


def _config_strings(path: Path) -> list[str]:
    cfg = path.with_name("tokenizer_config.json")
    if not cfg.is_file():
        return []
    try:
        data = json.loads(cfg.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise VocabMapError(f"cannot read {cfg.name}: {exc}") from exc
    if not isinstance(data, dict):
        raise VocabMapError("tokenizer_config.json must be an object")
    out: list[str] = []
    for key in ("bos_token", "eos_token", "pad_token", "unk_token", "mask_token", "sep_token", "cls_token"):
        text = _token_text(data.get(key))
        if text:
            out.append(text)
    extra = data.get("additional_special_tokens")
    if extra is None:
        return out
    if not isinstance(extra, list):
        raise VocabMapError("additional_special_tokens must be a list")
    for item in extra:
        text = _token_text(item)
        if text:
            out.append(text)
    return out


def load_tokenizer(path: Path) -> tuple[list[str], dict[str, int], list[tuple[str, str]], set[int]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise VocabMapError(f"cannot read {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise VocabMapError("tokenizer.json must be an object")
    model = data.get("model")
    if not isinstance(model, dict):
        raise VocabMapError("tokenizer.json needs model")
    if model.get("type") != "BPE":
        raise VocabMapError(f"tokenizer model.type must be BPE (got {model.get('type')!r})")
    merged_vocab, added_specials = _merge_added_tokens(model.get("vocab"), data.get("added_tokens"))
    id_to_token, vocab = _dense_vocab(merged_vocab)
    merges = _parse_merges(model.get("merges"))
    specials = _special_ids(vocab, added_specials, _config_strings(path))
    return id_to_token, vocab, merges, specials


def _core_key(token: str, tid: int, decoder: dict[str, int]):
    byte_tok = _BYTE_RE.fullmatch(token)
    if byte_tok:
        return (3, int(byte_tok.group(1), 16), 0, tid)
    try:
        raw = bytes(decoder[ch] for ch in token)
    except KeyError:
        return None
    if not raw:
        return None
    if all(b in _WS_BYTES for b in raw):
        group = 0 if 10 in raw else 1 if 9 in raw else 2
        return (0, group, len(raw), tid)
    if len(raw) == 1 and raw[0] in _ALNUM:
        return (1, 0, 0, tid)
    if all(b in _PUNCT for b in raw):
        return (2, len(raw), raw[0], tid)
    return None


def build_ids(
    vocab: dict[str, int],
    merges: list[tuple[str, str]],
    special_ids: set[int],
    top_v: int,
    corpus_counts: dict[int, int] | None = None,
) -> list[int]:
    """Return ``top_v`` unique ids, most useful first."""
    id_to_token, vocab = _dense_vocab(vocab)
    v = len(id_to_token)
    if not isinstance(top_v, int) or isinstance(top_v, bool) or top_v < _MIN_TOP_V:
        raise VocabMapError(f"--top-v must be an integer >= {_MIN_TOP_V} (got {top_v})")
    if top_v > v:
        raise VocabMapError(f"--top-v {top_v} exceeds the tokenizer vocab ({v})")
    for tid in special_ids:
        if not isinstance(tid, int) or isinstance(tid, bool) or tid < 0 or tid >= v:
            raise VocabMapError(f"special id {tid} is outside the vocab")

    decoder = {ch: b for b, ch in bytes_to_unicode().items()}
    seen_pairs: set[tuple[str, str]] = set()
    for left, right in merges:
        pair = (left, right)
        if pair in seen_pairs:
            raise VocabMapError(f"duplicate merge {left!r} {right!r}")
        seen_pairs.add(pair)
        if left not in vocab or right not in vocab or (left + right) not in vocab:
            raise VocabMapError(f"merge {left!r} {right!r} does not name tokens in the vocab")

    seen: set[int] = set()
    order: list[int] = []

    def push(tid: int) -> None:
        if tid in seen:
            return
        seen.add(tid)
        order.append(tid)

    for tid in sorted(special_ids):
        push(tid)
    core: list[tuple] = []
    for tid, token in enumerate(id_to_token):
        if tid in seen:
            continue
        key = _core_key(token, tid, decoder)
        if key is not None:
            core.append((key, tid))
    core.sort()
    for _, tid in core:
        push(tid)
    head_n = len(order)
    for left, right in merges:
        push(vocab[left + right])
    for tid in range(v):
        push(tid)
    if len(order) != v:
        raise VocabMapError("internal: ranking did not cover the vocabulary")

    counts = corpus_counts or {}
    tail = order[head_n:]
    index = {tid: i for i, tid in enumerate(tail)}
    tail.sort(key=lambda tid: (-int(counts.get(tid, 0)), index[tid]))
    ranked = order[:head_n] + tail
    out = ranked[:top_v]
    if len(set(out)) != len(out) or any(i < 0 or i >= v for i in out):
        raise VocabMapError("internal: ranked ids are not a unique in-range prefix")
    return out


def _bpe_word(word: str, ranks: dict[tuple[str, str], int]) -> list[str]:
    parts = list(word)
    while len(parts) > 1:
        best_i = -1
        best_rank = None
        for i in range(len(parts) - 1):
            rank = ranks.get((parts[i], parts[i + 1]))
            if rank is None:
                continue
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best_i = i
        if best_i < 0:
            break
        left, right = parts[best_i], parts[best_i + 1]
        merged = left + right
        nxt: list[str] = []
        i = 0
        while i < len(parts):
            if i < len(parts) - 1 and parts[i] == left and parts[i + 1] == right:
                nxt.append(merged)
                i += 2
            else:
                nxt.append(parts[i])
                i += 1
        parts = nxt
    return parts


def count_corpus(vocab: dict[str, int], merges: list[tuple[str, str]], root: Path) -> tuple[dict[int, int], int, int]:
    """Count BPE ids under ``root``. Returns (counts, files_read, tokens_counted)."""
    if not root.is_dir():
        raise VocabMapError(f"corpus directory does not exist: {root}")
    encoder = bytes_to_unicode()
    ranks = {pair: i for i, pair in enumerate(merges)}
    paths: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(name for name in dirnames if name not in _SKIP_DIRS and not name.startswith("."))
        for name in filenames:
            if name.startswith("."):
                continue
            lower = name.lower()
            suffix = Path(lower).suffix
            if suffix not in _TEXT_SUFFIXES and lower not in _TEXT_NAMES:
                continue
            paths.append(Path(dirpath) / name)
    paths.sort()
    counts: dict[int, int] = {}
    files = 0
    tokens = 0
    total_bytes = 0
    for path in paths:
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size > _MAX_FILE_BYTES or total_bytes >= _MAX_CORPUS_BYTES:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        total_bytes += min(size, _MAX_FILE_BYTES)
        files += 1
        for match in _WORD_RE.finditer(text):
            piece = match.group(0)
            if piece == "":
                continue
            raw = piece.encode("utf-8")
            word = "".join(encoder[b] for b in raw)
            for part in _bpe_word(word, ranks):
                tid = vocab.get(part)
                if tid is None:
                    continue
                counts[tid] = counts.get(tid, 0) + 1
                tokens += 1
        if total_bytes >= _MAX_CORPUS_BYTES:
            break
    return counts, files, tokens


def write_ids(path: Path, ids: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(struct.pack("<i", i) for i in ids))


def build_file(tokenizer: Path, out: Path, top_v: int, corpus: Path | None, vocab_size: int) -> list[int]:
    _id_to_token, vocab, merges, specials = load_tokenizer(tokenizer)
    if vocab_size and len(vocab) != vocab_size:
        raise VocabMapError(f"tokenizer vocab {len(vocab)} != --vocab-size {vocab_size}")
    counts = None
    if corpus is not None:
        counts, files, tokens = count_corpus(vocab, merges, corpus)
        print(
            f"corpus boost: {files} files, {tokens} tokens, {sum(1 for n in counts.values() if n > 0)} ids",
            file=sys.stderr,
        )
    ids = build_ids(vocab, merges, specials, top_v, counts)
    write_ids(out, ids)
    return ids


def _check(name: str, ok: bool, failed: list[str], passed: list[int]) -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}", flush=True)
    if ok:
        passed[0] += 1
    else:
        failed.append(name)


def self_test() -> int:
    failed: list[str] = []
    passed = [0]
    space = bytes_to_unicode()[32]
    _check("space byte encodes to U+0120", space == "\u0120", failed, passed)

    vocab = {
        "a": 0, "b": 1, "c": 2, space: 3, "ab": 4, ".": 5, "<|im_end|>": 6,
        "x": 7, "y": 8, "z": 9, "xy": 10, "q": 11, "w": 12, "e": 13, "r": 14, "t": 15,
    }
    merges = [("a", "b"), ("x", "y")]
    specials = {6}
    plain = build_ids(vocab, merges, specials, 16)
    _check("top-v 16 covers the tiny vocab once", len(plain) == 16 and len(set(plain)) == 16, failed, passed)
    _check("special token is first", plain[0] == 6, failed, passed)
    _check(
        "whitespace, then punctuation, then earlier merge, then later merge",
        plain.index(3) < plain.index(5) < plain.index(4) < plain.index(10),
        failed,
        passed,
    )
    _check("space stays ahead of a single letter", plain.index(3) < plain.index(0), failed, passed)
    _check("two builds match", plain == build_ids(vocab, merges, specials, 16), failed, passed)

    boosted = build_ids(vocab, merges, specials, 16, {10: 50})
    _check("corpus does not pass the special or the space", boosted[0] == 6 and boosted.index(3) < boosted.index(10), failed, passed)
    _check("corpus moves the later merge ahead of the earlier one", boosted.index(10) < boosted.index(4), failed, passed)
    _check("punctuation stays ahead of the boosted merge", boosted.index(5) < boosted.index(10), failed, passed)

    try:
        build_ids(vocab, merges, specials, 8)
        short_ok = False
    except VocabMapError:
        short_ok = True
    _check("top-v below 16 is rejected", short_ok, failed, passed)
    try:
        build_ids(vocab, merges, specials, 32)
        long_ok = False
    except VocabMapError:
        long_ok = True
    _check("top-v above the vocab is rejected", long_ok, failed, passed)
    try:
        build_ids(vocab, [("a", "b"), ("q", "z")], specials, 16)
        merge_ok = False
    except VocabMapError:
        merge_ok = True
    _check("a merge that is not in the vocab is rejected", merge_ok, failed, passed)
    dup = dict(vocab)
    dup["b"] = 0
    dup["aa"] = 1
    try:
        build_ids(dup, merges, specials, 16)
        dup_ok = False
    except VocabMapError:
        dup_ok = True
    _check("two tokens with one id are rejected", dup_ok, failed, passed)

    with tempfile.TemporaryDirectory(prefix="xe_dflash_vocab_") as tmp:
        root = Path(tmp)
        tok_path = root / "tokenizer.json"
        # added_tokens id must match vocab. tokenizer_config names the same eos.
        tok_path.write_text(json.dumps({
            "added_tokens": [{"id": 6, "content": "<|im_end|>", "special": True}],
            "model": {"type": "BPE", "vocab": vocab, "merges": ["a b", "x y"]},
        }), encoding="utf-8")
        (root / "tokenizer_config.json").write_text(
            json.dumps({"eos_token": "<|im_end|>", "pad_token": None}), encoding="utf-8")
        corpus = root / "samples"
        corpus.mkdir()
        (corpus / "sample.py").write_text("xyxy", encoding="utf-8")
        out = root / "dflash_vocab_map.i32"
        ids = build_file(tok_path, out, 16, corpus, 0)
        raw = out.read_bytes()
        unpacked = list(struct.unpack("<16i", raw))
        counts, files, tokens = count_corpus(vocab, merges, corpus)
        _check("sidecar is 16 little-endian int32s", len(raw) == 64 and unpacked == ids, failed, passed)
        _check("corpus file counted the xy merge", files == 1 and counts.get(10, 0) >= 2 and tokens >= 2, failed, passed)
        _check("cli order matches the corpus boost", ids == build_ids(vocab, merges, specials, 16, counts), failed, passed)
        again = root / "again.i32"
        ids2 = build_file(tok_path, again, 16, corpus, 0)
        _check("two cli writes are the same bytes", ids2 == ids and again.read_bytes() == raw, failed, passed)

        bad = root / "bad.json"
        bad.write_text(json.dumps({
            "model": {"type": "Unigram", "vocab": {"a": 0}, "merges": []},
        }), encoding="utf-8")
        try:
            load_tokenizer(bad)
            unigram_ok = False
        except VocabMapError:
            unigram_ok = True
        _check("a non-BPE tokenizer is rejected", unigram_ok, failed, passed)

    if failed:
        print(f"{len(failed)} failed: {', '.join(failed)}", file=sys.stderr)
        return 1
    print(f"all {passed[0]} dflash vocab-map self-tests passed")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--self-test" in argv:
        return self_test()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", required=True, type=Path, help="model tokenizer.json")
    ap.add_argument("--out", required=True, type=Path, help="destination ids.i32 (dflash_vocab_map.i32)")
    ap.add_argument("--top-v", type=int, default=65536, help="ids to keep (32768 or 65536; any integer >= 16)")
    ap.add_argument("--corpus", type=Path, default=None, help="optional code or text directory used as a frequency boost")
    ap.add_argument("--vocab-size", type=int, default=0, help="fail if the tokenizer vocab is not this size")
    args = ap.parse_args(argv)
    try:
        ids = build_file(args.tokenizer, args.out, args.top_v, args.corpus, args.vocab_size)
    except VocabMapError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {len(ids)} ids to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
