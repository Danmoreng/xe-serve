#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Inspect an EXL3/Xe quantization checkpoint before downloading model shards.

Works on a local checkpoint directory or a Hugging Face repository id. Remote inspection uses small JSON files,
safetensors indexes, and safetensors headers only; it never downloads model weight shards.

    python3 tools/xe_check_hf_quant.py <hf_repo_id_or_local_dir> [--vram-gb N] [--gpus N] [--ram-gb N] [--disk-gb N] [--json]
"""
import argparse
import gzip
import io
import json
import math
import os
import re
import struct
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

GIB = 1024.0 ** 3
USER_AGENT = "xe-serve-quant-check/1.0"
ALLOWED_EXPERT_BPW = {2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0}
ALLOWED_DEEPSEEK_EXPERT_BPW = {1.0, 1.5} | ALLOWED_EXPERT_BPW
DEEPSEEK_ENGRAM_GIB = 189.0


def gib(nbytes):
    return float(nbytes or 0) / GIB


def fmt_gib(value):
    return f"{value:.2f} GiB"


def load_json_bytes(data, label):
    try:
        return json.loads(data.decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Fail-closed: could not parse {label} as JSON: {exc}") from exc


def fetch_url(url, timeout=45, range_spec=None, gzip_ok=True):
    headers = {"User-Agent": USER_AGENT}
    if range_spec:
        headers["Range"] = range_spec
        headers["Accept-Encoding"] = "identity"
    elif gzip_ok:
        headers["Accept-Encoding"] = "gzip"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
            if resp.headers.get("Content-Encoding", "").lower() == "gzip":
                data = gzip.decompress(data)
            return data
    except urllib.error.HTTPError:
        raise
    except Exception as exc:
        raise RuntimeError(f"network inspection failed for {url}: {exc}") from exc


def hf_file_url(repo, filename, revision="main"):
    quoted_repo = urllib.parse.quote(repo, safe="/")
    quoted_name = urllib.parse.quote(filename, safe="/")
    quoted_rev = urllib.parse.quote(revision, safe="")
    return f"https://huggingface.co/{quoted_repo}/resolve/{quoted_rev}/{quoted_name}"


def fetch_hf_api(repo, revision="main"):
    quoted_repo = urllib.parse.quote(repo, safe="/")
    if revision == "main":
        url = f"https://huggingface.co/api/models/{quoted_repo}"
    else:
        quoted_rev = urllib.parse.quote(revision, safe="")
        url = f"https://huggingface.co/api/models/{quoted_repo}/revision/{quoted_rev}"
    try:
        return load_json_bytes(fetch_url(url, timeout=30), "Hugging Face repo metadata")
    except Exception:
        return {}


def fetch_remote_file(repo, filename, revision="main", required=True):
    url = hf_file_url(repo, filename, revision)
    try:
        return fetch_url(url, timeout=90)
    except urllib.error.HTTPError as exc:
        if exc.code == 404 and not required:
            return None
        if exc.code == 404:
            raise RuntimeError(f"Fail-closed: required file {filename!r} not found in {repo}") from exc
        raise RuntimeError(f"network inspection failed for {repo}/{filename}: HTTP {exc.code}") from exc


def fetch_remote_range(repo, filename, start, end, revision="main"):
    url = hf_file_url(repo, filename, revision)
    return fetch_url(url, timeout=45, range_spec=f"bytes={start}-{end}", gzip_ok=False)


def parse_safetensors_header_prefix(data, label, total_size=None):
    if len(data) < 8:
        raise RuntimeError(f"Fail-closed: {label} is too short to be a safetensors file")
    header_len = struct.unpack("<Q", data[:8])[0]
    if header_len <= 0 or header_len > 256 * 1024 * 1024:
        raise RuntimeError(f"Fail-closed: {label} has invalid safetensors header length {header_len}")
    if len(data) < 8 + header_len:
        raise RuntimeError(f"Fail-closed: short read while parsing {label} safetensors header")
    try:
        header = json.loads(data[8:8 + header_len].decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Fail-closed: malformed safetensors header in {label}: {exc}") from exc
    payload_end = 0
    tensor_names = []
    tensors = {}
    dtypes = {}
    for name, rec in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(rec, dict):
            continue
        tensor_names.append(name)
        dtypes[rec.get("dtype", "?")] = dtypes.get(rec.get("dtype", "?"), 0) + 1
        offs = rec.get("data_offsets")
        if isinstance(offs, list) and len(offs) == 2:
            payload_end = max(payload_end, int(offs[1]))
            tensors[name] = {
                "dtype": rec.get("dtype"),
                "shape": rec.get("shape") if isinstance(rec.get("shape"), list) else [],
                "n_bytes": int(offs[1]) - int(offs[0]),
            }
    return {
        "label": label,
        "metadata": header.get("__metadata__", {}) if isinstance(header.get("__metadata__"), dict) else {},
        "tensor_count": len(tensor_names),
        "tensor_names": tensor_names,
        "tensors": tensors,
        "dtypes": dtypes,
        "header_bytes": int(header_len),
        "payload_bytes": int(payload_end),
        "total_bytes": int(total_size if total_size is not None else 8 + header_len + payload_end),
    }


def read_local_safetensors_header(path):
    with open(path, "rb") as f:
        first = f.read(8)
        if len(first) < 8:
            raise RuntimeError(f"Fail-closed: {path} is too short to be a safetensors file")
        header_len = struct.unpack("<Q", first)[0]
        if header_len > 256 * 1024 * 1024:
            raise RuntimeError(f"Fail-closed: {path} has invalid safetensors header length {header_len}")
        rest = f.read(header_len)
    return parse_safetensors_header_prefix(first + rest, str(path), total_size=os.path.getsize(path))


def read_remote_safetensors_header(repo, filename, revision="main", probe_bytes=256 * 1024):
    probe = fetch_remote_range(repo, filename, 0, probe_bytes - 1, revision)
    return parse_safetensors_header_prefix(probe, filename)


def is_vision_module(name):
    n = name.lower()
    return (
        n.startswith(("vision.", "visual.", "model.visual", "model.vision", "aligner."))
        or ".vision." in n
        or ".visual." in n
    )


def is_mtp_module(name):
    parts = name.lower().split(".")
    return "mtp" in parts or any(p.startswith("mtp") and p != "mtp" for p in parts[:2])


def tensor_category(module_name):
    n = module_name.lower()
    if "ngram" in n:
        return "ngram"
    if is_vision_module(n):
        return "vision_aligner"
    if is_mtp_module(n):
        return "mtp"
    if "embed" in n and "engram" not in n:
        return "embedding_host"
    return "decoder_runtime"


def stream_remote_lines(repo, filename, revision="main"):
    """Yield lines from a remote text file without materializing it in memory.

    Hugging Face quantization metadata can be tens of MB uncompressed. It is metadata rather than model
    weights, but the checker still streams it because contributors often run on the same small-RAM machines
    xe-serve targets.
    """
    url = hf_file_url(repo, filename, revision)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})
    try:
        resp = urllib.request.urlopen(req, timeout=90)
    except urllib.error.HTTPError:
        raise
    except Exception as exc:
        raise RuntimeError(f"network inspection failed for {repo}/{filename}: {exc}") from exc
    with resp:
        raw = resp
        if resp.headers.get("Content-Encoding", "").lower() == "gzip":
            raw = gzip.GzipFile(fileobj=resp)
        text = io.TextIOWrapper(raw, encoding="utf-8", errors="strict")
        for line in text:
            yield line


def analyze_quant_config_stream(lines):
    """Parse the EXL3 quantization metadata emitted in pretty-printed tensor_storage form.

    The scanner keeps only running counters. It recognizes the schema used by EXL3 v3 checkpoints; if a
    future minified/incompatible schema is encountered it returns only the scalar fields rather than
    guessing byte categories.
    """
    scalars = {}
    calibration = {}
    cat_bytes = {"decoder_runtime": 0, "embedding_host": 0, "vision_aligner": 0, "mtp": 0, "ngram": 0}
    expert_hist = {}
    all_hist = {}
    quantized_modules = 0
    mtp_storage_modules = 0
    routed_expert_bytes = 0
    in_storage = False
    current_module = None

    scalar_keys = ("quant_method", "version", "bits", "head_bits", "codebook", "mtp_bits")
    for line in lines:
        if not in_storage:
            for key in scalar_keys:
                if key not in scalars:
                    m = re.search(rf'"{key}"\s*:\s*("(?:[^"\\]|\\.)*"|[-0-9.]+|true|false|null)', line)
                    if m:
                        token = m.group(1)
                        try:
                            scalars[key] = json.loads(token)
                        except Exception:
                            scalars[key] = token.strip('"')
            if '"calibration"' in line or (calibration is not None and not in_storage):
                mrow = re.search(r'"rows"\s*:\s*([0-9]+)', line)
                mcol = re.search(r'"cols"\s*:\s*([0-9]+)', line)
                if mrow:
                    calibration["rows"] = int(mrow.group(1))
                if mcol:
                    calibration["cols"] = int(mcol.group(1))
            if re.match(r'^\s*"tensor_storage"\s*:\s*\{', line):
                in_storage = True
            continue

        mm = re.match(r'^        "((?:[^"\\]|\\.)*)"\s*:\s*\{\s*$', line)
        if mm:
            try:
                current_module = json.loads('"' + mm.group(1) + '"')
            except Exception:
                current_module = mm.group(1)
            if is_mtp_module(current_module):
                mtp_storage_modules += 1
            continue
        if current_module is None:
            continue
        mb = re.search(r'"bits_per_weight"\s*:\s*([-0-9.]+)', line)
        if mb:
            try:
                bpwf = float(mb.group(1))
            except Exception:
                continue
            quantized_modules += 1
            key = f"{bpwf:g}"
            all_hist[key] = all_hist.get(key, 0) + 1
            if (".experts." in current_module or ".ffn.experts." in current_module) and not is_mtp_module(current_module):
                expert_hist[key] = expert_hist.get(key, 0) + 1
            continue
        mn = re.search(r'"n_bytes"\s*:\s*([0-9]+)', line)
        if mn:
            nbytes = int(mn.group(1))
            cat_bytes[tensor_category(current_module)] += nbytes
            if (".experts." in current_module or ".ffn.experts." in current_module) and not is_mtp_module(current_module):
                routed_expert_bytes += nbytes

    unsupported = sorted(float(x) for x in expert_hist if float(x) not in ALLOWED_EXPERT_BPW)
    return {
        "present": True,
        "quant_method": scalars.get("quant_method"),
        "version": scalars.get("version"),
        "bits": scalars.get("bits"),
        "head_bits": scalars.get("head_bits"),
        "codebook": scalars.get("codebook"),
        "mtp_bits": scalars.get("mtp_bits"),
        "calibration": calibration,
        "expert_bitrates": dict(sorted(expert_hist.items(), key=lambda kv: float(kv[0]))),
        "all_bitrates": dict(sorted(all_hist.items(), key=lambda kv: float(kv[0]))),
        "unsupported_expert_bitrates": unsupported,
        "tensor_bytes_by_category": cat_bytes,
        "quantized_module_count": quantized_modules,
        "mtp_tensor_storage_modules": mtp_storage_modules,
        "routed_expert_bytes": routed_expert_bytes,
        "streamed": True,
    }


def analyze_quant_config(qcfg):
    out = {
        "present": bool(qcfg),
        "quant_method": None,
        "version": None,
        "bits": None,
        "head_bits": None,
        "codebook": None,
        "mtp_bits": None,
        "calibration": {},
        "expert_bitrates": {},
        "all_bitrates": {},
        "unsupported_expert_bitrates": [],
        "tensor_bytes_by_category": {},
        "quantized_module_count": 0,
        "mtp_tensor_storage_modules": 0,
        "routed_expert_bytes": 0,
    }
    if not isinstance(qcfg, dict):
        return out
    out["quant_method"] = qcfg.get("quant_method")
    out["version"] = qcfg.get("version")
    out["bits"] = qcfg.get("bits")
    out["head_bits"] = qcfg.get("head_bits")
    out["codebook"] = qcfg.get("codebook")
    out["mtp_bits"] = qcfg.get("mtp_bits")
    if isinstance(qcfg.get("calibration"), dict):
        out["calibration"] = dict(qcfg["calibration"])

    storage = qcfg.get("tensor_storage")
    if not isinstance(storage, dict):
        return out

    expert_hist = {}
    all_hist = {}
    cat_bytes = {"decoder_runtime": 0, "embedding_host": 0, "vision_aligner": 0, "mtp": 0, "ngram": 0}
    quantized_modules = 0
    mtp_storage_modules = 0
    routed_expert_bytes = 0
    for module, rec in storage.items():
        if not isinstance(rec, dict):
            continue
        cat = tensor_category(str(module))
        stored = rec.get("stored_tensors")
        if isinstance(stored, dict):
            for _tname, trec in stored.items():
                if isinstance(trec, dict):
                    try:
                        nbytes = int(trec.get("n_bytes") or 0)
                        cat_bytes[cat] += nbytes
                        if (".experts." in str(module) or ".ffn.experts." in str(module)) and not is_mtp_module(str(module)):
                            routed_expert_bytes += nbytes
                    except Exception:
                        pass
        if is_mtp_module(str(module)):
            mtp_storage_modules += 1
        bpw = rec.get("bits_per_weight")
        if bpw is not None:
            try:
                bpwf = float(bpw)
            except Exception:
                continue
            quantized_modules += 1
            key = f"{bpwf:g}"
            all_hist[key] = all_hist.get(key, 0) + 1
            if (".experts." in str(module) or ".ffn.experts." in str(module)) and not is_mtp_module(str(module)):
                expert_hist[key] = expert_hist.get(key, 0) + 1
    out["expert_bitrates"] = dict(sorted(expert_hist.items(), key=lambda kv: float(kv[0])))
    out["all_bitrates"] = dict(sorted(all_hist.items(), key=lambda kv: float(kv[0])))
    out["unsupported_expert_bitrates"] = sorted(
        float(x) for x in expert_hist if float(x) not in ALLOWED_EXPERT_BPW
    )
    out["tensor_bytes_by_category"] = cat_bytes
    out["quantized_module_count"] = quantized_modules
    out["mtp_tensor_storage_modules"] = mtp_storage_modules
    out["routed_expert_bytes"] = routed_expert_bytes
    return out


def analyze_weight_map(weight_map):
    keys = list(weight_map or {})
    lower = [k.lower() for k in keys]
    return {
        "tensor_entries": len(keys),
        "mul1_entries": sum(1 for k in lower if k.endswith(".mul1")),
        "mcg_entries": sum(1 for k in lower if k.endswith(".mcg") or ".mcg." in k),
        "trellis_entries": sum(1 for k in lower if k.endswith(".trellis")),
        "has_mtp": any(re.search(r"(?:^|[.])mtp(?:[0-9]+)?[.]", k) for k in lower),
        "has_dspark_confidence": any("confidence_head" in k for k in lower),
        "has_vision": any(is_vision_module(k) for k in lower),
        "has_embedded_ngram_tensors": any("ngram_embedding" in k for k in lower),
        "has_embedded_engram_embeddings": any("engram.embed" in k for k in lower),
        "shard_count": len(set(weight_map.values())) if weight_map else 0,
    }


def _int_meta(meta, key):
    try:
        return int(meta.get(key))
    except Exception:
        return None


def validate_ngram_header(ngram):
    """Validate native EXL3 PLE ngram sidecar metadata and packed row shapes."""
    if not ngram:
        return {"present": False, "native_supported": False, "validation_errors": [], "total_bytes": 0}
    meta = ngram.get("metadata") or {}
    errors = []
    fmt = meta.get("format")
    if fmt != "exl3_ngram_trellis":
        errors.append(f"sidecar metadata format {fmt!r} is not exl3_ngram_trellis")
    if str(meta.get("version", "")) != "1":
        errors.append(f"unsupported exl3_ngram_trellis version {meta.get('version')!r}")
    if meta.get("codebook") != "mul1":
        errors.append(f"unsupported exl3_ngram_trellis codebook {meta.get('codebook')!r}")
    k = _int_meta(meta, "K")
    row_dim = _int_meta(meta, "row_dim")
    rows_meta = _int_meta(meta, "rows")
    shard_rows_meta = _int_meta(meta, "shard_rows")
    if k is None or not (1 <= k <= 8):
        errors.append(f"invalid exl3_ngram_trellis K={meta.get('K')!r}")
    if row_dim is None or not (0 < (row_dim or 0) <= 256):
        errors.append(f"invalid exl3_ngram_trellis row_dim={meta.get('row_dim')!r}")
    words = None
    if k is not None and row_dim is not None:
        if (row_dim * k) % 16:
            errors.append(f"row_dim*K={row_dim * k} is not a multiple of 16 bits")
        else:
            words = 1 + (row_dim * k) // 16
    total_rows = 0
    trellis_count = 0
    for name, rec in (ngram.get("tensors") or {}).items():
        if "ngram_embedding" not in name or not str(name).endswith(".trellis"):
            continue
        trellis_count += 1
        shape = rec.get("shape") or []
        if rec.get("dtype") != "I16" or len(shape) != 2 or words is None or int(shape[1]) != words or int(shape[0]) <= 0:
            errors.append(
                f"invalid packed ngram trellis {name}: dtype={rec.get('dtype')} shape={shape}, expected I16 [rows,{words}]"
            )
            continue
        rows = int(shape[0])
        total_rows += rows
        if shard_rows_meta is not None and rows != shard_rows_meta:
            errors.append(f"ngram shard {name} rows={rows} does not match shard_rows={shard_rows_meta}")
    if not trellis_count:
        errors.append("no ngram_embedding .trellis tensors found in sidecar")
    if rows_meta is not None and total_rows and total_rows != rows_meta:
        errors.append(f"ngram tensor row total {total_rows} does not match metadata rows={rows_meta}")

    return {
        "present": True,
        "format": fmt,
        "version": meta.get("version"),
        "codebook": meta.get("codebook"),
        "K": k,
        "rows": rows_meta,
        "row_dim": row_dim,
        "row_words": words,
        "shard_rows": shard_rows_meta,
        "trellis_count": trellis_count,
        "tensor_row_total": total_rows,
        "total_bytes": ngram.get("total_bytes", 0),
        "native_supported": not errors,
        "validation_errors": errors,
    }


def detect_family(config, label):
    text_cfg = config.get("text_config") if isinstance(config.get("text_config"), dict) else {}
    model_type = str(config.get("model_type") or text_cfg.get("model_type") or "").lower()
    archs = config.get("architectures") or text_cfg.get("architectures") or []
    arch = " ".join(str(x) for x in archs).lower()
    lab = label.lower()
    if "deepseek_v41" in model_type or "deepseekv41" in arch or "deepseek-v4.1" in lab:
        generation = "1214" if "1214" in lab else ("1017" if "1017" in lab else "unknown")
        return {"key": "deepseek_v41", "name": f"DeepSeek-V4.1-Flash ({generation})", "generation": generation}
    if "qwen4" in model_type or "qwen4" in arch or "qwen4" in lab or "qwen3.8" in lab:
        if (
            "qwen4_exp" in model_type
            or "qwen4exp" in arch.replace("-", "")
            or "flash-next" in lab
            or "qwen3.8" in lab
        ):
            return {"key": "qwen4_exp", "name": "Qwen3.8-Flash-Next 180B (qwen4_exp)", "generation": "180b"}
        n_experts = config.get("num_experts") or config.get("n_routed_experts") or text_cfg.get("num_experts") or text_cfg.get("n_routed_experts")
        if "moe" in model_type or "moe" in arch or "35b-a3b" in lab or n_experts:
            return {"key": "qwen4_moe", "name": "Qwen4-35B-A3B / Qwen4 MoE", "generation": "unknown"}
        return {"key": "qwen4_dense", "name": "Qwen4 dense/hybrid", "generation": "unknown"}
    if "gemma" in model_type or "gemma" in arch or "gemma" in lab:
        return {"key": "gemma4", "name": "Gemma-4", "generation": "unknown"}
    if "lfm" in model_type or "lfm" in arch or "lfm" in lab:
        return {"key": "lfm", "name": "LiquidAI LFM", "generation": "unknown"}
    if "minicpmo" in model_type or "minicpmo" in arch or "minicpm-o" in lab:
        return {"key": "minicpmo", "name": "MiniCPM-o 5.5 (Omni 38B-A3B)", "generation": "5.5"}
    if "gpt" in model_type or "gpt" in arch or "gpt-oss" in lab:
        return {"key": "gpt_oss", "name": "GPT-OSS", "generation": "unknown"}
    return {"key": model_type or arch or "unknown", "name": model_type or arch or "unknown", "generation": "unknown"}


def engram_download_command(generation):
    if generation == "1214":
        return (
            "hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \\\n"
            "  --include \"model-00047-of-00048.safetensors\" \"model-00048-of-00048.safetensors\" \"config.json\" \"inference/*\" \\\n"
            "  --local-dir ~/models/dsv41-1214-engram"
        )
    if generation == "1017":
        return (
            "hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 \\\n"
            "  --include \"model-00047-of-00048.safetensors\" \"model-00048-of-00048.safetensors\" \\\n"
            "  --local-dir ~/models/dsv41-1017-engram"
        )
    return "Download the two matching model-00047/00048 Engram shards from the same DeepSeek-V4.1 release as the model."


def inspect_local(target):
    root = Path(target).expanduser()
    if not root.is_dir():
        raise RuntimeError(f"Fail-closed: {target} is not a local directory")
    cfg_path = root / "config.json"
    if not cfg_path.exists():
        raise RuntimeError(f"Fail-closed: missing config.json in {root}")
    config = json.loads(cfg_path.read_text())
    qcfg = None
    qpath = root / "quantization_config.json"
    if qpath.exists():
        qcfg = json.loads(qpath.read_text())
    elif isinstance(config.get("quantization_config"), dict):
        qcfg = config["quantization_config"]

    index_path = root / "model.safetensors.index.json"
    if not index_path.exists():
        matches = sorted(root.glob("*.safetensors.index.json"))
        index_path = matches[0] if matches else None
    weight_map = {}
    total_size = 0
    if index_path:
        idx = json.loads(index_path.read_text())
        weight_map = idx.get("weight_map", {}) if isinstance(idx.get("weight_map"), dict) else {}
        total_size = int((idx.get("metadata") or {}).get("total_size") or 0)
    else:
        for st in sorted(root.glob("*.safetensors")):
            if st.name == "ngram_embedding.safetensors":
                continue
            hdr = read_local_safetensors_header(st)
            for name in hdr["tensor_names"]:
                weight_map[name] = st.name
            total_size += st.stat().st_size

    ngram = None
    npath = root / "ngram_embedding.safetensors"
    if npath.exists():
        ngram = read_local_safetensors_header(npath)
    return {
        "input": str(root),
        "input_kind": "local",
        "config": config,
        "quant": analyze_quant_config(qcfg),
        "weight_map": weight_map,
        "weight_stats": analyze_weight_map(weight_map),
        "model_total_bytes": total_size,
        "ngram_header": ngram,
        "remote_files": [],
    }


def inspect_remote(repo, revision="main"):
    api = fetch_hf_api(repo, revision)
    files = [s.get("rfilename") for s in api.get("siblings", []) if isinstance(s, dict) and s.get("rfilename")]
    config_data = fetch_remote_file(repo, "config.json", revision, required=True)
    config = load_json_bytes(config_data, "config.json")
    quant_analysis = None
    try:
        quant_analysis = analyze_quant_config_stream(stream_remote_lines(repo, "quantization_config.json", revision))
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise RuntimeError(f"network inspection failed for {repo}/quantization_config.json: HTTP {exc.code}") from exc
    if quant_analysis is None and isinstance(config.get("quantization_config"), dict):
        quant_analysis = analyze_quant_config(config["quantization_config"])
    if quant_analysis is None:
        quant_analysis = analyze_quant_config(None)

    idata = fetch_remote_file(repo, "model.safetensors.index.json", revision, required=False)
    weight_map = {}
    total_size = 0
    if idata:
        idx = load_json_bytes(idata, "model.safetensors.index.json")
        weight_map = idx.get("weight_map", {}) if isinstance(idx.get("weight_map"), dict) else {}
        total_size = int((idx.get("metadata") or {}).get("total_size") or 0)
    elif "model.safetensors" in files:
        hdr = read_remote_safetensors_header(repo, "model.safetensors", revision)
        weight_map = {name: "model.safetensors" for name in hdr["tensor_names"]}
        total_size = int(hdr["total_bytes"])

    ngram = None
    if "ngram_embedding.safetensors" in files or not files:
        try:
            ngram = read_remote_safetensors_header(repo, "ngram_embedding.safetensors", revision)
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
        except RuntimeError:
            ngram = None
    return {
        "input": repo,
        "input_kind": "huggingface",
        "revision": revision,
        "config": config,
        "quant": quant_analysis,
        "weight_map": weight_map,
        "weight_stats": analyze_weight_map(weight_map),
        "model_total_bytes": total_size,
        "ngram_header": ngram,
        "remote_files": files,
    }


def compatibility_report(report):
    q = report["quant"]
    ws = report["weight_stats"]
    family = report["family"]
    errors = []
    warnings = []
    notes = []
    method = q.get("quant_method")
    if method == "exl3":
        if q.get("codebook") == "mul1":
            notes.append("EXL3 codebook mul1: compatible with the zero-conversion xe-serve loader")
        elif q.get("codebook"):
            errors.append(f"EXL3 codebook {q.get('codebook')!r} is not mul1; xe-serve rejects it fail-closed")
        else:
            warnings.append("EXL3 codebook is not declared; inspect .mul1 scalars before serving")
        allowed_bpw = ALLOWED_DEEPSEEK_EXPERT_BPW if family["key"] == "deepseek_v41" else ALLOWED_EXPERT_BPW
        bad_expert_bpw = [x for x in (q.get("unsupported_expert_bitrates") or []) if float(x) not in allowed_bpw]
        if bad_expert_bpw:
            bpw_range = "1.0..6.0" if family["key"] == "deepseek_v41" else "2.0..6.0"
            vals = ", ".join(f"{x:g}" for x in bad_expert_bpw)
            errors.append(f"expert bitrate(s) outside the xe-serve kernel set {bpw_range} bpw: {vals}")
        if ws["mcg_entries"]:
            errors.append(f"found {ws['mcg_entries']} .mcg tensor entries; xe-serve is mul1-first")
        if not ws["mul1_entries"]:
            warnings.append("no .mul1 scalar entries found in the safetensors index")
    elif method == "compressed-tensors" and family["key"] == "minicpmo":
        cfg_qc = (report.get("config") or {}).get("quantization_config") or {}
        fmt = cfg_qc.get("format")
        groups = cfg_qc.get("config_groups") if isinstance(cfg_qc.get("config_groups"), dict) else {}
        grp = next(iter(groups.values()), {}) if groups else {}
        wspec = grp.get("weights") if isinstance(grp.get("weights"), dict) else {}
        if (
            fmt == "pack-quantized"
            and grp.get("input_activations") is None
            and wspec.get("num_bits") == 4
            and wspec.get("group_size") == 128
            and wspec.get("symmetric") is True
            and wspec.get("strategy") == "group"
            and wspec.get("type") == "int"
        ):
            notes.append("compressed-tensors pack-quantized symmetric INT4 g128: native MiniCPM-o 5.5 W4A16 loader supported")
        else:
            errors.append(
                f"MiniCPM-o 5.5 compressed-tensors recipe unsupported (format={fmt!r}, weights={wspec!r}; "
                "expected pack-quantized symmetric INT4 group_size=128 weight-only)"
            )
    elif method:
        warnings.append(f"quant_method {method!r} is not EXL3; this report is informational, not an EXL3 compatibility proof")
    else:
        warnings.append("no quantization_config.json found; format cannot be verified by this tool")

    ns = report.get("ngram_status") or {}
    if ns.get("present"):
        if ns.get("native_supported"):
            notes.append(
                f"native exl3_ngram_trellis PLE sidecar supported zero-conversion "
                f"(K={ns.get('K')}, row_dim={ns.get('row_dim')}, {ns.get('trellis_count')} trellis shard(s))"
            )
        else:
            for err in ns.get("validation_errors") or []:
                errors.append(f"invalid ngram_embedding.safetensors: {err}")

    if q.get("mtp_bits") is not None:
        notes.append(f"mtp_bits declared: {q['mtp_bits']} bpw")
    if ws.get("has_mtp") and q.get("quant_method") == "exl3":
        if int(q.get("mtp_tensor_storage_modules") or 0) == 0 and q.get("mtp_bits") is not None:
            notes.append(
                "embedded mtp.* tensors are covered by the root mtp_bits fallback; omission from tensor_storage is supported"
            )
        elif int(q.get("mtp_tensor_storage_modules") or 0) > 0:
            notes.append("embedded mtp.* tensors have explicit EXL3 tensor_storage metadata")
    if family["key"] == "deepseek_v41":
        if ws["has_mtp"]:
            bpp = f" at {q.get('mtp_bits')} bpw" if q.get("mtp_bits") is not None else ""
            notes.append(f"DSpark mtp.* tensors bundled{bpp}; --dspark is usable after full validation")
        else:
            notes.append("DSpark mtp.* tensors absent; launch without --dspark")
    elif ws["has_mtp"]:
        notes.append("MTP tensors present in the safetensors index")

    return {"errors": errors, "warnings": warnings, "notes": notes, "compatible": not errors}


def qwen4_exp_fit_matrix(report):
    """Weight-only B70 topology matrix for the 180B qwen4_exp EXL3 layout."""
    q = report.get("quant") or {}
    qcat = q.get("tensor_bytes_by_category") or {}
    routed_gib = gib(q.get("routed_expert_bytes", 0))
    decoder_gib = gib(qcat.get("decoder_runtime", 0))
    spine_gib = max(0.0, decoder_gib - routed_gib)
    known = sum(float(qcat.get(k, 0) or 0) for k in ("decoder_runtime", "embedding_host", "vision_aligner", "mtp"))
    # Upstream qwen4_exp checkpoints omit mtp.* (and commonly vision.*) from tensor_storage even though
    # those bytes are present in the safetensors index. Carry the difference as conservative GPU-resident
    # sidecar bytes rather than silently under-estimating the fit.
    unaccounted_gib = max(0.0, gib(report.get("model_total_bytes", 0)) - gib(known))
    sidecar_gib = gib(qcat.get("mtp", 0) + qcat.get("vision_aligner", 0)) + unaccounted_gib
    core_1x = spine_gib + sidecar_gib
    host_gib = math.ceil((routed_gib - 1e-9) * 10.0) / 10.0
    total = spine_gib + routed_gib + sidecar_gib
    usable = 31.5
    reserve = 1.25

    def mode(key, label, weight, note):
        return {
            "mode": key,
            "label": label,
            "fit": bool(weight + reserve <= usable),
            "weights_gib_per_gpu": round(weight, 2),
            "note": note,
        }

    modes = [
        mode("1x_b70_host_mirror", "1x B70 host expert mirror", core_1x,
             f"routed experts mirrored in host RAM (--moe-host-gb {host_gib:.1f}); PLE table streamed with --ngram-residency nvme"),
        mode("2x_b70_ep2", "2x B70 --ep 2", core_1x + routed_gib / 2.0,
             "spine/shared/MTP replicated, routed experts split across ranks"),
        mode("2x_b70_pp2", "2x B70 --pp 2", total / 2.0,
             "layer-pipeline estimate; final stage placement is computed by the engine census"),
        mode("2x_b70_tp2", "2x B70 --tp 2", total * 0.525,
             "half weights plus 2.5% replicated small-tensor overhead"),
    ]
    return {
        "routed_experts_gib": round(routed_gib, 3),
        "spine_gib": round(spine_gib, 3),
        "unaccounted_sidecar_gib": round(unaccounted_gib, 3),
        "host_expert_mirror_gib": host_gib,
        "modes": modes,
    }


def evaluate_hardware(report, vram_gb, gpus, ram_gb, disk_gb):
    if vram_gb is None and ram_gb is None and disk_gb is None:
        return None
    gpus = int(gpus or 1)
    total_vram = float(vram_gb or 0) * gpus
    qcat = report["quant"].get("tensor_bytes_by_category") or {}
    decoder_gib = gib(qcat.get("decoder_runtime", 0))
    total_model_gib = gib(report["model_total_bytes"])
    ngram_gib = gib((report.get("ngram_header") or {}).get("total_bytes", 0))
    external_engram_gib = DEEPSEEK_ENGRAM_GIB if report.get("external_engram_required") else 0.0
    disk_need = total_model_gib + ngram_gib + external_engram_gib
    lines = []
    verdict = "unknown"
    launch = None

    if disk_gb is not None:
        if float(disk_gb) >= disk_need:
            lines.append(f"disk: fits ({float(disk_gb):.1f} GiB supplied >= {disk_need:.1f} GiB required)")
        else:
            lines.append(f"disk: NOT enough ({float(disk_gb):.1f} GiB supplied < {disk_need:.1f} GiB required)")
            verdict = "no-disk"

    fam = report["family"]["key"]
    if fam == "qwen4_exp":
        fitm = qwen4_exp_fit_matrix(report)
        host_gib = fitm["host_expert_mirror_gib"]
        cfg = report.get("config") or {}
        tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        try:
            max_seq = int(tc.get("max_position_embeddings") or 262144)
        except Exception:
            max_seq = 262144
        mtp = " --mtp-k 2" if report["weight_stats"].get("has_mtp") else ""
        for m in fitm["modes"]:
            state = "fit" if m["fit"] else "NO FIT"
            lines.append(f"qwen4_exp {m['label']}: {state} (~{m['weights_gib_per_gpu']:.2f} GiB weights/GPU before KV; {m['note']})")
        if vram_gb is None or ram_gb is None:
            verdict = "incomplete-hardware-input"
            lines.append("pass --vram-gb, --gpus, and --ram-gb for a qwen4_exp fit verdict")
        elif gpus >= 2 and float(vram_gb) >= 32:
            if verdict == "unknown":
                verdict = "multi-gpu-fit-estimate"
            lines.append(
                f"VRAM: 2-GPU qwen4_exp fit estimate ({total_vram:.1f} GiB total; use --pp auto/--pp 2, --ep 2, or --tp 2)"
            )
            launch = (
                f"xe-serve serve --model <model-dir> --pp auto --devices all --kv-quant k8v4 "
                f"--max-seq {max_seq}{mtp}"
            )
        elif float(vram_gb) >= 32:
            ram_needed = host_gib + 20.0
            if float(ram_gb) >= ram_needed:
                if verdict == "unknown":
                    verdict = "host-offload-fit-estimate"
                lines.append(
                    f"VRAM/RAM: full expert-mirror fit estimate ({host_gib:.1f} GiB routed experts in host RAM; "
                    f"PLE stays on NVMe, so {float(ram_gb):.1f} GiB RAM covers the mirror plus runtime/OS headroom)"
                )
            else:
                verdict = "fit-nvme-heavy"
                lines.append(
                    f"RAM: below the zero-stall full expert mirror target ({float(ram_gb):.1f} GiB < ~{ram_needed:.1f} GiB); "
                    "the engine can stream cold experts from NVMe at lower speed"
                )
            launch = (
                f"xe-serve serve --model <model-dir> --moe-cache-slots auto --moe-host-gb {host_gib:.1f} "
                f"--ngram-residency nvme --kv-quant k8v4 --max-seq {max_seq}{mtp}"
            )
        else:
            verdict = "not-fit"
            lines.append(f"VRAM: NOT fit for qwen4_exp 180B on one card ({float(vram_gb):.1f} GiB per GPU; use a 32 GB B70-class card or 2 GPUs)")
        return {
            "verdict": verdict,
            "gpus": gpus,
            "vram_gb_per_gpu": vram_gb,
            "total_vram_gb": total_vram if vram_gb is not None else None,
            "ram_gb": ram_gb,
            "disk_gb": disk_gb,
            "disk_required_gib": disk_need,
            "decoder_runtime_weight_gib": decoder_gib,
            "qwen4_exp_fit": fitm,
            "lines": lines,
            "launch_suggestion": launch,
        }
    if fam == "deepseek_v41":
        host = max(4, int(float(ram_gb or 0) - 24)) if ram_gb is not None else None
        if vram_gb is None or ram_gb is None:
            verdict = "incomplete-hardware-input"
            lines.append("DeepSeek verdict needs both --vram-gb/--gpus and --ram-gb")
        elif total_vram < 30:
            verdict = "not-fit"
            lines.append(f"VRAM: NOT fit ({total_vram:.1f} GiB total below the practical 32 GiB minimum)")
        elif float(ram_gb) < 64:
            verdict = "not-fit"
            lines.append(f"RAM: NOT recommended ({float(ram_gb):.1f} GiB below the practical 64 GiB minimum)")
        elif verdict != "no-disk":
            if gpus >= 4 and float(ram_gb) >= 128:
                verdict = "high-residency-fit"
            elif gpus >= 2:
                verdict = "reference-fit"
            else:
                verdict = "fit-nvme-heavy"
            lines.append(
                f"VRAM/RAM: {verdict} ({total_vram:.1f} GiB total VRAM, {float(ram_gb):.1f} GiB RAM, host cache budget {host} GiB)"
            )
        if host is not None:
            pp = "--pp auto --devices all " if gpus > 1 else ""
            seq = "131072" if gpus > 1 else "65536"
            launch = (
                f"xe-serve serve --model <model-dir> --engram-dir <engram-dir> {pp}"
                f"--moe-host-gb {host} --max-seq {seq} --dspark 5 --compact-threshold 0.85"
            )
    else:
        mtp_gib = gib(qcat.get("mtp", 0)) if report["weight_stats"].get("has_mtp") else 0.0
        estimated = (decoder_gib + mtp_gib) or total_model_gib
        reserve = 1.75 * gpus
        need = estimated + reserve
        if vram_gb is None:
            verdict = "incomplete-hardware-input"
            lines.append("pass --vram-gb for a VRAM fit verdict")
        elif total_vram >= need:
            verdict = "resident-fit-estimate" if verdict == "unknown" else verdict
            lines.append(
                f"VRAM: resident fit estimate ({fmt_gib(estimated)} runtime decoder weights + {reserve:.2f} GiB reserve <= {total_vram:.1f} GiB total)"
            )
        elif ram_gb is not None:
            host_available = max(0.0, float(ram_gb) - 8.0)
            if total_vram + host_available >= need:
                verdict = "host-offload-fit-estimate" if verdict == "unknown" else verdict
                lines.append(
                    f"VRAM/RAM: tiered MoE/offload fit estimate (needs {need:.2f} GiB; VRAM+pinned-host budget {total_vram + host_available:.2f} GiB)"
                )
            else:
                verdict = "not-fit-estimate"
                lines.append(f"VRAM/RAM: NOT fit estimate (needs {need:.2f} GiB before KV/context)")
        else:
            verdict = "not-fit-estimate"
            lines.append(f"VRAM: below resident estimate ({total_vram:.1f} GiB total < {need:.2f} GiB before KV/context)")
        lines.append("estimate is weights/runtime-reserve only; context KV, concurrency, vision, and drafters add memory")

    return {
        "verdict": verdict,
        "gpus": gpus,
        "vram_gb_per_gpu": vram_gb,
        "total_vram_gb": total_vram if vram_gb is not None else None,
        "ram_gb": ram_gb,
        "disk_gb": disk_gb,
        "disk_required_gib": disk_need,
        "decoder_runtime_weight_gib": decoder_gib,
        "lines": lines,
        "launch_suggestion": launch,
    }


def finalize_report(base, hardware_args):
    family = detect_family(base["config"], base["input"])
    base["family"] = family
    ws = base["weight_stats"]
    base["ngram_status"] = validate_ngram_header(base.get("ngram_header"))
    base["external_engram_required"] = bool(
        family["key"] == "deepseek_v41" and not ws.get("has_embedded_engram_embeddings")
    )
    base["engram_download_command"] = engram_download_command(family.get("generation")) if family["key"] == "deepseek_v41" else None
    base["compatibility"] = compatibility_report(base)
    base["hardware"] = evaluate_hardware(base, *hardware_args)
    slim = dict(base)
    slim.pop("weight_map", None)
    slim.pop("remote_files", None)
    slim.pop("config", None)
    return slim


def inspect_target(target, revision="main", hardware_args=(None, 1, None, None)):
    path = Path(target).expanduser()
    if path.exists():
        base = inspect_local(str(path))
    else:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", target):
            raise RuntimeError(
                f"Fail-closed: {target!r} is neither an existing local directory nor a Hugging Face repo id of the form namespace/name"
            )
        base = inspect_remote(target, revision)
    return finalize_report(base, hardware_args)


def print_human(report):
    q = report["quant"]
    ws = report["weight_stats"]
    comp = report["compatibility"]
    print(f"xe-serve quant compatibility report: {report['input']}")
    print(f"  input: {report['input_kind']}" + (f" @ {report.get('revision')}" if report.get("revision") else ""))
    print(f"  model family: {report['family']['name']}")
    print(f"  weight index: {fmt_gib(gib(report['model_total_bytes']))} across {ws['shard_count']} shard(s), {ws['tensor_entries']} tensor entries")
    if q["present"]:
        cal = q.get("calibration") or {}
        cal_s = ""
        if cal.get("rows") and cal.get("cols"):
            cal_s = f", calibration {cal.get('rows')}x{cal.get('cols')}"
        print(
            "  quantization: "
            f"{q.get('quant_method')} bits={q.get('bits')} head_bits={q.get('head_bits')} "
            f"codebook={q.get('codebook')} mtp_bits={q.get('mtp_bits')}{cal_s}"
        )
        if q.get("expert_bitrates"):
            hist = ", ".join(f"{k}bpw x{v}" for k, v in q["expert_bitrates"].items())
            print(f"  expert bitrates: {hist}")
        else:
            print("  expert bitrates: none declared/found")
    else:
        print("  quantization: no quantization_config found")
    print(f"  EXL3 tensor markers: .mul1={ws['mul1_entries']}, .trellis={ws['trellis_entries']}, .mcg={ws['mcg_entries']}")
    print(f"  bundled sidecars: mtp={'yes' if ws['has_mtp'] else 'no'}, vision={'yes' if ws['has_vision'] else 'no'}")
    ns = report["ngram_status"]
    if ns["present"]:
        print(
            f"  PLE/ngram sidecar: {ns.get('format') or 'present'} rows={ns.get('rows')} row_dim={ns.get('row_dim')} "
            f"size={fmt_gib(gib(ns['total_bytes']))}"
        )
    else:
        print("  PLE/ngram sidecar: absent")
    if report["external_engram_required"]:
        print(f"  external Engram: REQUIRED (~{DEEPSEEK_ENGRAM_GIB:.0f} GiB, matching {report['family']['generation']} release)")
        print("  Engram download:")
        for line in report["engram_download_command"].splitlines():
            print(f"    {line}")
    elif report["family"]["key"] == "deepseek_v41":
        print("  external Engram: embedded embeddings detected; still validate schema before serving")

    print("  compatibility:")
    for note in comp["notes"]:
        print(f"    [ok] {note}")
    for warn in comp["warnings"]:
        print(f"    [warn] {warn}")
    for err in comp["errors"]:
        print(f"    [fail] {err}")
    print(f"  verdict: {'COMPATIBLE' if comp['compatible'] else 'NOT COMPATIBLE'} (static inspection)")

    hw = report.get("hardware")
    if hw:
        print("  hardware fit:")
        for line in hw["lines"]:
            print(f"    {line}")
        print(f"    disk required estimate: {hw['disk_required_gib']:.1f} GiB")
        if hw.get("decoder_runtime_weight_gib"):
            print(f"    decoder runtime weight estimate: {hw['decoder_runtime_weight_gib']:.2f} GiB")
        print(f"    verdict: {hw['verdict']}")
        if hw.get("launch_suggestion"):
            print("    launch suggestion:")
            print(f"      {hw['launch_suggestion']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", help="Hugging Face repo id (namespace/name) or local checkpoint directory")
    ap.add_argument("--revision", default="main", help="Hugging Face revision (default: main)")
    ap.add_argument("--vram-gb", type=float, help="VRAM per GPU in GB/GiB-class units")
    ap.add_argument("--gpus", type=int, default=1, help="number of GPUs (default: 1)")
    ap.add_argument("--ram-gb", type=float, help="host RAM in GB/GiB-class units")
    ap.add_argument("--disk-gb", type=float, help="free disk in GB/GiB-class units")
    ap.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = ap.parse_args(argv)
    try:
        report = inspect_target(
            args.target,
            revision=args.revision,
            hardware_args=(args.vram_gb, args.gpus, args.ram_gb, args.disk_gb),
        )
    except Exception as exc:
        if args.json:
            print(json.dumps({"error": str(exc)}, indent=2))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print_human(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
