#!/usr/bin/env python3
"""Turn measured kernel telemetry into floors, waves, and the kernel-doctor page to open. Stdlib only."""
import argparse
import json
import math
import sys

SKUS = {
    "b70": {
        "target": "bmg_g31",
        "xe_cores": 32,
        "pin_bw": 608.0,
        "sust_bw": 525.0,
        "xmx_tflops": 80.0,
        "xmx_derived": False,
    },
    "b580": {
        "target": "bmg_g21",
        "xe_cores": 20,
        "pin_bw": 456.0,
        "sust_bw": 392.0,
        "xmx_tflops": 50.0,
        "xmx_derived": True,
    },
    "b570": {
        "target": "bmg_g21",
        "xe_cores": 18,
        "pin_bw": 380.0,
        "sust_bw": 327.0,
        "xmx_tflops": 45.0,
        "xmx_derived": True,
    },
    "b50": {
        "target": "bmg_g21",
        "xe_cores": 16,
        "pin_bw": 224.0,
        "sust_bw": 193.0,
        "xmx_tflops": 40.0,
        "xmx_derived": True,
    },
}


def hardware_config(sku, grf, bw_gb_s=None, xe_cores=None):
    base = dict(SKUS[sku])
    cores = xe_cores if xe_cores is not None else base["xe_cores"]
    if xe_cores is not None:
        base["xmx_tflops"] = 80.0 * xe_cores / 32.0
    if bw_gb_s is not None:
        base["sust_bw"] = bw_gb_s
    base["xe_cores"] = cores
    base["hw_threads"] = cores * (64 if grf == 128 else 32)
    return base


def diagnose(us, nbytes, flops, workgroups, sg_per_wg, grf, spill, sku="b70",
             bw_gb_s=None, xe_cores=None, loaded_bytes=0.0, canary_drift_pct=0.0,
             replay="unknown"):
    hw = hardware_config(sku, grf, bw_gb_s, xe_cores)
    mem_us = nbytes / (hw["sust_bw"] * 1e3) if nbytes > 0 else 0.0
    xmx_us = flops / (hw["xmx_tflops"] * 1e6) if flops > 0 else 0.0
    waves = workgroups * sg_per_wg / hw["hw_threads"]
    tail = (1.0 < waves < 4.0) and ((waves % 1.0) > 0.01)
    achieved_gb_s = nbytes / us / 1e3 if us > 0 else 0.0
    amplification = loaded_bytes / nbytes if loaded_bytes > 0 else None
    l2_cached_hint = achieved_gb_s > hw["pin_bw"]

    if spill > 0:
        page = "04-registers"
        reason = f"{spill} B spill"
    elif canary_drift_pct > 5.0:
        page = "09-measurement"
        reason = f"canary drift {canary_drift_pct:.1f}% exceeds 5%"
    elif amplification is not None and amplification > 1.1:
        page = "07-redundant-work"
        reason = f"load amplification {amplification:.2f}x"
    elif mem_us > 0 and mem_us >= xmx_us and us <= 1.25 * mem_us:
        page = "01-bandwidth"
        reason = f"within {us / mem_us:.2f}x of the memory floor"
        if l2_cached_hint:
            reason += (
                f"; modeled bandwidth {achieved_gb_s:.0f} GB/s exceeds pin bandwidth "
                f"{hw['pin_bw']:.0f} GB/s, so cache reuse is likely: check cold DRAM or remove the intermediate"
            )
    elif us < 20.0:
        page = "03-launch"
        if replay in ("cl", "graph"):
            replay_note = "replay is on; do not fuse if GRF, spill, or barrier cost rises"
        else:
            replay_note = "replay is eager/unknown; check command-list or graph replay before fusing"
        reason = f"only {us:.1f} us per launch; {replay_note}"
    elif waves < 1.0 or tail:
        page = "02-occupancy"
        reason = f"{waves:.2f} waves"
    elif xmx_us > mem_us and xmx_us > 0:
        page = "06-compute"
        reason = f"XMX floor dominates ({xmx_us:.1f} us vs memory {mem_us:.1f} us)"
    else:
        page = "07-redundant-work"
        reason = "threads covered but floor is far: check re-reads (07), then barriers/SLM (05) and XMX/unpack (06)"

    return {
        "sku": sku,
        "target": hw["target"],
        "xe_cores": hw["xe_cores"],
        "grf": grf,
        "hw_threads": hw["hw_threads"],
        "mem_us": mem_us,
        "xmx_us": xmx_us,
        "xmx_derived": hw["xmx_derived"],
        "measured_us": us,
        "achieved_gb_s": achieved_gb_s,
        "pin_bw_gb_s": hw["pin_bw"],
        "sust_bw_gb_s": hw["sust_bw"],
        "l2_cached_hint": l2_cached_hint,
        "waves": waves,
        "tail_wave": tail,
        "amplification": amplification,
        "canary_drift_pct": canary_drift_pct,
        "replay": replay,
        "page": page,
        "open": f"references/kernel-doctor/{page}.md",
        "reason": reason,
    }


def finite_positive(parser, name, value, allow_zero=False):
    if not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        op = "non-negative" if allow_zero else "positive"
        parser.error(f"--{name} must be a finite {op} number")


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--us", type=float, required=True, help="median kernel time in microseconds")
    ap.add_argument("--bytes", type=float, required=True, help="unique or modeled bytes read plus written")
    ap.add_argument("--flops", type=float, default=0.0)
    ap.add_argument("--workgroups", type=int, required=True)
    ap.add_argument("--sg-per-wg", type=int, required=True)
    ap.add_argument("--grf", type=int, choices=[128, 256], default=128)
    ap.add_argument("--spill", type=int, default=0)
    ap.add_argument("--sku", choices=sorted(SKUS), default="b70")
    ap.add_argument("--bw-gb-s", type=float, default=None, help="override sustained bandwidth in GB/s")
    ap.add_argument("--xe-cores", type=int, default=None, help="override Xe-core count")
    ap.add_argument("--loaded-bytes", type=float, default=0.0, help="bytes loaded by all workgroups before deduplication")
    ap.add_argument("--canary-drift-pct", type=float, default=0.0)
    ap.add_argument("--replay", choices=["unknown", "eager", "cl", "graph"], default="unknown")
    ap.add_argument("--json", action="store_true")
    return ap


def validate(ap, a):
    finite_positive(ap, "us", a.us)
    finite_positive(ap, "bytes", a.bytes, allow_zero=True)
    finite_positive(ap, "flops", a.flops, allow_zero=True)
    finite_positive(ap, "loaded-bytes", a.loaded_bytes, allow_zero=True)
    finite_positive(ap, "canary-drift-pct", a.canary_drift_pct, allow_zero=True)
    if a.bw_gb_s is not None:
        finite_positive(ap, "bw-gb-s", a.bw_gb_s)
    if a.workgroups <= 0:
        ap.error("--workgroups must be positive")
    if a.sg_per_wg <= 0:
        ap.error("--sg-per-wg must be positive")
    if a.xe_cores is not None and a.xe_cores <= 0:
        ap.error("--xe-cores must be positive")
    if a.spill < 0:
        ap.error("--spill must be non-negative")
    if a.loaded_bytes > 0 and a.bytes == 0:
        ap.error("--loaded-bytes requires --bytes to be positive so amplification is defined")


def rounded(result):
    out = dict(result)
    for key in ("mem_us", "xmx_us", "measured_us", "achieved_gb_s", "pin_bw_gb_s",
                "sust_bw_gb_s", "waves", "amplification", "canary_drift_pct"):
        if out[key] is not None:
            out[key] = round(out[key], 4)
    return out


def print_text(r):
    print(f"sku {r['sku']} ({r['target']}), xe_cores {r['xe_cores']}, grf {r['grf']}, hw_threads {r['hw_threads']}")
    print(
        f"memory floor {r['mem_us']:.1f} us | XMX floor {r['xmx_us']:.1f} us | "
        f"measured {r['measured_us']:.1f} us"
    )
    print(
        f"achieved modeled {r['achieved_gb_s']:.0f} GB/s "
        f"(sustained {r['sust_bw_gb_s']:.0f}, pin {r['pin_bw_gb_s']:.0f}) | waves {r['waves']:.2f}"
    )
    if r["l2_cached_hint"]:
        print("warning: modeled bandwidth exceeds pin bandwidth; cache reuse is likely, so check cold DRAM or remove the intermediate")
    if r["amplification"] is not None:
        print(f"load amplification {r['amplification']:.2f}x")
    print(f"open: {r['open']} ({r['reason']})")
    print("This is a first guess. Prove it with the page's probe before editing.")


def main():
    ap = build_parser()
    a = ap.parse_args()
    validate(ap, a)
    result = diagnose(
        a.us, a.bytes, a.flops, a.workgroups, a.sg_per_wg, a.grf, a.spill,
        sku=a.sku, bw_gb_s=a.bw_gb_s, xe_cores=a.xe_cores,
        loaded_bytes=a.loaded_bytes, canary_drift_pct=a.canary_drift_pct,
        replay=a.replay,
    )
    if a.json:
        print(json.dumps(rounded(result), indent=2))
    else:
        print_text(result)


if __name__ == "__main__":
    main()
