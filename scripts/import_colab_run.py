#!/usr/bin/env python3
"""Import a complete Colab console capture without executing its text."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODES = ("fp64", "fp32", "kahan32", "mixed", "sampled", "auto")


def cuda_tables(result):
    """Aggregate recorded calls; no reconstruction or device timing occurs here."""
    if result.get("status") != "measured":
        return [], []
    raw, summary = [], []
    baseline = next(r["median_total_ms"] for r in result["results"] if r["mode"] == "fp64")
    for group in result["results"]:
        runs = group["runs"]
        times = np.asarray([r["reconstruction_seconds"] * 1000 for r in runs])
        for run in runs:
            raw.append({"size": result["size"], "views": result["views"],
                        "mode": group["mode"], **run})
        violations = [r["pixels_above_policy_tolerance"] for r in runs
                      if r["pixels_above_policy_tolerance"] is not None]
        summary.append({
            "size": result["size"], "views": result["views"], "mode": group["mode"],
            "repeats": len(runs), "median_total_ms": float(np.median(times)),
            "q25_ms": float(np.quantile(times, .25)), "q75_ms": float(np.quantile(times, .75)),
            "median_image_and_refinement_kernels_ms": float(np.median([
                1000 * (r["kernel_seconds"] + r["refinement_seconds"]) for r in runs])),
            "max_abs_worst_run": max(r["numerical_max_abs"] for r in runs),
            "speedup_vs_gpu_fp64": baseline / float(np.median(times)),
            "refined_pixel_fraction_median": float(np.median([r["refined_pixel_fraction"] for r in runs])),
            "fp64_fallback_runs": sum(r["selected_mode"] == "fp64_fallback" for r in runs),
            "policy_violating_pixels_worst_run": max(violations) if violations else None,
        })
    return raw, summary


def write_cuda_tables(result, folder):
    raw, summary = cuda_tables(result)
    for name, rows in [("cuda_raw.csv", raw), ("cuda_summary.csv", summary)]:
        path = folder / name
        if not rows:
            path.unlink(missing_ok=True)
            continue
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def validate_cuda(result):
    if not (result.get("status") == "measured" and result.get("kernel_compiled")
            and result.get("hardware_validated") and result.get("all_repetitions_checked")):
        raise ValueError("Capture does not establish a completed validated CUDA benchmark")
    required_sources = {"src/ct_cuda.cu", "src/ct_cuda.py", "src/bp_kernel.hpp",
                        "src/ct_pipeline.py", "src/ct_reference.py", "scripts/benchmark_cuda.py"}
    if set(result.get("source_sha256", {})) != required_sources:
        raise ValueError("The benchmark's complete source hashes are required")
    groups = result["results"]
    if len(groups) != len(MODES) or {g["mode"] for g in groups} != set(MODES):
        raise ValueError("Expected all six precision modes")
    for group in groups:
        accuracy = group["numerical_vs_cpu_fp64"]
        if any(not np.isfinite(v) or v < 0 for v in accuracy.values()):
            raise ValueError("Invalid numerical accuracy summary")
        runs = group["runs"]
        if sorted(r["repeat"] for r in runs) != list(range(result["repeats"])):
            raise ValueError("Missing or duplicate benchmark repetitions")
        times = [r["reconstruction_seconds"] * 1000 for r in runs]
        if not np.isfinite(times).all() or min(times) <= 0:
            raise ValueError("Invalid runtime")
        if not np.isclose(np.median(times), group["median_total_ms"], rtol=1e-12, atol=0):
            raise ValueError("Reported median disagrees with individual calls")
        for run in runs:
            if run["requested_mode"] != group["mode"] or run["backend"] != "cuda":
                raise ValueError("Run labels disagree")
            for key, value in run.items():
                if key.endswith("_seconds") and (not np.isfinite(value) or value < 0):
                    raise ValueError("Invalid phase timing: " + key)
            error = run["numerical_max_abs"]
            if not np.isfinite(error) or error < 0 or error > result["basic_device_agreement_absolute_limits"][group["mode"]]:
                raise ValueError("Recorded device accuracy check failed")
            expected = "float64" if group["mode"] in ("fp64", "mixed", "sampled", "auto") else "float32"
            if run["image_dtype"] != expected:
                raise ValueError("Unexpected output precision")
            filter_type = "float64" if group["mode"] in ("fp64", "sampled", "auto") else "float32"
            if run["filter_dtype"] != filter_type or run["policy_has_error_guarantee"]:
                raise ValueError("Unexpected filter precision or error-guarantee claim")
            if not 0 <= run["refined_pixel_fraction"] <= 1:
                raise ValueError("Invalid refinement fraction")
    for repeat in range(result["repeats"]):
        order = [r["order_index"] for g in groups for r in g["runs"] if r["repeat"] == repeat]
        if sorted(order) != list(range(len(MODES))):
            raise ValueError("Incomplete shuffled repetition")


def parse_capture(text):
    decoder = json.JSONDecoder()
    objects = []
    for match in re.finditer(r"^\{", text, re.MULTILINE):
        try:
            value, _ = decoder.raw_decode(text[match.start():])
        except json.JSONDecodeError:
            continue
        objects.append(value)
    candidates = [r for r in objects if r.get("status") == "measured" and "results" in r]
    if len(candidates) != 1:
        raise ValueError("Expected one complete measured CUDA JSON object")
    result = candidates[0]
    validate_cuda(result)
    tests = []
    pattern = r"^(test_\w+) \(([^\n)]+)\) \.\.\. (ok|skipped [^\n]+|FAIL|ERROR)$"
    for name, location, outcome in re.findall(pattern, text, re.MULTILINE):
        tests.append({"test": name + " (" + location + ")",
                      "outcome": "skipped" if outcome.startswith("skipped ") else outcome,
                      "reason": outcome[len("skipped "):].strip("'\"") if outcome.startswith("skipped ") else None})
    suite = re.search(r"Ran (\d+) tests in ([\d.]+)s\s+OK(?: \(skipped=(\d+)\))?", text)
    if not suite or len(tests) != int(suite[1]) or len({r["test"] for r in tests}) != len(tests):
        raise ValueError("A complete successful test-suite transcript is required")
    skipped = [r for r in tests if r["outcome"] == "skipped"]
    if len(skipped) != int(suite[3] or 0) or any(r["outcome"] not in ("ok", "skipped") for r in tests):
        raise ValueError("Test outcomes disagree with suite summary")
    cuda_tests = [r for r in tests if "(test_cuda.TestCUDA." in r["test"]]
    if len(cuda_tests) != 2 or any(r["outcome"] != "ok" for r in cuda_tests):
        raise ValueError("Both hardware CUDA tests must actually pass")
    test_record = {"record_kind": "derived_from_user_console_capture", "run": len(tests),
        "passed": sum(r["outcome"] == "ok" for r in tests), "skipped": len(skipped),
        "failed": 0, "errors": 0, "success": True, "runtime_seconds": float(suite[2]),
        "skip_reasons": [{"test": r["test"], "reason": r["reason"]} for r in skipped], "tests": tests}
    cli = next((r for r in objects if r.get("output") == "output/colab_fp32.npz"), None)
    return result, test_record, cli


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results/final")
    args = parser.parse_args()
    payload = args.input.read_bytes()
    text = payload.decode("utf-8")
    result, tests, cli = parse_capture(text)
    for name, digest in result["source_sha256"].items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Capture was produced by different source: " + name)
    folder = args.output
    evidence = folder / "colab"
    evidence.mkdir(parents=True, exist_ok=True)
    capture = evidence / "console_capture.txt"
    capture.write_bytes(payload)
    provenance = {"origin": "user_provided_colab_console", "capture": "colab/console_capture.txt",
                  "capture_sha256": hashlib.sha256(payload).hexdigest(),
                  "imported_at_utc": datetime.now(timezone.utc).isoformat(),
                  "source_hashes_verified": True,
                  "same_session_cpu_timings_supplied": False}
    result["provenance"] = provenance
    tests["provenance"] = provenance
    environment = {"origin": "user_provided_colab_console", "gpu": result["gpu"],
        "cupy": result["cupy"], "cuda_toolkit": re.search(r"release ([\d.]+), V([\d.]+)", text).group(2),
        "nvidia_driver": re.search(r"Driver Version:\s*([\d.]+)", text).group(1),
        "python_major_minor": re.search(r"/python(\d+\.\d+)/dist-packages", text).group(1),
        "numpy": re.search(r"numpy.*?\) \(([\d.]+)\)", text).group(1),
        "scipy": re.search(r"scipy.*?\) \(([\d.]+)\)", text).group(1),
        "same_session_cpu_timings_supplied": False,
        "timestamp_note": "The capture prints a session clock without a timezone; no UTC run timestamp is inferred.",
        "provenance": provenance}
    for path, value in [(folder / "cuda_status.json", result),
                        (evidence / "test_status.json", tests),
                        (evidence / "environment.json", environment)]:
        path.write_text(json.dumps(value, indent=2) + "\n")
    if cli is not None:
        (evidence / "reconstruction_fp32.json").write_text(json.dumps(cli, indent=2) + "\n")
    write_cuda_tables(result, folder)
    print(json.dumps({"imported_gpu": result["gpu"], "measured_calls": sum(len(g["runs"]) for g in result["results"]),
        "colab_tests": {k: tests[k] for k in ("passed", "skipped", "success")},
        "source_hashes_verified": True, "same_session_cpu_timings_supplied": False}, indent=2))


if __name__ == "__main__":
    main()
