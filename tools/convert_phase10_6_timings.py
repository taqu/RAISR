"""Convert the Phase 10.6 v4 benchmark array. Run from the RAISR root."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

GPU = Path("artifacts/phase10_6/gpu")
MODELS = ("j10_r1", "j3_r1", "j3_d1", "j9_d1")
METHODS = ("bilinear", "bicubic", "lanczos2", "fsr1_easu", "fsr1_easu_rcas") + MODELS
SIZES = {"FHD": (960, 540), "QHD": (1280, 720), "4K": (1920, 1080)}
EXPECTED = {(m, r) for m in METHODS for r in SIZES}


def positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def convert(rows):
    if not isinstance(rows, list):
        raise ValueError("Expected a JSON array")
    result = {}
    for i, row in enumerate(rows, 1):
        try:
            native = row["method"]
            name = row["label"] if native == "raisr" else native
            res = row["resolution_label"]
            key = (name, res)
            if key not in EXPECTED or (native == "raisr" and name not in MODELS):
                raise ValueError(f"unexpected method or resolution: {key}")
            if key in result:
                raise ValueError(f"duplicate: {key}")
            w, h = SIZES[res]
            if (row["lr_w"], row["lr_h"], row["hr_w"], row["hr_h"]) != (w,h,2*w,2*h):
                raise ValueError(f"dimensions do not match {res}")
            if row["validated"] is not True or row["validation_note"] != "OK":
                raise ValueError("validation failed or skipped")
            reps = row["repetitions"]
            values = [rep["gpu_ms"]["median"] for rep in reps]
            if len(values) != 3 or not all(map(positive, values)):
                raise ValueError("expected three positive, finite repetition medians")
            if row["protocol"]["iterations"] != 200 or row["protocol"]["warmup"] != 30:
                raise ValueError("expected v4 full run (30 warmup, 200 iterations)")
            result[key] = dict(row, method=name, native_method=native, resolution=res,
                               gpu_time_ms_median=median(values),
                               aggregation="median_of_repetition_medians")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"row {i}: {exc}") from exc
    missing = EXPECTED.difference(result)
    if missing:
        raise ValueError(f"missing rows: {sorted(missing)}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=GPU/"raw_timings.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.source.with_name("import_timings.json")
    if output.resolve() == args.source.resolve() or output.name.lower() in ("raw_timings.json", "validated_timings.json"):
        parser.error("use a separate intermediate output file")
    try:
        result = convert(json.loads(args.source.read_text(encoding="utf-8-sig")))
        data = json.dumps(list(result.values()), indent=2, allow_nan=False)
        output.write_text(data + "\n", encoding="utf-8")
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(f"{len(result)} rows -> {output}")
    print(f"{'GPU ms':<18}" + "".join(f"{s:>12}" for s in SIZES))
    for m in METHODS:
        print(f"{m:<18}" + "".join(f"{result[m,s]['gpu_time_ms_median']:12.6f}" for s in SIZES))


if __name__ == "__main__":
    main()
