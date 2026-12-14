"""Measure DS4.1 BF16 sparse prefill on one gfx936, with or without capture files."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median

import torch
from torch.torch_version import TorchVersion

from flashmla_hcu import SparsePrefill
from test_sparse_prefill import reference, serving_inputs


ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("output", "maximum", "lse")
TOLERANCES = ((0.03, 0.015), (0.0002, 0.0002), (0.0002, 0.0002))


@dataclass(frozen=True)
class Scenario:
    name: str
    ratio: int
    requests: tuple
    cp_size: int = 1
    rank: int = 0
    lengths: bool = True
    mask_stress: bool = False

    @property
    def group(self):
        return {0: "SWA", 1: "CSA-C1", 2: "CSA-C2"}[self.ratio]


# CP8 geometries follow the captured 32,768-token global chunk and its tails.
# The 512K geometries are modeled from the service configuration.
SCENARIOS = (
    Scenario("swa-short-prefix-mixed", 0, ((0, 7), (0, 129), (2048, 1))),
    Scenario("swa-cp8-first", 0, ((0, 32768),), 8),
    Scenario("swa-cp8-mid", 0, ((65536, 32768),), 8, 7),
    Scenario("swa-cp8-tail", 0, ((229376, 30624),), 8, 7),
    Scenario("c2-short-topk-transition", 2, ((0, 1031),)),
    Scenario("c2-mixed-prefix-batch", 2, ((4096, 1), (65, 73), (0, 257))),
    Scenario("c2-cp8-first", 2, ((0, 32768),), 8),
    Scenario("c2-cp8-mid-full", 2, ((65536, 32768),), 8),
    Scenario("c2-cp8-mid-reuse", 2, ((65536, 32768),), 8, 7, False),
    Scenario("c2-cp8-long-full", 2, ((196608, 32768),), 8),
    Scenario("c2-cp8-long-reuse", 2, ((196608, 32768),), 8, 7, False),
    Scenario("c2-cp8-long-tail", 2, ((229376, 30624),), 8, 7),
    Scenario("c2-cp8-mixed-chunks", 2, ((196608, 30735), (4096, 1679), (0, 354)), 8, 7),
    Scenario("c2-512k-mask-stress", 2, ((491520, 32768),), 8, 7, True, True),
    Scenario("c1-cp8-130k-tail", 1, ((98304, 31696),), 8),
    Scenario("c1-cp8-260k-tail", 1, ((229376, 30624),), 8, 7),
    Scenario("c1-cp8-512k-tail", 1, ((491520, 32768),), 8, 7),
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def synthetic(case):
    q, kv, ids, lengths, marks = serving_inputs(
        case.requests, csa=bool(case.ratio), compression=case.ratio or 1,
        cp_size=case.cp_size, rank=case.rank, scatter=bool(case.ratio),
    )
    if case.mask_stress:
        # Include holes in the scanned prefix, and empty physical CP rows.
        ids[::13, 0, 63:66] = -1
        ids[1::17, 0, 511:514] = -1
        ids[-2:] = -1
        lengths[-2:] = 0
        marks = torch.cat((marks, torch.tensor([13, 18, q.shape[0] - 2]))).unique()
    values = dict(q=q, kv=kv, indices=ids, scale=512**-0.5,
                  sink=torch.linspace(-0.75, 0.75, 64), lengths=lengths if case.lengths else None)
    return values, None, marks, {"source": "synthetic", "rank": case.rank, "cp_size": case.cp_size,
                                 "requests": case.requests, "compression_ratio": case.ratio}


def load_capture(case, directory):
    path = (directory / case["file"]).resolve()
    digest = sha256(path)
    if case.get("sha256", digest) != digest:
        raise ValueError(f"capture SHA-256 mismatch for {path}")
    with torch.serialization.safe_globals([TorchVersion]):
        capture = torch.load(path, map_location="cpu", weights_only=True)
    inputs = capture["inputs"]
    if inputs.get("d_v", 512) != 512:
        raise ValueError(f"unsupported d_v for {path}")
    expected = capture["outputs"]
    if not isinstance(expected, (tuple, list)) or len(expected) != 3:
        raise ValueError(f"expected three captured output tensors for {path}")
    values = {key: inputs[key] for key in ("q", "kv", "indices")}
    values.update(scale=inputs["sm_scale"], sink=inputs.get("attn_sink"), lengths=inputs.get("topk_length"))
    identity = capture.get("identity", {})
    source = {key: identity[key] for key in ("case", "context", "layer", "rank", "extension_sha256")
              if key in identity}
    source.update(source="captured", file=str(path), sha256=digest)
    return values, expected, torch.empty(0, dtype=torch.long), source


def select_rows(values, marks, count):
    query_rows = values["q"].shape[0]
    grid = torch.linspace(0, query_rows - 1, min(query_rows, count)).long()
    return torch.cat((marks, grid)).unique()


def reference_rows(values, rows):
    valid = values["lengths"]
    return reference(values["q"][rows], values["kv"], values["indices"][rows],
                     values["scale"], values["sink"], valid[rows] if valid is not None else None)


def compare(value, target, *, tolerance=None):
    if value.shape != target.shape or (tolerance is None and value.dtype != target.dtype):
        return {"passed": False, "error": "shape or dtype mismatch"}
    max_abs_error = 0.0
    mismatches = 0
    first = None
    value, target = value.reshape(-1), target.reshape(-1)
    for offset in range(0, target.numel(), 1 << 20):
        a = value[offset:offset + (1 << 20)]
        b = target[offset:offset + (1 << 20)]
        finite = a.isfinite() & b.isfinite()
        if finite.any():
            max_abs_error = max(max_abs_error, float((a[finite].float() - b[finite].float()).abs().max()))
        if tolerance is None:
            integer = torch.int16 if b.dtype == torch.bfloat16 else torch.int32
            match = a.view(integer) == b.view(integer)
        else:
            match = torch.isclose(a.float(), b.float(), rtol=tolerance[0], atol=tolerance[1])
        mismatch = ~match
        mismatches += int(mismatch.sum())
        if first is None and mismatch.any():
            index = int(mismatch.nonzero()[0, 0])
            first = {"flat_index": offset + index, "candidate": str(a[index].item()),
                     "reference": str(b[index].item())}
    return {"passed": mismatches == 0, "elements": target.numel(), "mismatches": mismatches,
            "max_finite_abs_error": max_abs_error, "first_mismatch": first}


def check_outputs(outputs, expected, reference_out, gpu_rows):
    checks = {}
    baseline = outputs.get("baseline")
    for name, tensors in outputs.items():
        for i, (field, tensor, ref) in enumerate(zip(FIELDS, tensors, reference_out, strict=True)):
            key = f"{name}.{field}"
            checks[f"{key}.fp64_sample"] = compare(tensor[gpu_rows].cpu(), ref, tolerance=TOLERANCES[i])
            nan_count = int(tensor.isnan().sum())
            checks[f"{key}.nan_check"] = {"passed": nan_count == 0, "nan_count": nan_count}
            if expected is not None:
                checks[f"{key}.capture"] = compare(tensor.cpu(), expected[i])
            if baseline is not None and name == "candidate":
                checks[f"{key}.baseline"] = compare(tensor, baseline[i])
    return {"passed": all(item["passed"] for item in checks.values()), "details": checks}


def build_graph(prefill, values):
    prefill(**values)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = prefill(**values)
    for output in outputs:
        output.fill_(math.nan)
    graph.replay()
    torch.cuda.synchronize()
    return graph, outputs


def measure(graphs, warmup, rounds, inner):
    candidate = graphs["candidate"]
    baseline = graphs.get("baseline")
    variants = [("candidate", candidate)]
    if baseline is not None:
        variants = [("a1", baseline), ("candidate", candidate), ("a2", baseline)]
    for replay in graphs.values():
        for _ in range(warmup):
            replay.replay()
    torch.cuda.synchronize()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = []
    for index in range(rounds):
        rotation = index % len(variants)
        timings = {}
        for label, graph in variants[rotation:] + variants[:rotation]:
            start.record()
            for _ in range(inner):
                graph.replay()
            end.record()
            end.synchronize()
            timings[label] = start.elapsed_time(end) / inner
        samples.append(timings)
    return samples


def summarize(samples, pairs):
    times = [s["candidate"] for s in samples]
    candidate = median(times)
    result = {"candidate_ms": candidate, "candidate_p95_ms": sorted(times)[math.ceil(0.95 * len(times)) - 1],
              "candidate_effective_tflops": pairs * 4 * 64 * 512 / (candidate * 1e9) if candidate else None}
    if "a1" in samples[0]:
        centers = [(s["a1"] + s["a2"]) / 2 for s in samples]
        deltas = [a - b for a, b in zip(centers, times, strict=True)]
        baseline, delta = median(centers), median(deltas)
        noise = median(abs(s["a1"] - s["a2"]) for s in samples)
        result.update(baseline_ms=baseline, paired_saving_ms=delta,
                      paired_saving_percent=100 * delta / baseline if baseline else None, aa_noise_ms=noise,
                      win_count=sum(x > 0 for x in deltas),
                      verdict="faster" if delta > noise else "slower" if delta < -noise else "within_AA")
    return result


def measure_case(name, group, weight, prefill, case_data, device, args):
    values, expected, marks, source = case_data
    rows = select_rows(values, marks, args.check_rows)
    expected_sample = reference_rows(values, rows)
    q, kv, ids = (values[key] for key in ("q", "kv", "indices"))
    valid = (ids >= 0) & (ids < kv.shape[0])
    if values["lengths"] is not None:
        valid &= torch.arange(ids.shape[-1])[None, None, :] < values["lengths"][:, None, None]
    pairs = int(valid.sum())
    row = dict(name=name, group=group, weight=weight, **source, q_rows=q.shape[0], kv_rows=kv.shape[0],
               slots=ids.shape[-1], has_lengths=values["lengths"] is not None, has_sink=values["sink"] is not None,
               scale=values["scale"], sampled_rows=rows.tolist(), useful_query_kv_pairs=pairs)
    gpu = {key: tensor.to(device=device) if isinstance(tensor, torch.Tensor) else tensor
           for key, tensor in values.items()}
    compiled = {label: build_graph(entry, gpu) for label, entry in prefill.items()}
    graphs = {label: arm[0] for label, arm in compiled.items()}
    outputs = {label: arm[1] for label, arm in compiled.items()}
    gpu_rows = rows.to(device)
    row["accuracy"] = check_outputs(outputs, expected, expected_sample, gpu_rows)
    if not row["accuracy"]["passed"]:
        return row
    row["samples_ms"] = measure(graphs, args.warmup, args.rounds, args.inner)
    row["after_timing_accuracy"] = check_outputs(outputs, expected, expected_sample, gpu_rows)
    unchanged = {}
    for key, tensor in values.items():
        if isinstance(tensor, torch.Tensor):
            integer = torch.int16 if tensor.dtype == torch.bfloat16 else torch.int32
            unchanged[key] = torch.equal(tensor.view(integer), gpu[key].cpu().view(integer))
    row["inputs_unchanged"] = unchanged
    row["accuracy"]["passed"] &= row["after_timing_accuracy"]["passed"] and all(unchanged.values())
    row["performance"] = summarize(row["samples_ms"], pairs)
    return row


def aggregate(rows):
    if not all(row.get("accuracy", {}).get("passed") and "performance" in row for row in rows):
        return None
    total = sum(row["weight"] * row["performance"]["candidate_ms"] for row in rows)
    result = {"candidate_ms": total, "cases": len(rows), "total_weight": sum(row["weight"] for row in rows)}
    if "baseline_ms" in rows[0]["performance"]:
        baseline = sum(row["weight"] * row["performance"]["baseline_ms"] for row in rows)
        paired = sum(row["weight"] * row["performance"]["paired_saving_ms"] for row in rows)
        noise = sum(row["weight"] * row["performance"]["aa_noise_ms"] for row in rows)
        regressions = [row["name"] for row in rows if row["performance"]["verdict"] == "slower"]
        signal = "within_AA"
        if paired > noise:
            signal = "mixed" if regressions else "faster_without_measurable_case_regression"
        if paired < -noise:
            signal = "slower"
        result.update(baseline_ms=baseline, saving_percent=100 * (baseline - total) / baseline if baseline else None,
                      weighted_paired_saving_ms=paired, weighted_aa_noise_ms=noise,
                      measurable_regressions=regressions, screening=signal)
    return result


def load_manifest(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    cases = data["cases"]
    if not isinstance(cases, list) or not cases:
        raise ValueError("manifest must contain a nonempty cases list")
    names = set()
    for case in cases:
        name = case["name"]
        if not name or name in names or case["group"] not in {"SWA", "CSA-C1", "CSA-C2"}:
            raise ValueError(f"invalid name or group for capture {name!r}")
        if not case["file"] or not math.isfinite(case["weight"]) or case["weight"] <= 0:
            raise ValueError(f"invalid file or weight for capture {name!r}")
        names.add(name)
    return cases, data.get("weight_basis", "user-supplied weights")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, help="JSON list of captured inputs, outputs and weights")
    parser.add_argument("--library", type=Path, help="candidate library (defaults to FLASHMLA_HCU_LIBRARY or build/libflashmla_hcu.so)")
    parser.add_argument("--baseline-library", type=Path, help="same-ABI baseline for paired A/A/B")
    parser.add_argument("--case", action="append", help="run only this named case, repeatable")
    parser.add_argument("--list", action="store_true", help="list cases without opening a GPU or library")
    parser.add_argument("--json", type=Path, help="write raw samples, accuracy and summary")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=31)
    parser.add_argument("--inner", type=int, default=5)
    parser.add_argument("--check-rows", type=int, default=16, help="uniform FP64 rows plus fixture boundary rows")
    args = parser.parse_args()
    if min(args.warmup, args.rounds, args.inner, args.check_rows) < 1:
        parser.error("warmup, rounds, inner and check-rows must be positive")
    if args.manifest:
        definitions, weight_basis = load_manifest(args.manifest)
        names = [case["name"] for case in definitions]
    else:
        definitions = SCENARIOS
        weight_basis = "equal synthetic case weights"
        names = [case.name for case in definitions]
    unknown = set(args.case or ()) - set(names)
    if unknown:
        parser.error(f"unknown cases: {', '.join(sorted(unknown))}")
    if args.list:
        print("\n".join(name for name in names if not args.case or name in args.case))
        return 0
    if not torch.version.hip or not torch.cuda.is_available():
        parser.error("the performance suite needs a gfx936 HIP GPU")
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(device)
    if not getattr(props, "gcnArchName", "").startswith("gfx936"):
        parser.error("the performance suite needs gfx936")
    paths = {"candidate": args.library or Path(os.environ.get("FLASHMLA_HCU_LIBRARY") or ROOT / "build/libflashmla_hcu.so")}
    if args.baseline_library:
        paths["baseline"] = args.baseline_library
    paths = {name: path.resolve() for name, path in paths.items()}
    libraries = {name: {"path": str(path), "sha256": sha256(path)} for name, path in paths.items()}
    prefill = {name: SparsePrefill(path) for name, path in paths.items()}
    rows, groups = [], defaultdict(list)
    ok = True
    for name, definition in zip(names, definitions, strict=True):
        if args.case and name not in args.case:
            continue
        group, weight = (definition["group"], definition["weight"]) if args.manifest else (definition.group, 1)
        data = None
        try:
            if args.manifest:
                data = load_capture(definition, args.manifest.parent)
            else:
                data = synthetic(definition)
            row = measure_case(name, group, weight, prefill, data, device, args)
            performance = row.get("performance", {})
            status = "PASS" if row["accuracy"]["passed"] else "FAIL"
            details = row["accuracy"]["details"]
            error = details["candidate.output.fp64_sample"].get("max_finite_abs_error", math.nan)
            base_ms = f"{performance['baseline_ms']:.6f}" if "baseline_ms" in performance else "-"
            candidate_ms = f"{performance['candidate_ms']:.6f}" if "candidate_ms" in performance else "-"
            print(f"{name:30s} {status:4s} q={row['q_rows']:5d} kv={row['kv_rows']:6d} "
                  f"candidate={candidate_ms} ms baseline={base_ms} ms "
                  f"max_abs_O={error:.4g} {performance.get('verdict', '')}", flush=True)
            ok &= row["accuracy"]["passed"]
        except Exception as exc:
            row = {"name": name, "group": group, "error": str(exc)}
            print(f"{name}: ERROR {exc}", flush=True)
            ok = False
        finally:
            del data
        groups[group].append(row)
        rows.append(row)
    totals = {"overall": aggregate(rows), "groups": {group: aggregate(items) for group, items in groups.items()}}
    report = dict(schema=1, source="captured" if args.manifest else "synthetic", weight_basis=weight_basis,
                  manifest_sha256=sha256(args.manifest) if args.manifest else None,
                  selected_cases=[row["name"] for row in rows], suite_case_count=len(names),
                  full_selection=len(rows) == len(names),
                  suite_source_sha256={name: sha256(ROOT / "tests" / name)
                                       for name in ("run_production_suite.py", "test_sparse_prefill.py")},
                  torch=str(torch.__version__), hip=torch.version.hip, device=str(props), libraries=libraries,
                  timing=dict(method="HIP events on resident single-call graph replays", warmup=args.warmup,
                              rounds=args.rounds, replays_per_sample=args.inner),
                  sampled_reference_tolerances=dict(zip(FIELDS, TOLERANCES, strict=True)),
                  accuracy_passed=ok, cases=rows, summary=totals)
    print(json.dumps(totals, ensure_ascii=False, indent=2))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
