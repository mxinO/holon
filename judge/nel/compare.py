"""Two engines' NeMo Evaluator (nemo-skills) runs of one benchmark, validated and compared per problem.

Each run is one NEL task directory (`.../<task>.0/`, found once under the path given), or a directory of graded
per-repeat files (`output-rs<seed>.jsonl`, e.g. a stopped run's finished replies graded apart: no run statistics, so
the trial gate and the `metrics.json` check read unknown). Validation, per
`run-validation.md` of ModelOpt's evaluation skill:
- coverage: every repeat's `output-rs<seed>.jsonl` for seeds 0 … N−1 (N: the run's `num_repeats`), finished
  (`.done`), each holding every problem once (the count given with `--problems`), the same prompts on both sides;
- the response gate (over all responses): finish_reason `length`, an empty final answer, a reasoning delimiter left in
  the answer; reasoning missing everywhere is reported apart (thinking off: a configuration error, not a response
  failure);
- the trial gate (over expected trials): request attempts and non-200 statuses from the evaluator's
  `eval_factory_metrics.json` (unknown, never 0, where it is missing), missing trials;
- the grader's failed test cases by class (LiveCodeBench: wrong answer, time limit, runtime, compile or other).
Scores: the mean over problems of the problem's pass rate over its repeats (nemo-skills' pass@1[avg-of-N], checked
against its `metrics.json`). The difference A − B: a paired bootstrap over problems of the per-problem difference
d_i = rate_A,i − rate_B,i (each rate already carries its sampling noise), 95% percentile CI, with two flags against
a margin fixed before the runs: `equivalent` (the CI inside ± margin) and `nonzero` (the CI excludes 0: escalated).
Beside it, the same for the per-problem truncation rates, and the score over responses not length-capped.

    python judge/nel/compare.py --a holon=<dir> --b strata=<dir> --benchmark aime26 --problems 30 --margin 5
"""
from __future__ import annotations

import argparse
import ast
import collections
import json
import pathlib
import re

import numpy as np
import yaml

CORRECT = {"symbolic_correct": lambda v: bool(v), "graded_list": lambda v: bool(v and v[0])}   # math / livecodebench
SCORE = {"symbolic_correct": "symbolic_correct", "graded_list": "accuracy"}                      # its metrics.json key
PROMPT = ("problem", "question_content")
LEAK = re.compile(r"</?think>")


def task_dir(path: pathlib.Path, benchmark: str) -> pathlib.Path:
    if any(path.glob("output-rs*.jsonl")):
        return path                                                    # graded files, no NEL run around them
    found = sorted({p.parents[3] for p in path.glob(f"**/artifacts/eval-results/{benchmark}/output*.jsonl")})
    if len(found) != 1:
        raise SystemExit(f"{path}: {len(found)} task directories with eval-results/{benchmark}, need exactly one")
    return found[0]


def results(task: pathlib.Path, benchmark: str) -> pathlib.Path:
    nel = task / "artifacts/eval-results" / benchmark
    return nel if nel.is_dir() else task


def load(task: pathlib.Path, benchmark: str, problems: int) -> tuple[dict[str, list[dict]], int]:
    """{problem id: [record of seed 0, 1, …]} and N, coverage checked."""
    res = results(task, benchmark)
    run = res != task                                                  # a NEL run: N and .done from it
    n = int(yaml.safe_load((task / "artifacts/run_config.yml").read_text())["config"]["params"]["extra"]
            .get("num_repeats") or 1) if run else len(list(res.glob("output-rs*.jsonl")))
    # one file per repeat, output-rs<seed>.jsonl; a single repeat writes output.jsonl
    many = n > 1 or not run                                            # a single-repeat NEL run writes output.jsonl
    files = sorted(res.glob("output-rs*.jsonl"), key=lambda p: int(re.search(r"(\d+)\.jsonl$", p.name).group(1))) \
        if many else [res / "output.jsonl"]
    seeds = [int(re.search(r"(\d+)\.jsonl$", p.name).group(1)) if many else 0 for p in files]
    if seeds != list(range(n)) or not all(f.exists() for f in files):
        raise SystemExit(f"{task}: repeats {seeds}, expected seeds 0..{n - 1}")
    out: dict[str, list[dict]] = collections.defaultdict(list)
    for f in files:
        if run and not f.with_name(f.name + ".done").exists():
            raise SystemExit(f"{f}: not finished (no .done)")
        recs = [json.loads(line) for line in f.read_text().splitlines()]
        ids = [str(r.get("id") or r.get("task_id")) for r in recs]
        if len(ids) != len(set(ids)):
            raise SystemExit(f"{f}: duplicate problems")
        for i, r in zip(ids, recs, strict=True):
            out[i].append(r)
    count = {len(rs) for rs in out.values()}
    if count != {n} or len(out) != problems:
        raise SystemExit(f"{task}: {len(out)} problems (expected {problems}), repeats per problem {sorted(count)}, "
                         f"expected {n}")
    return dict(out), n


def grade_key(r: dict) -> str:
    key = next((k for k in CORRECT if k in r), None)
    if key is None:
        raise SystemExit(f"record {r.get('id') or r.get('task_id')}: no grade field ({', '.join(CORRECT)})")
    return key


def grader_errors(task: pathlib.Path, benchmark: str) -> dict[str, int]:
    """The code grader's failed test cases by class (LiveCodeBench); empty for math."""
    tally: collections.Counter = collections.Counter()
    for f in results(task, benchmark).glob("output*_eval_results-saved.json"):
        for item in json.loads(f.read_text())["eval"].values():
            meta = item.get("metadata")
            for m in ast.literal_eval(meta) if isinstance(meta, str) else meta or []:
                m = json.loads(m) if isinstance(m, str) else m
                if "error_message" in m or "error_code" in m:
                    text = str(m.get("error_message") or m.get("error_code")).lower()
                    tally[next((k for k, w in (("time_limit", "time limit"), ("wrong_answer", "wrong answer"),
                                                ("runtime", "runtime")) if w in text), "compile_or_other")] += 1
    return dict(tally)


def summary(task: pathlib.Path, benchmark: str, records: dict[str, list[dict]], n: int) -> dict:
    rows = [r for rs in records.values() for r in rs]
    key = grade_key(rows[0])
    length = sum(r.get("finish_reason") == "length" for r in rows)
    empty = sum(not (r.get("generation") or "").strip() for r in rows)
    leak = sum(bool(LEAK.search(r.get("generation") or "")) for r in rows)
    failed = sum(r.get("finish_reason") == "length" or not (r.get("generation") or "").strip()
                 or bool(LEAK.search(r.get("generation") or "")) for r in rows)
    tokens = [int(r.get("num_generated_tokens") or 0) for r in rows]
    score = 100 * float(np.mean([np.mean([CORRECT[key](r[key]) for r in rs]) for rs in records.values()]))
    metrics_file = results(task, benchmark) / "metrics.json"
    metrics = json.loads(metrics_file.read_text())[benchmark] if metrics_file.exists() else {}
    reported = metrics.get(f"pass@1[avg-of-{n}]" if n > 1 else "pass@1", {}).get(SCORE[key])
    stats_file = task / "artifacts/eval_factory_metrics.json"
    stats = json.loads(stats_file.read_text()).get("response_stats", {}) if stats_file.exists() else {}
    attempts = stats.get("count")
    codes = stats.get("status_codes") or {}
    non_200 = sum(v for k, v in codes.items() if k != "200") if codes else "unknown"
    return {"problems": len(records), "repeats": n, "responses": len(rows),
            "score": round(score, 2), "metrics_json_score": reported,
            "score_matches_metrics_json": None if reported is None else abs(reported - score) < 0.01,
            "response_gate": {"length": length, "empty_answer": empty, "think_tag_in_answer": leak,
                              "failures": failed, "of": len(rows), "rate": round(failed / len(rows), 4)},
            "no_reasoning": sum(not (r.get("reasoning_content") or "").strip() for r in rows),
            # coverage aborts on a missing trial. A client timeout ends as a 200 (the adapter waits) and a retry:
            # retries are the detector, unknown for a resumed run (cached answers make no attempts). The rate counts
            # recovered failures too: an upper bound on terminal ones.
            "trial_gate": {"expected": len(rows), "missing": 0,
                           "request_attempts": attempts if attempts is not None else "unknown",
                           "retries": attempts - len(rows) if attempts is not None and attempts >= len(rows)
                           and len(stats.get("inference_run_times") or {}) <= 1 else "unknown",
                           "non_200": non_200, "status_codes": codes or "unknown",
                           "non_200_rate_upper_bound": round(non_200 / len(rows), 4) if codes else "unknown"},
            "grader_errors": grader_errors(task, benchmark),
            "tokens": {"mean": round(float(np.mean(tokens))), "p50": int(np.median(tokens)),
                       "p99": int(np.percentile(tokens, 99)), "max": max(tokens), "sum": int(sum(tokens))}}


def paired(pa: np.ndarray, pb: np.ndarray, resamples: int, seed: int) -> dict:
    """The mean of the per-problem differences, in points, and its 95% percentile CI over problems resampled."""
    d = 100 * (pa - pb)
    means = d[np.random.default_rng(seed).integers(0, len(d), (resamples, len(d)))].mean(axis=1)
    lo, hi = (float(x) for x in np.percentile(means, [2.5, 97.5]))
    return {"difference": round(float(d.mean()), 2), "ci95": [round(lo, 2), round(hi, 2)], "problems": len(d)}


def compare(a: dict[str, list[dict]], b: dict[str, list[dict]], resamples: int, seed: int, margin: float) -> dict:
    """The score difference with both verdict flags (`equivalent`: the CI inside ± margin; `nonzero`: the CI excludes
    0, which is escalated whatever the margin says); beside it, the difference of the per-problem truncation rates and,
    as a diagnostic, the score over the responses that were not length-capped (problems with some on both sides)."""
    ids = sorted(a)
    key = grade_key(a[ids[0]][0])
    def rates(pred, where=lambda r: True):
        return [np.array([np.mean([pred(r) for r in side[i] if where(r)]) if any(where(r) for r in side[i])
                          else np.nan for i in ids]) for side in (a, b)]
    pa, pb = rates(lambda r: CORRECT[key](r[key]))
    score = paired(pa, pb, resamples, seed)
    lo, hi = score["ci95"]
    score |= {"margin": margin, "equivalent": -margin < lo and hi < margin, "nonzero": lo > 0 or hi < 0,
              "problems_differing": int((pa != pb).sum())}
    ta, tb = rates(lambda r: r.get("finish_reason") == "length")
    full = lambda r: r.get("finish_reason") != "length"                                    # noqa: E731
    ca, cb = rates(lambda r: CORRECT[key](r[key]), full)
    keep = ~(np.isnan(ca) | np.isnan(cb))
    return {"score": score, "length_rate": paired(ta, tb, resamples, seed),
            "score_untruncated": paired(ca[keep], cb[keep], resamples, seed), "resamples": resamples, "seed": seed}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--a", required=True, help="name=run directory")
    ap.add_argument("--b", required=True, help="name=run directory")
    ap.add_argument("--benchmark", required=True, help="the eval-results subdirectory, e.g. aime26, livecodebench")
    ap.add_argument("--problems", type=int, required=True, help="the benchmark's problem count (coverage)")
    ap.add_argument("--margin", type=float, required=True, help="the equivalence margin in points, fixed beforehand")
    ap.add_argument("--resamples", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    (na, ra), (nb, rb) = (x.split("=", 1) for x in (args.a, args.b))
    ta, tb = (task_dir(pathlib.Path(r), args.benchmark) for r in (ra, rb))
    (a, n_a), (b, n_b) = (load(t, args.benchmark, args.problems) for t in (ta, tb))
    if set(a) != set(b) or n_a != n_b:
        raise SystemExit(f"the runs differ: {len(set(a) ^ set(b))} problems not on both sides, repeats {n_a} / {n_b}")
    field = next(f for f in PROMPT if f in a[next(iter(a))][0])
    if any(r[field] != a[i][0][field] for i in a for r in a[i] + b[i]):
        raise SystemExit(f"the prompts ({field}) differ between repeats or engines")
    out = {"benchmark": args.benchmark,
           na: summary(ta, args.benchmark, a, n_a), nb: summary(tb, args.benchmark, b, n_b),
           f"{na} - {nb}": compare(a, b, args.resamples, args.seed, args.margin)}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
