# holon_tools — lock history commands (M0)

The `holon impact | propagate | tune` commands of design §4.4 and §4.6, run as `python -m holon_tools <command>`.
They build engines in-process and call the judge (snapshot trace, L2), so they live outside the core and the judge:
the core only reads lock files (`holon.core.plans`), the judge chooses and measures the tests, and these tools compute
plans (`locks.plan_of`) and decide what goes into a model's lock history (`locks.dumps`/`append`). Locks are written
by these tools only, never by hand.

## Lock history

`plans/<model_id>/<class>/<n>.lock`, the newest `n` is what runs, rollback is the one before. `model_id` is
`<hub id or checkpoint dir name>@<16 hex of config + weight hashes>`; the class is `<gpu>/<toolchain>`, e.g.
`rtx-a5000/cu130-torch2.11`. A lock is TOML:

```toml
digest = "sha256:…"                  # canonical hash of everything below; re-checked on read (hand edits fail)
plan_id = "sha256:…"                 # canonical hash of the plan; re-checked on read
model_id = "Qwen/Qwen3-0.6B@b2a7fdcbde68f255"
fingerprint_class = "rtx-a5000/cu130-torch2.11"
sm = 86
recipe = "sha256:…"                  # canonical hash of the model's ModelSpec

[deploy]
commit = "…"                         # git HEAD the lock was verified at
uv_lock = "none"                     # sha256 of uv.lock, if any

[engine]                             # EngineConfig settings that shape outputs (memory budgets are per host)
cuda_graphs = true
dtype = "bfloat16"
max_step_tokens = 4096
…

[snapshot]
trace = "sha256:…"                   # hash of the snapshot trace's outputs; stored in <class>/snapshots/<hash>.json
uncovered = []                       # sites whose kernel is not run-to-run deterministic

[units]                              # the code that runs, plus the core as "holon"
"std.ops" = { sem = "sha256:…", src = "src2:sha256:…", version = "1.0.0" }

[sites]                              # one kernel binding per site: "<site>/<op>"
"kv/attention.paged_decode@1" = { config = { facts = { … }, props = ["deterministic", "graph_safe"] }, impl = "kernels.triton_attn" }
```

`[units]` pins the core, the plugins of the units the model built, the kernel providers bound at its sites and the
engine's other plugins (model, weight source, sampler, state kinds …); kernel providers loaded only as candidates are
not pinned. `src` (scheme `src2`, its prefix) is sha256 over a unit directory's sorted relative paths and the contents
of its runtime files: without hidden files, `__pycache__`, `*.pyc`/`*.pyo`/`*.so`, `build/`, `dist/`, `*.egg-info` and
`*.md`, and the unit's own tests (top-level `tests/`, `test_*`, `conftest.py`), `docs/` and `examples/` (below the top
level, a vendored tree's are code); a Python file counts by its syntax tree without docstrings (node types and non-empty
fields, no positions), so comments, docstrings and formatting never outdate a lock; `sem` hashes the reference module
the same way. Content only, so a git checkout and an installed copy agree. A lock pinning scheme 1 (a bare `sha256:…`,
every file's bytes) is outdated until propagated. Parsing costs time: `holon serve` hashes every installed unit at its
start, ≈ 0.75 s for 51 units against scheme 1's 0.3 s. `model_id` hashes the weight files: free for hub-cache snapshots
(their blobs are named by sha256); other checkpoint directories are read once and remembered in the user's cache
(`~/.cache/holon/weights`, never the checkpoint), keyed by each file's device, inode, size, mtime and ctime.

## Commands

```
# which locks pin a changed unit: unit names, paths (every unit whose directory holds it), or a git range (units
# whose `src` pin differs: comments, docstrings, tests and docs touch none); anything else is an error
python -m holon_tools impact std.ops
python -m holon_tools impact std/holon_std/ops/kernels.py
python -m holon_tools impact origin/main..HEAD

# carry a model's lock to the checked-out code (one model, this machine's class)
CUDA_VISIBLE_DEVICES=<gpu> python -m holon_tools propagate Qwen/Qwen3-0.6B \
    --golden judge/goldens/qwen3-0.6b/v1-fp32.safetensors --floor judge/goldens/qwen3-0.6b/v1-bfloat16-floor.safetensors
# a new model's first lock (always one approval)
... propagate <model> --new-model --approve --golden … --floor …
# pin the fastest provider per decode op on this GPU, then the same checks as propagate
... tune <model> [--ops attention.paged_decode rmsnorm …] [--batch 8] [--tokens 64] --golden … --floor …

# an offload lock's routing profile, written beside the model file (the store's warm start; outputs never depend on it),
# its engine from the model's lock for this card under the flags given; --ship imports a profile into std's shipped ones
python -m holon_tools profile <model file> [--prompts …] [--max-tokens 64] [--name <stem>.profile.json] [--no-lock]
                              [--plans plans] [engine flags: --host-memory …]
python -m holon_tools profile <profile.json> --ship

# a new build's first lock from another build's lock: its engine settings and kernel pins, no re-bench (flags for
# settings a plan records are refused beside --from, and a moved engine setting or site stops it before L2);
# --supersedes marks the old build (its source.toml)
... propagate <model> --new-model --from <old build's n.lock> --supersedes <old model id> --reference … --approve
# that config's L2 (reference form) on any checkpoint, its candidate recordings saved to <dir>; no lock written
... propagate <model> --from <n.lock> --score-only <dir> --reference …
# two such runs' recordings, tensor by tensor (their metadata aside: hub revision, GPU class)
python -m holon_tools same-recordings <dir> <other dir>

# a draft vocabulary for drafters.mtp (mtp.vocab): the target's greedy emissions counted, held-out coverage and
# Good–Turing mass in the record, a bench session's timed spans kept out (its requests.json, checked to be this
# corpus); --ship imports a counted file into the drafter's vocab/
python -m holon_tools draft-vocab <model> [--prompts …] [--corpus …] [--exclude <requests.json> …] [--max-tokens 8192]
                                  [--tokens 1000000] [--out .] [--json record] [engine flags]
python -m holon_tools draft-vocab <sha16>.json --ship
# a tune first A/Bs, as served (bench/offload_ctx.py sessions, from a process holding no CUDA context), a fixed-k
# card's k (default 2 and 3), then its k at temperature 1 and above (spec.k's t1 table, default 1, 2 and 3; arms at
# temperature 1 and an equal-text rule at the lock's max_seqs, docs/dev/v1-per-temp-k.md; a candidate that shortens
# the context served or the requests held at full length, or whose greedy decode falls under a no-regression floor, is
# declined, its reason recorded) and the shipped vocabularies counted on this model,
# adopted by docs/dev/v1-draft-start.md D3's rules, on the card tuned (--ab-gpu: another, of its class); then measures
# spec.cost, the clock, the CPU split and the kernels on the drafting adopted
... tune <model> --from <n.lock> [--spec-k none|<k>…] [--spec-k-t1 none|<k>…] [--draft-vocab none|<sha16>]
             [--prefill-ref <lock> [--prefill-ref-python <python>]] [--draft-ab-only | --draft-options spec.k=3 …]
```

A superseded build's histories stay: `scripts/ci/check_locks.py` only re-reads them, and `--release` asks the
successor for a current newest lock of every class the old build had.

The tools build engines in process, which never derive a deployment value (docs/dev/v1-auto-config.md P2): an offload
or tier lock's runs pass `--host-memory BYTES` (its pools' bytes; a start refuses with what they need), and
`--memory-fraction` keeps its 0.9 default unless given.

Common flags: `--plans <dir>` (default `plans`), `--class C` (start from that class's newest lock; default this
machine's class, else the nearest class's), `--prompts` (prompt set of L2 and of the snapshot trace; default
`judge/prompts/v1.jsonl`), `--approve`, `--snapshot-runs 3`, `--allow-approx`, and every EngineConfig field as
a flag (`--device`, `--dtype`, `--max-seqs`, …). `propagate`/`tune` exit 0 when nothing needs doing or the lock was
written, 2 when the new lock waits for `--approve`, 1 on failure. A plan that binds a plugin declaring
`numerics = "approx"` (e.g. the route tail skip, `docs/dev/v1-offload.md` §6) is never written without `--allow-approx`:
such a lock is a human gate, never a default.

`propagate` builds the plan the checked-out code resolves with the lock's kernel pins (they isolate the model from
kernels installed since) and the engine settings given as flags (a changed setting is a plan change like any other),
then:

| outcome | condition | effect |
|---|---|---|
| unchanged | the plan equals the lock's except for `commit` | nothing written |
| advance | only code pins changed (`commit`, `uv_lock`, `unit:*`), the snapshot trace (run twice, or three times with `--snapshot-runs 3`) is run-identical and byte-identical to the lock's, and no `uncovered` site (old or new) changed | next lock appended; no L2 |
| approve | the trace moved, an uncovered site changed, or a first lock: judge L2 vs the recorded golden passes the floor budgets; a byte-identical trace with more than code changed (engine settings, site bindings, sources, the recipe, another class's lock) skips L2 | written with `--approve` |
| fail | L2 fails, or the new snapshot trace is not run-identical while every kernel claims determinism | nothing written |

A code change whose trace is byte-identical advances without a human and without L2 (owner, 2026-10-21; design
§4.6's changed-line coverage is not recorded, and the identical trace alone is accepted). L2 runs only when the trace
moves, against the
golden and floor recorded before (`--golden`, `--floor`); propagation never records a golden. A deployment whose
quantized calls take two kernel paths (an offload store's short passes beside its long ones) gives a floor per path
(`--floor <mmq floor> <mmvq floor>`): each call must take a path one of them emulates, and L2 must pass every
floor's budgets. A model with no fp32 golden is judged in L2's reference form instead (`--reference <ref>...`,
one bf16 GPU reference per prompt set, each by the budgets beside it: `docs/dev/v1-glm.md` D15a); the lock records
how it was judged in a `[judged]` table, which a lock advanced without L2 inherits. `--snapshot-runs 3`
asks for a third identical run, for race-prone features. Propagation runs at a release or a milestone's close only
(`docs/dev/release.md` §22). A plan with uncovered sites may have no run-identical trace; its lock then records no
snapshot and every change goes through L2. The commit does not count as a change: a lock committed in commit C can
never name C, so counting it would make every re-run write another lock. Core changes are seen through the core's
own `holon` unit pin. Starting from another class's lock (no lock for this class yet), only the pins whose provider
runs here are kept.

`tune` builds the base plan, lists for each decode op the providers that run here and support every site, and
benchmarks one op at a time; a pinned provider is replaced only when beaten by more than 3%, so re-tuning does not
flip pins on noise. With `--clock` (an engine with a state tier, `--slots tier=std.state_tier`) it first fits the
tier's `state_tier.step_cost` (`docs/dev/v1-kv-tiers.md` D4) to timed steps at the given settings, prefill steps of one
row at 256–2048 tokens and decode steps at every row count, in relative error, and the lock takes it. The engine
settings are the flags', not the starting lock's: pass the lock's (as `--max-seqs 4 --max-model-len …`).

The snapshot trace is the judge's (`holon_judge.snapshot.trace`): a 2048-token prompt, the same prompt extended and
submitted once the first has finished (a prefix-cache hit, its two tokens scored with top-5 logprobs, so long-context
and chunked-prefill numerics reach the trace bits), and 62 short requests with staggered lengths, so the
decode batch shrinks through every graph bucket up to 64; seeded sampling (n = 2 included), logprobs and prompt
logprobs. Each run records the step widths it covered and the prefix tokens saved. On Qwen3-0.6B (RTX A5000, default
engine settings) it is run-identical across 3 runs, covers widths 1–64 except 56, 58 and 60 (every bucket up to 64)
and saves 2064 prefix tokens. Timings for Qwen3-0.6B on an RTX A5000: a first lock (two trace runs + L2 over v1)
≈ 18 s, a no-op re-run ≈ 10 s, `tune` over the five decode ops ≈ 63 s.

## Not yet

- Changed-line coverage (§4.6): auto-advance takes a byte-identical trace of a code change without it (owner,
  2026-10-21).
- Approval also requires "no L2 metric regresses beyond δ vs the current lock": needs the lock's L2 metrics stored.
- The trace's long context stops at the prompt set's longest prompt (2048 tokens); buckets above 64 (`max_seqs` >
  64), spec decoding and grammar are not exercised.
- CI `isolation-check` (re-run propagate on trusted GPU runners and reject unreproducible locks), sweeping all models.
- A lock with an offloaded MoE's CPU split (F5b, `docs/dev/v1-offload.md` §6): L2 scores the lock's own settings, and
  F5b's path-aware floor needs a frozen placement at one token per step, so `propagate` and `tune --cpu-split` (without
  `--no-lock`) stop with the judge's `ValueError`; F5b's bounded L2 runs by hand (`judge/f5b_l2.py`, then
  `holon_judge golden --cpu-split` and `compare`). Plan §10's "F5b locks".
- The engine/supervisor starting from the newest lock (`nearest_class` + `lock_overrides`), with an `unverified`
  lock's pins as soft preferences: a borrowed lock may pin kernels this GPU cannot run.
