"""FN's core seams (docs/dev/v1-flash-next.md §4), proven with toys (`holon_testing.toy_streams`) on a tiny Qwen3 before
a
model uses them:

- **C1, the residual width** (`ModelSpec.residual`): the trunk carries two float32 streams ([T, 2H]); the final norm
  collapses them. A step's trunk, `forward`, prompt logprobs, a tap and the drafter see [T, 2H] float32, eager on the
  CPU and from CUDA graphs on the GPU, where the startup profile checks the declared width (a wrong one fails there).
- **C2, state declared by the block**, through **C3** (`BuildCtx.unit_class`): the block forwards a nested Ref's
  state hooks — a Slot running sum of the token ids at layer 1 (the `recurrent` kind, alignment 64, `in_step` 64). A
  200-token prompt in steps of at most 100 tokens is cut at 64 and 128 (the budget rounded to the grid) and checkpoints
  at 192 in-step; a second request with that prefix hits at 192 and adopts the payload; speculative verify steps
  (prompt lookup) rewind it to their accepted tokens. Greedy output equals a model-only build's (the sum moves the
  logits, so a wrong state shows); the GPU run captures its decode and verify graphs.
- **The graphs' price** (docs/dev/v1-graph-mem.md D1): the startup profile prices the graphs the start then captures
  at what they hold beyond the free-memory read after it, so the capture grows device use by that much (to the 2 MiB
  the driver reports in): exec memory the driver keeps from the profile's graphs is not counted twice.
- **Graphs keyed by reach** (D2–D4): the block's sum planner keys its graphs by whether a row reaches past 64 and past
  128 tokens, as QSA's dense or sparse attention does past its limit; the start finds and captures all three regimes,
  each a forward graph and a tail graph per sampler variant, and serving captures nothing. A key part outside the
  contract (true for rows that reach 205–208 tokens only, then false again) is never captured: exactly those steps run
  eagerly, counted. The sum's rewind indexes through a tensor the forward's `prepare_device` allocates; greedy requests
  (across 64, across 128, past 200) and a seeded top-p one decode the same from the graphs as eagerly. The GPU run's
  policy never answers 0, so no width-1 graph is captured (D5), and a prompt whose last step is one token drafts after
  it eagerly, not as a miss.
- The planner rule: on the block's path a Slot group without a planner is refused; a mixer's group without one keeps
  today's default planner and says once that its steps run without CUDA graphs.
"""
import dataclasses
import re
import subprocess
import sys
import types

import pytest
import torch
from holon.api import Paged, Ref, Residual, SamplingParams, StateSpec
from holon.core import assembly, platform
from holon.core.build import BuildContext, StepContext, build_model, load_weights
from holon.core.engine import Engine, EngineConfig
from holon.core.executor import Executor
from holon.core.plugins import PluginError
from holon_testing.toy_streams import plugin as toy

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
GREEDY = SamplingParams(temperature=0.0, max_tokens=12, ignore_eos=True)
SPEC = dict(max_draft_tokens=3,
            slots={"drafter": "testing.toy_streams", "draft_policy": "std.spec.fixed_k", "verifier": "std.spec.greedy"})


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("tiny_qwen3_streams")
    Qwen3ForCausalLM(Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                 num_attention_heads=2, num_key_value_heads=1, head_dim=64, eos_token_id=None,
                                 tie_word_embeddings=False)).save_pretrained(path)
    return path


@pytest.fixture
def streams(monkeypatch):
    """The Qwen3 recipe on two float32 streams, a running sum in its block (at layer 1) and another as layer 0's mixer
    in place of its attention (its own group); `streams.block` / `streams.width` / `streams.align` pick the block
    (planned or not), the declared width (in hidden sizes) and the mixer's alignment."""
    from holon_plugins.models.qwen3 import plugin as qwen3

    recipe, knobs = qwen3.Plugin.recipe, types.SimpleNamespace(block="toy.planned_block@1", width=2, align=64)

    def move(target: str) -> str:                   # the toys wrap the units the rules fill
        return re.sub(r"^(embed|norm|layers\.\{i\})\.", r"\1.inner.", target)

    def wide(c, source):
        spec = recipe(c, source)
        rules = tuple(dataclasses.replace(r, target=move(r.target)) for r in spec.weights.rules)
        skip = (*spec.weights.skip, "model.layers.0.self_attn.")                      # layer 0's mixer: the sum
        mixer = Ref("toy.running_sum@1", name="mixer", alignment=knobs.align)
        return dataclasses.replace(
            spec, embed=Ref("toy.wide_embed@1", inner=spec.embed), norm=Ref("toy.wide_norm@1", inner=spec.norm),
            block=Ref(knobs.block, inner=spec.block, inner_norm=spec.norm, pre=Ref("toy.running_sum@1"), pre_at=(1,)),
            layers=(dataclasses.replace(spec.layers[0], mixer=mixer), *spec.layers[1:]),
            residual=Residual(knobs.width * spec.hidden, "float32"),
            weights=dataclasses.replace(spec.weights, rules=rules, skip=skip))

    monkeypatch.setattr(qwen3.Plugin, "recipe", staticmethod(wide))
    return knobs


def _prompts() -> tuple[list[int], list[int]]:
    g = torch.Generator().manual_seed(1)
    a = torch.randint(1, 128, (50,), generator=g).tolist() * 4                # repeats: prompt lookup drafts
    return a, a + torch.randint(1, 128, (20,), generator=g).tolist()          # b: a's 200 tokens, then its own


def _reference(engine: Engine, prompts: list[list[int]], device: str) -> list[list[int]]:
    """Greedy continuations from a model-only build of the same spec (no state: whole sequences from zero)."""
    ctx = BuildContext(engine.plugins, torch.device(device), engine.cfg.dtype)
    model = build_model(engine.spec, ctx)
    load_weights(model, ctx, engine.source.tensors())
    out = []
    with torch.no_grad():
        for p in prompts:
            ids = list(p)
            for _ in range(GREEDY.max_tokens):
                ids.append(int(model(StepContext.whole_sequences([ids], device))[-1].argmax()))
            out.append(ids[len(p):])
    return out


def _record(monkeypatch) -> tuple[list, set]:
    """The block's sum planner's row lengths per step, and every sum's in-step publishes as (spec, position)."""
    plans, publishes = [], set()
    plan_bounds = toy.SumPlanner.plan_bounds

    def record(self, batch, pages):
        if self.spec == toy.GROUP:
            plans.append(batch.plan.n_query.tolist())
        publishes.update((p.spec, p.offset + int(batch.plan.start_upper[p.row])) for p in batch.plan.publishes
                         if p.spec == self.spec)
        return plan_bounds(self, batch, pages)

    monkeypatch.setattr(toy.SumPlanner, "plan_bounds", record)
    return plans, publishes


def _run(tiny, device: str, monkeypatch, fallback: int = 2) -> tuple[Engine, list, list[list[int]], dict]:
    """One engine with prefix caching and speculation (`spec.fallback`: `fallback`): a, then b; the sums' in-step
    publishes and row lengths recorded."""
    plans, publishes = _record(monkeypatch)

    gpu = device == "cuda"
    engine = Engine(EngineConfig(str(tiny), device=device, dtype=torch.bfloat16 if gpu else torch.float32,
                                 page_size=16, max_seqs=3, max_step_tokens=100, max_model_len=320,
                                 state_memory=None if gpu else 1 << 22,
                                 plugin_options={"spec.k": "3", "spec.fallback": fallback}, **SPEC))
    plans.clear()                                             # (the start's warm-up steps: not the requests')
    publishes.clear()
    accepted = []
    observe = engine.policy.observe
    engine.policy.observe = lambda seq, k, n, a: (accepted.append(a), observe(seq, k, n, a))
    a, b = _prompts()
    out = [engine.generate([a], GREEDY)[0]]
    saved = engine.stats()["prefix_tokens_saved"]
    out.append(engine.generate([b], GREEDY)[0])
    return engine, out, plans, {"publishes": publishes, "accepted": accepted,
                                "hit": engine.stats()["prefix_tokens_saved"] - saved}


def test_streams_and_block_state_on_the_cpu(tiny, streams, monkeypatch):
    engine, out, plans, seen = _run(tiny, "cpu", monkeypatch)
    a, b = _prompts()
    assert out == _reference(engine, [a, b], "cpu")
    assert [64, 64, 72] == [p[0] for p in plans[:3]]          # a's prefill: cut at 64 and 128 (the step budget)
    assert {(toy.GROUP, 192), (f"{toy.GROUP}.mixer", 192)} <= seen["publishes"]    # both sums in-step at 192 …
    assert seen["hit"] == 192                                                         # … then b's hit adopts them
    assert any(seen["accepted"])                              # verify steps accepted drafts: the sum rewound
    width = (2 * engine.spec.hidden,)
    assert engine.executor.drafter.seen == {("run", width, torch.float32), ("tap", width, torch.float32)}
    rid = engine.add(a, SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1))
    deltas = []
    while not any(d.finish_reason for d in deltas if d.rid == rid):
        deltas += engine.step()
    lp = next(d.prompt_logprobs for d in deltas if d.prompt_logprobs is not None)
    assert len(lp.token) == len(a) - 1 and all(x <= 0 for x in lp.token)


def test_block_state_needs_a_planner_a_mixers_default_says_so_and_alignments_agree(tiny, streams, capsys,
                                                                                   monkeypatch):
    cfg = dict(model=str(tiny), device="cpu", dtype=torch.float32, max_model_len=128, state_memory=1 << 22)
    streams.align = 16                                        # the mixer's sum off the block's grid: said at startup
    Engine(EngineConfig(**cfg)).close()
    assert "non-paged state of alignments [16, 64]: prefix hits need one" in capsys.readouterr().err
    streams.block = "toy.wide_block@1"                        # the block forwards its specs, not a planner
    with pytest.raises(PluginError, match="declares Slot state without a planner"):
        Engine(EngineConfig(**cfg))

    class Mixer:                                              # paged state, no planner: today's default
        @classmethod
        def state_specs(cls, params, layers, ctx):
            return [StateSpec("kv", "paged@1", Paged(8, 16), layers, "test")]

    monkeypatch.setattr(assembly, "_bind", lambda *a: None)
    ctx = types.SimpleNamespace(unit_class=lambda ref: Mixer, device=torch.device("cuda"))
    layers, cuda = (types.SimpleNamespace(mixer=Ref("toy.mixer@1")),), types.SimpleNamespace(cuda_graphs=True)
    _, planners = assembly._bind_layers(layers, ctx, None, None, cuda)
    assert isinstance(planners["kv"], assembly._PagesPlanner)
    assert "state group 'kv' has no planner: steps run without CUDA graphs" in capsys.readouterr().err
    assembly._bind_layers(layers, ctx, None, None, cuda, plan_only=True)     # a drafter's sub-step planners: once
    assert capsys.readouterr().err == ""


def test_block_state_through_a_state_tier(tiny, streams):
    """With the `tier` slot: a filler request pushes a's blocks off a tight device pool into the toy tier; b then hits
    at 192, its blocks restored from the tier and both sums' checkpoints adopted from the tier's copies."""
    engine = Engine(EngineConfig(str(tiny), device="cpu", dtype=torch.float32, page_size=16, max_seqs=1,
                                 max_step_tokens=100, max_model_len=320, state_memory=24 * 16 * 512 + (1 << 12),
                                 slots={"tier": "testing.toy_tier"}, host_memory=64 << 20))
    a, b = _prompts()
    out = [engine.generate([a], GREEDY)[0]]
    engine.generate([torch.randint(1, 128, (230,), generator=torch.Generator().manual_seed(2)).tolist()], GREEDY)
    rid, tokens, cached = engine.add(b, GREEDY), [], None
    while engine.has_work():
        for d in engine.step():
            tokens += d.token_ids if d.rid == rid else []
            cached = d.cached_tokens if d.rid == rid and d.cached_tokens is not None else cached
    assert cached == 192 and engine.tier.counts["loaded_blocks"] > 0
    assert out + [tokens] == _reference(engine, [a, b], "cpu")
    engine.close()


def _cls(n: int) -> tuple[int, int]:
    """A count as a Triton launch tells it apart: == 1, a multiple of 16 or neither, and (as launchers pick tiles) the
    count itself to 16, its power-of-two range past it."""
    return (1 if n == 1 else 16 if n % 16 == 0 else 0), (n if n <= 16 else (n - 1).bit_length())


@pytest.mark.parametrize("kw", [SPEC | {"plugin_options": {"spec.k": "3"}}, {"chunk_with_decode": 24}],
                         ids=["drafting", "mixed"])
def test_the_start_warms_every_step_shape_serving_takes(tiny, streams, monkeypatch, kw):
    """Nothing compiles while serving (design §7.4): the block's running sum stands for a JIT kernel, keyed as Triton
    specializes it — by its step's token count and row count (`_cls`), whether it is mixed, whether a row reaches past
    64 and past 128 tokens (the planner's graph keys say so, as QSA's dense or sparse path past its limit) and whether
    it fills a checkpoint in-step. Every key prompts of each length to past two step budgets take — one at a time, three
    at once, a prefix hit leaving one token, rows reaching past 128, verify or mixed steps — was taken at start."""
    plan_bounds, forward = toy.SumPlanner.plan_bounds, toy.RunningSum.forward
    keys = []

    def reach(self, batch, pages):
        meta = plan_bounds(self, batch, pages)
        if meta.graph_key is not None:
            far = int((batch.plan.start_upper + batch.plan.n_query).max())
            meta.graph_key = (*meta.graph_key, far > 64, far > 128)
        return meta

    def keyed(self, x, ctx):
        plan, meta = ctx.batch.plan, ctx.meta(self.spec)
        far = int((plan.start_upper + plan.n_query).max())
        keys.append((_cls(len(x)), _cls(len(plan.n_query))[0], plan.n_decode > 0, far > 64, far > 128,
                     meta.publish is not None))
        return forward(self, x, ctx)
    monkeypatch.setattr(toy.SumPlanner, "plan_bounds", reach)
    monkeypatch.setattr(toy.RunningSum, "forward", keyed)
    engine = Engine(EngineConfig(str(tiny), device="cpu", dtype=torch.float32, page_size=16, max_seqs=3,
                                 max_step_tokens=100, max_model_len=320, state_memory=1 << 22, **kw))
    engine.executor.warm_up()                          # (a start runs it on a GPU only: CPU kernels never compile)
    warmed, serving = set(keys), len(keys)
    g = torch.Generator().manual_seed(3)
    ids = lambda n: torch.randint(1, 128, (n,), generator=g).tolist()          # noqa: E731
    once = dataclasses.replace(GREEDY, max_tokens=3)
    for n in range(1, 231):
        engine.generate([ids(n)], once)
    for n in (1, 17, 40, 99, 150):
        engine.generate([ids(n), ids(n + 1), ids(2 * n)], once)
    p = ids(192)
    engine.generate([p], once)
    engine.generate([p + ids(1), p + ids(2)], dataclasses.replace(GREEDY, max_tokens=8, logprobs=1))
    assert engine.stats()["prefix_tokens_saved"] > 0
    assert set(keys[serving:]) <= warmed, sorted(set(keys[serving:]) - warmed)
    engine.close()


class _Chain(list):
    """A hook chain as Triton's runtime knobs hold them (`add`, `remove`, called in order)."""

    def add(self, hook) -> None:
        self.append(hook)

    def __call__(self, *args) -> None:
        for hook in self:
            hook(*args)


@pytest.mark.strict_warm_marker
def test_a_cached_start_replays_the_steps_that_first_launch_a_kernel(tiny, streams, monkeypatch, tmp_path):
    """No module loads while serving (docs/dev/v1-draft-start.md D9 (iv)): the block's running sum stands for a JIT
    kernel launched through an injected source as Triton's hooks report it, a variant (its function) per key it is
    compiled for (`_cls` of its tokens and rows, mixed, and whether its rows are verified: a verify step's own) loaded
    at its first launch in the process. A start's full warm-up, after the measured profile, keeps the steps that first
    launched one, by content, decode and verify steps among them; a cached start's warm-up replays only those and
    launches every variant the full one did, and serving launches none new. A second engine of the plan in the process
    keeps the same steps but loaded none of their kernels, so it keeps no list (no marker: its loaded bytes would be
    short). The marker the start leaves reads back as its steps; its name tells a given budget from a measured one."""
    forward, source, functions, launches = toy.RunningSum.forward, types.SimpleNamespace(), {}, []
    source.launch_enter_hook, source.kernel_load_end_hook = _Chain(), _Chain()

    def keyed(self, x, ctx):
        plan = ctx.batch.plan
        key = (_cls(len(x)), _cls(len(plan.n_query))[0], plan.n_decode > 0, int(plan.n_logits.max(initial=0)) > 1)
        if key not in functions:                            # loaded at its first launch in the process
            functions[key] = len(functions)
            source.kernel_load_end_hook(None, functions[key], "sum", None, "")
        source.launch_enter_hook(types.SimpleNamespace(get=lambda: {"function": functions[key]}))
        launches.append(key)
        return forward(self, x, ctx)
    monkeypatch.setattr(toy.RunningSum, "forward", keyed)
    cfg = EngineConfig(str(tiny), device="cpu", dtype=torch.float32, page_size=16, max_seqs=3, max_step_tokens=100,
                       max_model_len=320, state_memory=1 << 22, **SPEC, plugin_options={"spec.k": "3"})
    engine = Engine(cfg)
    ex, kernels = engine.executor, platform.jit_kernels
    monkeypatch.setattr(platform, "jit_kernels", lambda: kernels(source))
    monkeypatch.setattr(platform, "free_memory", lambda device: 2 << 22)      # (a budget of 4 MiB at fraction 0.5)
    monkeypatch.setattr(platform, "peak_memory", lambda device, fn: (fn(), 0)[1])
    monkeypatch.setattr(platform, "loaded_memory", lambda device, fn: fn() or 3)

    def start(steps):                                   # the start's measured budget: the profile, then the warm-up
        launches.clear()
        engine.ledger.materialize(ex.state_memory(engine.ledger, 0.5, steps))
        engine.state.reset_padding()
        return set(launches)
    full = start(None)
    monkeypatch.setattr(platform, "jit_cache", lambda: (tmp_path, "toy"))
    marker = engine._jit_marker()[0]
    engine._mark(marker)                                # what the start leaves, read back
    steps = engine._jit_marker()[1]
    assert ex.loaded == 3 and steps == ex.warm_steps and {s[0] for s in steps} == {"step", "decode"}
    assert start(steps) == full and ex.warm_steps == steps          # a cached start: the full one's variants
    with kernels(source) as (launched, _):
        ex.warm_up(None, launched)
    assert ex.warm_steps == steps                                  # a second engine's list: the same
    start(None)
    assert ex.warm_steps is None                                   # ... but its kernels loaded before: no marker
    serving = len(launches)
    g = torch.Generator().manual_seed(3)
    for n in (1, 99, 230):
        engine.generate([torch.randint(1, 128, (n,), generator=g).tolist()], dataclasses.replace(GREEDY, max_tokens=3))
    assert set(launches[serving:]) <= full
    engine.cfg = dataclasses.replace(cfg, state_memory=None)
    assert engine._jit_marker()[0] != marker and engine._jit_marker()[1] is None
    engine.close()


@CUDA
def test_graphs_leave_no_segment_in_their_pool():
    """What a library makes once per stream (cuBLAS's workspace) is made by the warm-up, on the capture's stream: made
    inside the capture, it would hold its pool's segment after the graphs are dropped, past their price (D1). In a
    process of its own: clearing the workspaces would free those other engines' graphs still point to."""
    body = """
import torch
from holon.core import platform
platform.configure_allocator(torch.device("cuda"))
torch._C._cuda_clearCublasWorkspaces()   # (torch 2.11: the next matmul on each stream makes its workspace again)
a = torch.ones(64, 64, device="cuda")
graphs = platform.Graphs(a.device)
pool = graphs._pool
graphs.capture("matmul", lambda: a @ a, keep=False)
del graphs
torch.cuda.synchronize()
torch.cuda.empty_cache()
print([s["total_size"] for s in torch.cuda.memory_snapshot() if s["segment_pool_id"] == pool])
"""
    out = subprocess.run([sys.executable, "-c", body], capture_output=True, text=True, check=True).stdout
    assert out.split() == ["[]"], out


@CUDA
def test_streams_and_block_state_from_cuda_graphs(tiny, streams, monkeypatch):
    priced, grown, captures, band = [], [], [], set()
    held, capture = platform.held_memory, Executor.capture_graphs

    def free() -> int:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        return torch.cuda.mem_get_info()[0]

    def captured(self):
        before = free()
        capture(self)
        grown.append(before - free())
        captures.append(len(self.graphs))
    monkeypatch.setattr(platform, "held_memory", lambda device, fn: priced.append(held(device, fn)) or priced[-1])
    monkeypatch.setattr(Executor, "capture_graphs", captured)
    plan_bounds = toy.SumPlanner.plan_bounds

    def reach(self, batch, pages):                            # rows past 64, past 128 tokens: graphs of their own
        meta = plan_bounds(self, batch, pages)
        if meta.graph_key is not None:
            far = int((batch.plan.start_upper + batch.plan.n_query).max())
            meta.graph_key = (*meta.graph_key, far > 64, far > 128, 204 < far <= 208)    # (the last: no contract)
            if captures and 204 < far <= 208:                 # (serving) a step outside the contract
                band.add(batch.plan.step)
        return meta
    monkeypatch.setattr(toy.SumPlanner, "plan_bounds", reach)
    engine, out, plans, seen = _run(tiny, "cuda", monkeypatch, fallback=0)     # k 3 always: no width-1 graph
    assert engine.executor._graph_widths(1) == [4]
    assert len(priced) == len(grown) == 1 and abs(priced[0] - grown[0]) <= 2 << 20, (priced, grown)
    stats = engine.stats()
    assert stats["graphs"] == captures[0] and stats["graph_misses"] == len(band) > 0     # only the band eager
    keys = engine.executor.graphs._graphs
    forwards = [key for key in keys if isinstance(key[0], int)]
    assert len(keys) == 4 * len(forwards)                     # each forward's tails: greedy, sampled, top-p
    reached = {k[-3:] for key in forwards for k in key[2:] if k[0].startswith("toy.sum")}
    assert reached == {(False, False, False), (True, False, False), (True, True, False)}
    assert stats["spec_verify_steps"] - stats["spec_verify_steps_graphed"] <= len(band)
    assert seen["hit"] == 192 and any(seen["accepted"]) and all(len(o) == GREEDY.max_tokens for o in out)
    width = (2 * engine.spec.hidden,)
    assert engine.executor.drafter.seen == {("run", width, torch.float32), ("tap", width, torch.float32)}
    a, b = _prompts()                     # and from the graphs as eagerly: rows across 64 and 128 tokens, top-p
    top_p = SamplingParams(temperature=1.0, top_p=0.9, seed=7, max_tokens=12, ignore_eos=True)
    short = (a[:60], a[:120], a[:65])                         # a[:65]: its prompt's last step one token, drafting
    graphed = [engine.generate([p], GREEDY)[0] for p in short] + engine.generate([a[:150]], top_p)
    assert engine.stats()["graph_misses"] == len(band)
    engine.executor.graphs = None
    assert [engine.generate([p], GREEDY)[0] for p in (a, b)] == out
    assert [engine.generate([p], GREEDY)[0] for p in short] + engine.generate([a[:150]], top_p) == graphed
    engine.close()
    streams.width = 3                                         # declared 3H, the trunk returns 2H: the profile says so
    with pytest.raises(ValueError, match=r"not the \[T, 192\] torch.float32 the model declares"):
        Engine(EngineConfig(str(tiny), device="cuda", max_model_len=128))


@CUDA
def test_an_explicit_budget_warms_up_on_the_minimum_pools(tiny, monkeypatch):
    """A start given its `state_memory` warms up as a measured start does: on minimum-size pools, before the budget
    is materialized (beside full pools, an uncached warm-up's steps ran out of memory at a fixed fraction)."""
    pools, warm = [], Executor.warm_up
    monkeypatch.setattr(Executor, "warm_up", lambda self, *a: pools.append(sum(
        p.capacity * p.unit_bytes for p in self.pools.values() if not p.host)) or warm(self, *a))
    engine = Engine(EngineConfig(str(tiny), device="cuda", max_seqs=2, max_model_len=128, state_memory=64 << 20))
    assert len(pools) == 1 and 0 < pools[0] < engine.ledger.device_bytes() // 8, (pools, engine.ledger.device_bytes())
    engine.close()
