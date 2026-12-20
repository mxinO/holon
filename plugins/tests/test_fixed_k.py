"""Draft policies. `std.spec.fixed_k` (docs/dev/m04-spec.md D7): k by the number of running requests; with a fallback,
plain decoding while no request has had a real draft lately, and speculation again from the first one.
`std.spec.cost_k` (docs/dev/v1-qwen4-lookup.md D4): a wide verify step only for one running request whose lookup
drafts promise more tokens per cost than the narrow step, by the measured cost and what it learned."""
import types

import pytest
from holon_std.spec.cost_k.plugin import Plugin as CostK
from holon_std.spec.fixed_k.plugin import Plugin


def _policy(**opts):
    return Plugin().build(types.SimpleNamespace(options={"plugins": opts}))


def test_k_by_running_requests():
    policy = _policy(**{"spec.k": "1:3,3:2"})
    assert [policy.k([object()] * n) for n in (1, 2, 3, 8)] == [3, 3, 2, 2]
    assert _policy().k([object()]) == 3
    with pytest.raises(ValueError):
        _policy(**{"spec.k": "2:3"})


def _seq(temperature):
    return types.SimpleNamespace(params=types.SimpleNamespace(temperature=temperature))


@pytest.mark.parametrize("spec, temperatures, k", [
    ("3;t1=2", [1.0], 2), ("3;t1=2", [1.0, 1.5], 2), ("3;t1=2", [0.99], 3), ("3;t1=2", [0.7], 3),
    ("3;t1=2", [0.0], 3), ("3;t1=2", [0.0, 1.0], 3),     # another request: the first table, as without the class
    ("1:3,3:2;t1=1:2,3:1", [1.0] * 2, 2), ("1:3,3:2;t1=1:2,3:1", [1.0] * 3, 1),
    ("1:3,3:2;t1=1:2,3:1", [1.0, 1.0, 0.7], 2), ("3", [1.0], 3)])
def test_k_by_temperature_class(spec, temperatures, k):
    assert _policy(**{"spec.k": spec}).k([_seq(t) for t in temperatures]) == k
    filtered = [_seq(t) for t in temperatures]
    for s in filtered:
        s.params.top_p = 0.9                               # a filtered request: the same class (by temperature)
    assert _policy(**{"spec.k": spec}).k(filtered) == k


@pytest.mark.parametrize("spec", ["3;t1", "3;sampled=2", "3;t1=2;t1=1", "3;t1=", "3;t1=2:2"])
def test_a_bad_class_is_refused(spec):
    with pytest.raises(ValueError):
        _policy(**{"spec.k": spec})


def test_fallback_switches_off_and_back_on():
    policy, seqs = _policy(**{"spec.k": "4", "spec.fallback": 2}), [object(), object()]
    assert policy.ks() == {0, 4} and _policy(**{"spec.k": "1:3,3:2"}).ks() == {2, 3}     # (graphs of width 1: k 0)
    assert _policy(**{"spec.k": "1:3,3:2;t1=1", "spec.fallback": 1}).ks() == {0, 1, 2, 3}
    hot, rows = _policy(**{"spec.k": "3;t1=2", "spec.fallback": 1}), [_seq(1.0)]
    assert hot.k(rows) == 2
    hot.observe(rows[0], 2, 0, 0)
    assert hot.k(rows) == 0                                # the fallback after the class's k
    for _ in range(2):
        assert policy.k(seqs) == 4
        for s in seqs:
            policy.observe(s, 4, 0, 0)                     # no real drafts
    assert policy.k(seqs) == 0                             # plain decoding: the drafter still looks up
    policy.observe(seqs[1], 0, 3, 0)                       # a hit
    assert policy.k(seqs) == 4


def _cost_k(drafts=7, **opts):
    return CostK().build(types.SimpleNamespace(options={"plugins": opts, "max_draft_tokens": drafts, "max_seqs": 2}))


def test_cost_k_goes_wide_by_expected_tokens_per_cost():
    policy = _cost_k(**{"spec.k": "2", "spec.cost": "1.5"})
    narrow, copy = (types.SimpleNamespace(n_draft=n, constrained=False) for n in (2, 7))
    assert policy.ks() == {2, 7} and policy.verify_tokens() == 8           # 1 row of 8, or 2 of 3
    assert policy.k([narrow]) == 2 and policy.k([copy, copy]) == 2         # no lookup row; two rows: never wide
    assert policy.k([types.SimpleNamespace(n_draft=7, constrained=True)]) == 2       # a grammar's row: narrow
    assert policy.k([copy]) == 2               # one lookup row: not yet a copy
    policy.observe(copy, 2, 7, 2)              # (a lookup row that accepted all it verified)
    policy.observe(narrow, 2, 2, 0)            # another row's commit after it (one that finished) leaves it copying
    assert policy.k([copy]) == 7               # priors q 0.88, p 0.8: (0.8 · 5.3 + 0.2 · 2.2) / 1.5 against 2.65 · 1.03
    for _ in range(10):                        # wide steps whose copy had ended when verified: p falls to ≈ 0.25
        policy.observe(narrow, 7, 2, 2)
        policy.observe(copy, 2, 7, 2)
    assert policy.k([copy]) == 2 and policy.narrow_tokens > 2.2             # (narrow rows' mean: learned)
    for _ in range(40):
        policy.observe(copy, 7, 7, 7)
    assert policy.k([copy]) == 7
    assert policy.stats() == {"wide_rows": 50, "wide_misses": 10, "lookup_rows": 51}
    assert _cost_k(drafts=2, **{"spec.k": "2"}).ks() == {2}                 # no room for a wide step: narrow only
    with pytest.raises(ValueError, match="not a table"):
        _cost_k(**{"spec.k": "1:3,2:2"})
