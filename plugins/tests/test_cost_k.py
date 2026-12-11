"""`std.spec.cost_k` (docs/dev/v1-qwen4-lookup.md D4): a wide verify step only where the rows a lookup took over
promise more tokens per cost than the narrow step, by the measured cost table and the learned continuation rate."""
import types

import pytest
from holon_std.spec.cost_k.plugin import Plugin


def _policy(**opts):
    return Plugin().build(types.SimpleNamespace(options={"plugins": opts, "max_draft_tokens": 12, "max_seqs": 2}))


def test_wide_steps_follow_expected_tokens_per_cost():
    policy = _policy(**{"spec.k": "2", "spec.cost": "1:13=2.0,2:13=3.5"})
    narrow, copy = types.SimpleNamespace(n_draft=2), types.SimpleNamespace(n_draft=12)
    assert policy.ks() == {2, 12}
    assert policy.k([narrow]) == 2                    # no row a lookup took over
    assert policy.k([copy]) == 12                     # prior q 0.93: 8.7 tokens at cost 2 against 2.8 at 1
    assert policy.k([copy, narrow]) == 2              # two rows: (8.7 + 2.2) / 3.5 against (2.8 + 2.2) · 1.03
    for _ in range(10):                               # copies that stop after one token: q falls to ≈ 0.58
        policy.observe(copy, 12, 12, 1)
    assert policy.k([copy]) == 2
    assert policy.stats() == {"wide_rows": 10, "lookup_rows": 10}
    assert _policy(**{"spec.k": "2"}).ks() == {2, 12}                 # default: the widest, a linear shape
    with pytest.raises(ValueError):
        _policy(**{"spec.k": "2", "spec.cost": "1:3=1.5"})          # a "wide" width that is the narrow one
