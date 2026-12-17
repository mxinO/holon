"""No Gated DeltaNet kernel (kernels.fla, kernels.gdn_triton) reads or writes past its allocations (M0.3 L0, run once
per class):

    cd plugins && PYTORCH_NO_CUDA_MEMORY_CACHING=1 compute-sanitizer --tool memcheck --show-backtrace device \
        python -m tests.memcheck_gdn_kernels

Without torch's caching allocator every tensor is its own cudaMalloc of exactly its size, so an access past a state
pool (a row on the last unit), the inputs, the chunk indices or the outputs is outside any allocation. Qwen3.5's
shape (Hv 32) and the small one (head dim 64) in both v-head orders: the mixed batch of the L0 (lengths 1 to 1000,
a zero-token row, slot 0 and the last slot) on the chunked path and a decode batch on the recurrent path, each with
has_init mixed and then all set (so the last unit is read too); the convolution on the same batches; the gated norm
with a strided z; the recurrent path on column views of wider rows (q, k, v, a and b read in place); a verify step's
`gdn_rewind.save`, the conv's `verify` and the rule's `layers`.
"""
import torch

from tests import test_gdn_kernels as t


def main() -> None:
    torch.manual_seed(0)
    for shape in ("qwen3.5", "small"):
        hk, hv, d = t.SHAPES[shape]
        c, g = t.channels(hk, hv, d), t.gates(hv)
        batches = [(t.LENS, t.INIT, t.SLOTS), ([1] * len(t.DECODE_SLOTS), t.DECODE_INIT, t.DECODE_SLOTS)]
        for lens, init, slots in batches + [(lens, [True] * len(lens), slots) for lens, _, slots in batches]:
            for order in ("grouped", "tiled"):
                pool = torch.zeros(t.UNITS, hv, d, d, device="cuda")
                t.run_batch(t.gdn(shape, order), t.tokens(sum(lens), hk, hv, d), g, pool, lens, init, slots)
            x = torch.randn(sum(lens), c, device="cuda").bfloat16()
            w = torch.randn(c, t.KERNEL, device="cuda").bfloat16()
            state = torch.zeros(t.UNITS, c, t.KERNEL - 1, device="cuda").bfloat16()
            t.conv(c)(x, w, state, t.dev(slots), t.query_start(lens), t.dev(init, torch.bool))
        norm = t.select("gated_rmsnorm@1", dim=d, eps=t.EPS, dtype="bfloat16")
        zw = torch.randn(37, hv + 1, d, device="cuda").bfloat16()
        norm(torch.randn(37, hv, d, device="cuda").bfloat16(), zw[:, 1:], torch.ones(d, device="cuda").bfloat16())
        x = t.tokens(len(t.DECODE_SLOTS), hk, hv, d)                 # the recurrent path's in-place reads
        wide = {n: torch.cat([v.reshape(len(v), -1)] * 2, 1) for n, v in x.items()}
        views = {n: wide[n][:, :x[n][0].numel()].view(x[n].shape) for n in x}
        pool = torch.zeros(t.UNITS, hv, d, d, device="cuda")
        t.run_batch(t.gdn(shape, "tiled"), views, g, pool, [1] * len(t.DECODE_SLOTS), t.DECODE_INIT, t.DECODE_SLOTS)
        verify(shape, hk, hv, d, c)
    torch.cuda.synchronize()
    print("memcheck run: gated_delta_rule (contiguous and column views, `layers`), causal_conv1d, gated_rmsnorm, "
          "gdn_rewind's save, the conv's verify on qwen3.5 and small")


def verify(shape: str, hk: int, hv: int, d: int, c: int) -> None:
    """A verify step's kernels on exact-size buffers: the rewind's `save` and the conv's `verify` (into `out`) from
    column views (rows on slot 0 and the last unit) and the rule's `layers` over two layers' column views of the saved
    conv outputs."""
    rows, width, layers = [0, t.UNITS - 1], 4, 2
    n = len(rows) * width
    qkvz, ba = torch.randn(n, c + hv * d, device="cuda").bfloat16(), torch.randn(n, 2 * hv, device="cuda").bfloat16()
    state = torch.randn(t.UNITS, c, t.KERNEL - 1, device="cuda").bfloat16()
    bf16 = {"device": "cuda", "dtype": torch.bfloat16}
    bufs = [torch.empty(n, c, **bf16), torch.empty(n, hv, **bf16), torch.empty(n, hv, **bf16),
            torch.empty(len(rows), c, t.KERNEL - 1, **bf16)]
    glue = t.select("gdn_rewind@1", channels=c, kernel_size=t.KERNEL, heads_v=hv, dtype="bfloat16")
    glue.save(qkvz[:, :c], ba[:, hv:], ba[:, :hv], state, t.dev(rows, torch.long), *bufs)
    sx, sa, sb, win = bufs
    t.conv(c).verify(qkvz[:, :c], torch.randn(c, t.KERNEL, device="cuda").bfloat16(), state, t.dev(rows),
                     t.query_start([width] * len(rows)), t.dev([True, True], torch.bool), torch.empty(n, c, **bf16),
                     sx, win, ba[:, hv:], sa, ba[:, :hv], sb)
    rule, mixed = t.gdn(shape, "tiled"), torch.randn(layers, n, c, device="cuda").bfloat16()
    q, k, v = mixed.split([hk * d, hk * d, hv * d], dim=-1)
    ab = torch.randn(layers, n, 2 * hv, device="cuda").bfloat16()
    pools = torch.zeros(layers, t.UNITS, hv, d, d, device="cuda")
    units = t.dev(rows)
    rule.layers(rule.plan([width] * len(rows), per_token=True), q.reshape(layers, n, hk, d),
                k.reshape(layers, n, hk, d), v.reshape(layers, n, hv, d), ab[..., hv:], ab[..., :hv],
                torch.zeros(layers, hv, device="cuda"),
                torch.zeros(layers, hv, device="cuda"), pools, units, t.dev([True, True], torch.bool), units)


if __name__ == "__main__":
    main()
