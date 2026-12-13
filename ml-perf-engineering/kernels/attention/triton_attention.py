# single-head attention in Triton, same online softmax idea as attn_tiled.cu
import torch
import triton
import triton.language as tl
from triton.testing import do_bench


@triton.jit
def attn_kernel(
    Q, K, V, O,
    N, scale,
    sqm, sqd, skn, skd, svn, svd, som, sod,
    BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr, PAD_D: tl.constexpr,
    DOT_PRECISION: tl.constexpr = "ieee",
):
    # one program handles BM query rows; PAD_D = head dim rounded up to a power of two (>= 16)
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.arange(0, PAD_D)
    keys = tl.arange(0, BN)
    q = tl.load(
        Q + rows[:, None] * sqm + cols[None, :] * sqd,
        mask=(rows[:, None] < N) & (cols[None, :] < BD), other=0.0,
    )

    running_max = tl.full((BM,), -float("inf"), tl.float32)
    denominator = tl.zeros((BM,), tl.float32)
    numerator = tl.zeros((BM, PAD_D), tl.float32)

    for start in range(0, tl.cdiv(N, BN)):
        key_rows = start * BN + keys
        k = tl.load(
            K + cols[:, None] * skd + key_rows[None, :] * skn,
            mask=(cols[:, None] < BD) & (key_rows[None, :] < N), other=0.0,
        )
        scores = tl.dot(q, k, input_precision=DOT_PRECISION) * scale
        scores = tl.where(key_rows[None, :] < N, scores, -float("inf"))  # padded keys get weight 0
        new_max = tl.maximum(running_max, tl.max(scores, axis=1))
        rescale = tl.exp(running_max - new_max)
        weights = tl.exp(scores - new_max[:, None])
        v = tl.load(
            V + key_rows[:, None] * svn + cols[None, :] * svd,
            mask=(key_rows[:, None] < N) & (cols[None, :] < BD), other=0.0,
        )
        numerator = numerator * rescale[:, None]
        numerator = tl.dot(weights, v, numerator, input_precision=DOT_PRECISION)
        denominator = denominator * rescale + tl.sum(weights, axis=1)
        running_max = new_max

    result = numerator / denominator[:, None]
    tl.store(
        O + rows[:, None] * som + cols[None, :] * sod, result,
        mask=(rows[:, None] < N) & (cols[None, :] < BD),
    )


def my_attention(Q, K, V, scale, BM=64, BN=64):
    n, head_dim = Q.shape
    O = torch.empty((n, head_dim), device=Q.device, dtype=Q.dtype)
    # tf32x3 on Ampere/Ada, plain fp32 on older GPUs
    precision = "tf32x3" if torch.cuda.get_device_capability(Q.device)[0] >= 8 else "ieee"
    attn_kernel[(triton.cdiv(n, BM),)](
        Q, K, V, O, n, scale,
        *Q.stride(), *K.stride(), *V.stride(), *O.stride(),
        BM=BM, BN=BN, BD=head_dim, PAD_D=max(16, triton.next_power_of_2(head_dim)), DOT_PRECISION=precision,
        num_warps=4,
    )
    return O


if __name__ == "__main__":
    import json

    torch.manual_seed(0)
    N, d = 2048, 64
    scale = 1.0 / d ** 0.5
    Q, K, V = (torch.randn(N, d, device="cuda") for _ in range(3))

    ref = torch.softmax(Q @ K.T * scale, dim=1) @ V
    err = (my_attention(Q, K, V, scale) - ref).abs().max().item()

    sdpa = lambda: torch.nn.functional.scaled_dot_product_attention(Q[None, None], K[None, None], V[None, None])
    for name, fn in [("triton", lambda: my_attention(Q, K, V, scale)), ("sdpa", sdpa)]:
        med, p10, p90 = do_bench(fn, quantiles=[0.5, 0.1, 0.9])
        print(json.dumps({"bench": "attention_fp32", "variant": name, "N": N, "d": d, "median_ms": med,
                          "p10_ms": p10, "p90_ms": p90, "max_abs_err": err if name == "triton" else None}))
