import torch

from kv_cache import BlockAllocator, ContiguousKVCache, PagedKVCache, SharedPagedKVCache, generate_cached
from model import TinyGPT
from pruning import mask_2_4, prune_mask
from quantization import dequantize_groupwise, pack_int4, quantize_groupwise, unpack_int4
from scheduler import memory_aware_batching, required_blocks


def test_groupwise_error_bound():
    w = torch.randn(64, 128)
    q, s = quantize_groupwise(w, bits=4, group_size=16)
    err = (dequantize_groupwise(q, s, 16) - w).abs().reshape(64, 8, 16)
    assert (err <= s.unsqueeze(-1) / 2 + 1e-6).all()  # at most half a step


def test_int4_pack_roundtrip():
    q = torch.randint(-8, 8, (4, 32), dtype=torch.int8)
    p = pack_int4(q)
    assert p.shape == (4, 16) and torch.equal(unpack_int4(p), q)


def test_pruning_masks():
    w = torch.randn(8, 16)
    assert (~prune_mask(w, 0.5)).sum(1).eq(8).all()
    assert mask_2_4(w).reshape(8, 4, 4).sum(-1).eq(2).all()


def test_paged_matches_contiguous():
    torch.manual_seed(0)
    k, v = torch.randn(2, 37, 8), torch.randn(2, 37, 8)  # (kv_heads, tokens, head_dim)
    cache = PagedKVCache(BlockAllocator(16), n_layers=1, n_kv_heads=2, head_dim=8, block_size=8)
    cache.add_sequence("a")
    start = cache.reserve("a", 37)
    cache.write("a", 0, start, k, v)
    k2, v2 = cache.gather("a", 0)
    assert torch.equal(k2, k) and torch.equal(v2, v)
    assert len(cache.block_tables["a"]) == 5


def test_copy_on_write():
    alloc = BlockAllocator(8)
    cache = SharedPagedKVCache(alloc, n_layers=1, n_kv_heads=1, head_dim=4, block_size=4)
    cache.add_sequence("p")
    cache.write("p", 0, cache.reserve("p", 6), torch.ones(1, 6, 4), torch.ones(1, 6, 4))
    cache.fork("p", "c")
    assert alloc.num_free() == 6  # child shares both blocks
    cache.write("c", 0, cache.reserve("c", 1), torch.zeros(1, 1, 4), torch.zeros(1, 1, 4))
    assert alloc.num_free() == 5  # last block was copied
    assert torch.equal(cache.gather("p", 0)[0], torch.ones(1, 6, 4))  # parent unchanged


def test_cached_generation_matches_uncached():
    torch.manual_seed(0)
    m = TinyGPT(30).eval()
    prompt = torch.randint(0, 30, (2, 8))
    idx = prompt
    with torch.no_grad():
        for _ in range(10):
            idx = torch.cat([idx, m(idx)[:, -1].argmax(-1, keepdim=True)], dim=1)
    assert torch.equal(generate_cached(m, prompt, 10, ContiguousKVCache()), idx)


def test_scheduler_respects_memory():
    reqs = [(0, 5, required_blocks(10, 5, 4)) for _ in range(6)]
    finish = memory_aware_batching(reqs, max_batch=8, num_blocks=8)
    assert all(f is not None for f in finish)
    assert max(finish) > 5  # pool only fits 2 requests at a time


def test_static_decode_matches_contiguous():
    from static_decode import StaticKVCache, decode_step

    torch.manual_seed(0)
    m = TinyGPT(30, d_model=64, n_layers=2, n_heads=8, n_kv_heads=2, max_len=64).eval()
    prompt = torch.randint(0, 30, (3, 10))
    with torch.no_grad():
        ref = ContiguousKVCache()
        nxt = m(prompt, ref)[:, -1:].argmax(-1)
        static = StaticKVCache(m, batch=3, max_len=32, device="cpu", dtype=torch.float32)
        static.load(ref)
        slots = torch.arange(32)
        for step in range(5):  # several steps, so the cache writes are checked too
            pos = 10 + step
            a = m(nxt, ref, pos_offset=pos)
            b = decode_step(m, nxt, static, torch.tensor([pos]), slots)
            assert torch.allclose(a, b, atol=1e-5)
            nxt = a[:, -1:].argmax(-1)
