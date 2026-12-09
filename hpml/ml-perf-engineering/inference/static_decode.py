# decode step with fixed shapes so it can be captured in a CUDA graph
# - KV cache is preallocated to max_len, new keys/values are written with index_copy_
# - the position is a tensor on the GPU, not a python int, so nothing changes between steps
# - attention always runs over max_len slots, slots after the current position are masked
import torch
import torch.nn.functional as F


class StaticKVCache:
    def __init__(self, model, batch, max_len, device, dtype):
        shape = (batch, model.n_kv_heads, max_len, model.head_dim)
        self.k = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(model.n_layers)]
        self.v = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(model.n_layers)]
        self.max_len = max_len

    def load(self, cache):
        # copy a prefilled ContiguousKVCache into the first slots
        for i in range(len(self.k)):
            n = cache.k[i].shape[2]
            self.k[i][:, :, :n].copy_(cache.k[i])
            self.v[i][:, :, :n].copy_(cache.v[i])


def decode_step(model, tokens, cache, pos, slots):
    """tokens (B, 1), pos (1,) long tensor, slots = arange(max_len) on the same device."""
    B = tokens.shape[0]
    x = model.tok_emb(tokens) + model.pos_emb(pos)
    mask = (slots <= pos).view(1, 1, 1, -1)
    for i, blk in enumerate(model.blocks):
        a = blk.attn
        h = blk.ln1(x)
        q = a.q_proj(h).view(B, a.n_heads, a.head_dim)
        k = a.k_proj(h).view(B, a.n_kv_heads, 1, a.head_dim)
        v = a.v_proj(h).view(B, a.n_kv_heads, 1, a.head_dim)
        cache.k[i].index_copy_(2, pos, k)
        cache.v[i].index_copy_(2, pos, v)
        # GQA without copying the cache: the query heads that share a KV head are stacked
        # as if they were query positions, (B, kv_heads, heads per group, head_dim)
        rep = a.n_heads // a.n_kv_heads
        q = q.view(B, a.n_kv_heads, rep, a.head_dim)
        out = F.scaled_dot_product_attention(q, cache.k[i], cache.v[i], attn_mask=mask)
        x = x + a.o_proj(out.reshape(B, 1, -1))
        x = x + blk.fc2(F.gelu(blk.fc1(blk.ln2(x))))
    return model.head(model.ln_f(x))


class GraphedDecode:
    """Captures decode_step once; each call copies the inputs in and replays the graph."""

    def __init__(self, model, cache, batch):
        device = cache.k[0].device
        self.tokens = torch.zeros(batch, 1, dtype=torch.long, device=device)
        self.pos = torch.full((1,), cache.max_len - 1, dtype=torch.long, device=device)
        self.slots = torch.arange(cache.max_len, device=device)
        # warm up on a side stream (required before capture). It writes to the last slot,
        # which is masked until decoding reaches it, and then overwritten first.
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(3):
                decode_step(model, self.tokens, cache, self.pos, self.slots)
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph), torch.no_grad():
            self.logits = decode_step(model, self.tokens, cache, self.pos, self.slots)

    def __call__(self, tokens, pos):
        self.tokens.copy_(tokens)
        self.pos.fill_(pos)
        self.graph.replay()
        return self.logits
