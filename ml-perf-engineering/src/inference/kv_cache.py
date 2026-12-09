# contiguous KV cache, block allocator, paged KV cache, prefix sharing with copy-on-write
import torch

class ContiguousKVCache:
    def __init__(self):
        self.k, self.v = {}, {}  # layer -> (batch, kv_heads, tokens, head_dim)

    def update(self, layer, k, v):
        if layer in self.k:
            k = torch.cat([self.k[layer], k], dim=2)
            v = torch.cat([self.v[layer], v], dim=2)
        self.k[layer], self.v[layer] = k, v
        return k, v


@torch.no_grad()
def generate_cached(model, prompt, n_new, cache):
    out, pos = [prompt], prompt.shape[1]
    if n_new == 0:
        return prompt
    nxt = model(prompt, cache)[:, -1].argmax(-1, keepdim=True)
    out.append(nxt)
    for _ in range(n_new - 1):
        nxt = model(nxt, cache, pos_offset=pos)[:, -1].argmax(-1, keepdim=True)
        out.append(nxt)
        pos += 1
    return torch.cat(out, dim=1)


def op_breakdown(rows, wall_s):
    out = {"attention": 0.0, "matmul": 0.0, "other ops": 0.0}
    for name, seconds in rows:
        if "attention" in name:
            category = "attention"
        elif any(term in name for term in ("mm", "matmul", "linear")):
            category = "matmul"
        else:
            category = "other ops"
        out[category] += seconds
    out["unattributed wall"] = max(0.0, wall_s - sum(out.values()))
    return out


def kv_cache_bytes(n_layers, n_kv_heads, head_dim, seq_len, batch_size, bytes_per_elem=2):
    return 2 * n_layers * n_kv_heads * head_dim * seq_len * batch_size * bytes_per_elem


def max_concurrent_requests(gpu_bytes, weight_bytes, n_layers, n_kv_heads, head_dim, seq_len, bytes_per_elem=2):
    free = gpu_bytes - weight_bytes
    if free <= 0:
        return 0
    return int(free // kv_cache_bytes(n_layers, n_kv_heads, head_dim, seq_len, 1, bytes_per_elem))


class BlockAllocator:
    def __init__(self, num_blocks):
        self.num_blocks = num_blocks
        self.free_blocks = list(range(num_blocks))
        self.ref_counts = [0] * num_blocks

    def num_free(self):
        return len(self.free_blocks)

    def allocate(self):
        if not self.free_blocks:
            raise MemoryError("No free blocks")
        block_id = self.free_blocks.pop()
        self.ref_counts[block_id] = 1
        return block_id

    def share(self, block_id):
        if not 0 <= block_id < self.num_blocks or self.ref_counts[block_id] == 0:
            raise ValueError("Block is not in use")
        self.ref_counts[block_id] += 1

    def release(self, block_id):
        if not 0 <= block_id < self.num_blocks or self.ref_counts[block_id] == 0:
            raise ValueError("Block is not in use")
        self.ref_counts[block_id] -= 1
        if self.ref_counts[block_id] == 0:
            self.free_blocks.append(block_id)


class PagedKVCache:
    def __init__(self, allocator, n_layers, n_kv_heads, head_dim, block_size):
        self.allocator, self.block_size = allocator, block_size
        shape = (n_layers, allocator.num_blocks, n_kv_heads, block_size, head_dim)
        self.k_pool, self.v_pool = torch.zeros(shape), torch.zeros(shape)
        self.block_tables, self.seq_lens = {}, {}  # seq_id -> list of block ids, seq_id -> length

    def add_sequence(self, seq_id):
        if seq_id in self.block_tables:
            raise ValueError(f"sequence {seq_id!r} already exists")
        self.block_tables[seq_id], self.seq_lens[seq_id] = [], 0

    def reserve(self, seq_id, n_new):
        start = self.seq_lens[seq_id]
        new_len = start + n_new
        table = self.block_tables[seq_id]
        while len(table) * self.block_size < new_len:
            table.append(self.allocator.allocate())
        self.seq_lens[seq_id] = new_len
        return start

    def write(self, seq_id, layer, start, k, v):
        table = self.block_tables[seq_id]
        for t in range(k.shape[1]):
            page, slot = divmod(start + t, self.block_size)
            block = table[page]
            self.k_pool[layer, block, :, slot] = k[:, t]
            self.v_pool[layer, block, :, slot] = v[:, t]

    def gather(self, seq_id, layer):
        indices = torch.tensor(self.block_tables[seq_id], dtype=torch.long)
        length = self.seq_lens[seq_id]
        def read(pool):
            blocks = pool[layer, indices].transpose(0, 1)
            return blocks.flatten(1, 2)[:, :length]
        return read(self.k_pool), read(self.v_pool)

    def free_sequence(self, seq_id):
        for block in self.block_tables.pop(seq_id):
            self.allocator.release(block)
        del self.seq_lens[seq_id]


class SharedPagedKVCache(PagedKVCache):
    def fork(self, parent_id, child_id):
        if child_id in self.block_tables:
            raise ValueError(f"sequence {child_id!r} already exists")
        table = self.block_tables[parent_id].copy()
        for block in table:
            self.allocator.share(block)
        self.block_tables[child_id] = table
        self.seq_lens[child_id] = self.seq_lens[parent_id]

    def reserve(self, seq_id, n_new):
        start, table = self.seq_lens[seq_id], self.block_tables[seq_id]
        if n_new > 0 and start % self.block_size and self.allocator.ref_counts[table[-1]] > 1:
            old = table[-1]
            new = self.allocator.allocate()
            self.k_pool[:, new] = self.k_pool[:, old]
            self.v_pool[:, new] = self.v_pool[:, old]
            table[-1] = new
            self.allocator.release(old)
        return PagedKVCache.reserve(self, seq_id, n_new)
