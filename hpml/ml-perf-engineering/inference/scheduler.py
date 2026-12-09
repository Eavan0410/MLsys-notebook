# memory-aware continuous batching simulation
from collections import deque

def required_blocks(prompt_len, n_tokens, block_size):
    peak_tokens = prompt_len + n_tokens - 1
    return (peak_tokens + block_size - 1) // block_size


def memory_aware_batching(requests, max_batch, num_blocks):
    if any(blocks > num_blocks for _, _, blocks in requests):
        raise ValueError("a request needs more blocks than the entire pool")
    if not requests:
        return []

    waiting = deque(sorted(range(len(requests)), key=lambda i: (requests[i][0], i)))
    remaining = {}  # request index -> output tokens still to generate
    finish = [None] * len(requests)
    free_blocks = num_blocks
    step_bound = max(arrival for arrival, _, _ in requests) + sum(n for _, n, _ in requests)

    for t in range(step_bound):
        while waiting and len(remaining) < max_batch:
            i = waiting[0]
            arrival, n_tokens, blocks = requests[i]
            if arrival > t or blocks > free_blocks:
                break
            waiting.popleft()
            remaining[i] = n_tokens
            free_blocks -= blocks
        for i in list(remaining):
            remaining[i] -= 1
            if remaining[i] == 0:
                finish[i] = t + 1
                del remaining[i]
                free_blocks += requests[i][2]
        if not waiting and not remaining:
            return finish

    raise RuntimeError("scheduler did not complete within the step bound")
