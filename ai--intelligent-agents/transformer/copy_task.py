"""Each batch has one sequence length, so no padding is needed."""

import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

BOS, EOS, VOCAB, WIDTH, HEADS = 0, 1, 26, 64, 4


def attention(q, k, v, causal=False):
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    if causal:
        scores = scores.masked_fill(
            torch.ones_like(scores, dtype=torch.bool).triu(1), -torch.inf
        )
    return scores.softmax(-1) @ v


class Heads(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.ModuleList(nn.Linear(WIDTH, WIDTH) for _ in range(3))
        self.out = nn.Linear(WIDTH, WIDTH)

    def forward(self, x, memory, causal=False):
        b, t, d = x.shape
        q, k, v = [
            layer(z).reshape(b, -1, HEADS, d // HEADS).transpose(1, 2)
            for layer, z in zip(self.proj, (x, memory, memory))
        ]
        return self.out(attention(q, k, v, causal).transpose(1, 2).reshape(b, t, d))


def mlp():
    return nn.Sequential(nn.Linear(WIDTH, 128), nn.ReLU(), nn.Linear(128, WIDTH))


class Copier(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(VOCAB, WIDTH)
        phase = torch.arange(64)[:, None] * 10000 ** (
            -torch.arange(0, WIDTH, 2) / WIDTH
        )
        self.register_buffer(
            "pos", torch.stack((phase.sin(), phase.cos()), -1).flatten(1)
        )
        self.enc, self.dec, self.cross = Heads(), Heads(), Heads()
        self.norm = nn.ModuleList(nn.LayerNorm(WIDTH) for _ in range(5))
        self.ff, self.ff2 = mlp(), mlp()
        self.readout = nn.Linear(WIDTH, VOCAB)

    def embed(self, ids):
        return self.tokens(ids) + self.pos[: ids.size(1)]

    def encode(self, ids):
        x = self.embed(ids)
        x = self.norm[0](x + self.enc(x, x))
        return self.norm[1](x + self.ff(x))

    def decode(self, ids, memory):
        y = self.embed(ids)
        y = self.norm[2](y + self.dec(y, y, True))
        y = self.norm[3](y + self.cross(y, memory))
        return self.readout(self.norm[4](y + self.ff2(y)))


def batch(n, length, rng):
    tokens = torch.randint(2, VOCAB, (n, length), generator=rng)
    return F.pad(tokens, (1, 1), value=BOS).index_fill_(
        1, torch.tensor([length + 1]), EOS
    )


@torch.no_grad()
def evaluate(model, length):
    x = batch(512, length, torch.Generator().manual_seed(9000 + length))
    memory = model.encode(x)
    target = x[:, 1:]
    teacher = model.decode(x[:, :-1], memory).argmax(-1)
    out = x[:, :1]
    for _ in range(length + 1):
        new = model.decode(out, memory)[:, -1].argmax(-1)
        out = torch.cat([out, new[:, None]], 1)
    # Count every position after EOS as a miss.
    pred = out[:, 1:]
    alive = F.pad((pred[:, :-1] != EOS).long().cumprod(1), (1, 0), value=1).bool()
    hit = (pred == target) & alive
    return dict(
        length=length,
        n=len(x),
        teacher_hits=int((teacher == target).sum()),
        greedy_hits=int(hit.sum()),
        tokens=target.numel(),
        exact=int(hit.all(1).sum()),
        position_hits=hit.sum(0).tolist(),
    )


def train(seed, longest):
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    model = Copier()
    rng = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=0.002)
    losses = []
    for step in range(1500):
        length = int(torch.randint(4, longest + 1, (), generator=rng))
        src = batch(64, length, rng)
        logits = model.decode(src[:, :-1], model.encode(src))
        loss = F.cross_entropy(logits.flatten(0, 1), src[:, 1:].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % 100 == 0:
            losses.append([step + 1, length, loss.item()])
            print(losses[-1], flush=True)
    model.eval()
    rows = [evaluate(model, n) for n in (4, 8, 10, 11, 12, 16, 20)]
    return dict(seed=seed, longest=longest, loss=losses, rows=rows)


def main():
    runs = []
    for seed, longest in [(4701, 10), (4702, 10), (4703, 10), (4701, 12)]:
        print("Training", seed, longest, flush=True)
        runs.append(train(seed, longest))
    Path("results/copy.json").write_text(json.dumps(runs, indent=2) + "\n")


if __name__ == "__main__":
    main()
