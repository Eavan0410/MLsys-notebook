# DistilBERT fine-tuning on IMDB: training step, timing, profiling, AMP, optimizer memory
import time

import torch
import torch._dynamo as dynamo
from torch.profiler import record_function
from torch.utils.data import DataLoader, Dataset


def tokenize_function(text, tokenizer, max_len=256):
    return tokenizer(text, truncation=True, max_length=max_len)["input_ids"]


class IMDBDataset(Dataset):
    def __init__(self, rows, tokenizer, max_len=256):
        self.rows, self.tokenizer, self.max_len = rows, tokenizer, max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return {"input_ids": tokenize_function(r["text"], self.tokenizer, self.max_len), "label": r["label"]}


def make_collate_fn(tokenizer):
    pad_id = tokenizer.pad_token_id

    def collate_fn(batch):
        # dynamic padding: pad to the longest review in this batch
        T = max(len(ex["input_ids"]) for ex in batch)
        input_ids, attention_mask = [], []
        for ex in batch:
            ids = ex["input_ids"]
            n_pad = T - len(ids)
            input_ids.append(ids + [pad_id] * n_pad)
            attention_mask.append([1] * len(ids) + [0] * n_pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor([ex["label"] for ex in batch], dtype=torch.long),
        }

    return collate_fn


def train_one_step(model, batch, optimizer, device):
    optimizer.zero_grad(set_to_none=True)
    batch = {k: v.to(device) for k, v in batch.items()}
    loss = model(**batch).loss
    loss.backward()
    optimizer.step()
    return loss.item()  # .item() also waits for the GPU


def time_training_step(model, batch, optimizer, device):
    # per-phase time; sync before every timestamp so GPU work is counted in the right phase
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    sync()
    t0 = time.perf_counter()
    batch = {k: v.to(device) for k, v in batch.items()}
    sync()
    t1 = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    loss = model(**batch).loss
    sync()
    t2 = time.perf_counter()
    loss.backward()
    sync()
    t3 = time.perf_counter()
    optimizer.step()
    sync()
    t4 = time.perf_counter()
    return {"data": t1 - t0, "forward": t2 - t1, "backward": t3 - t2, "optimizer": t4 - t3, "total": t4 - t0}


def loader(rows, tokenizer, batch_size=32, num_workers=2, pin_memory=True):
    return DataLoader(IMDBDataset(rows, tokenizer), batch_size=batch_size, shuffle=True,
                      collate_fn=make_collate_fn(tokenizer), num_workers=num_workers, pin_memory=pin_memory)


def profiler_schedule(wait=1, warmup=1, active=3, repeat=1):
    return torch.profiler.schedule(wait=wait, warmup=warmup, active=active, repeat=repeat)


def profiled_step(model, batch, optimizer, device):
    optimizer.zero_grad(set_to_none=True)
    with record_function("data"):
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    with record_function("forward"):
        loss = model(**batch).loss
    with record_function("backward"):
        loss.backward()
    with record_function("optimizer"):
        optimizer.step()
    return loss.item()


def mixed_precision_step(model, batch, optimizer, device, scaler=None):
    optimizer.zero_grad(set_to_none=True)
    batch = {k: v.to(device) for k, v in batch.items()}
    if device.type == "cuda":
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            loss = model(**batch).loss
        if scaler is not None:
            scaler.scale(loss).backward()  # scaled so small fp16 grads don't underflow
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
    else:
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            loss = model(**batch).loss
        loss.backward()
        optimizer.step()
    return loss.item()


def compile_break_even(eager_step_s, compiled_step_s, compile_s):
    # number of steps after which torch.compile has paid for its compile time
    saved = eager_step_s - compiled_step_s
    return float("inf") if saved <= 0 else compile_s / saved


def optimizer_state_bytes(num_params, name, momentum=0.0, bytes_per_elem=4):
    name = name.lower()
    if name == "sgd":
        n_buffers = 1 if momentum > 0 else 0
    elif name in ("adam", "adamw"):
        n_buffers = 2  # exp_avg and exp_avg_sq
    else:
        raise ValueError(f"unknown optimizer: {name}")
    return n_buffers * num_params * bytes_per_elem


# graph break example: a python `if` on a tensor value breaks the graph, torch.where does not
def fn_with_break(x):
    if x.sum() > 0:
        return torch.relu(x) * 2
    return x - 1


def fn_fixed(x):
    return torch.where(x.sum() > 0, torch.relu(x) * 2, x - 1)


def count_graph_breaks(fn, x):
    dynamo.reset()
    return dynamo.explain(fn)(x).graph_break_count
