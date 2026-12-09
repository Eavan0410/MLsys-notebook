# magnitude / Wanda pruning masks and 2:4 sparsity
import torch

def prune_mask(w, sparsity, act_norm=None):
    k = int(sparsity * w.shape[1])  # weights to remove in each row
    score = w.abs() if act_norm is None else w.abs() * act_norm
    mask = torch.ones_like(w, dtype=torch.bool)
    if k > 0:
        idx = score.topk(k, dim=1, largest=False).indices
        mask.scatter_(1, idx, False)
    return mask


def mask_2_4(w):
    out_f, in_f = w.shape
    g = w.abs().reshape(out_f, in_f // 4, 4)  # groups of 4 consecutive weights
    idx = g.topk(2, dim=-1).indices
    mask = torch.zeros_like(g, dtype=torch.bool)
    mask.scatter_(-1, idx, True)
    return mask.reshape(out_f, in_f)
