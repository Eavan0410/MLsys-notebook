import json
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn


def load(path):
    rows = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.uint8)
    assert rows.shape[1] == 785
    return torch.tensor(rows[:, 1:]).float().reshape(-1, 1, 28, 28) / 255, rows[:, 0]


def classifier(kind, classes):
    if kind == "MLP":
        return nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, classes),
        )
    return nn.Sequential(
        nn.Conv2d(1, 32, 3),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(1600, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, classes),
    )


@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.cat([model(batch).argmax(1) for batch in x.split(256)])


def main():
    torch.set_num_threads(4)
    folder = Path(os.getenv("COURSE") or Path(__file__).resolve().parents[1] / "data") / "hw/coding hw/C3"
    x, a = load(folder / "train.csv")
    test, b = load(folder / "test.csv")
    labels = sorted(map(int, np.unique(a)))
    y, truth = [torch.tensor([labels.index(int(i)) for i in data]) for data in (a, b)]
    k = len(labels)

    def hashes(images):
        return {hashlib.sha256(row.tobytes()).digest() for row in images.numpy()}

    overlap = len(hashes(x) & hashes(test))
    result = dict(
        shared_images=overlap, labels=labels, train=len(x), test=len(b), models={}
    )
    for kind in ("MLP", "CNN"):
        torch.manual_seed(4701)
        order = torch.Generator().manual_seed(4701)
        model = classifier(kind, k)
        opt = torch.optim.Adam(model.parameters(), lr=0.001)
        curve = []
        checkpoints = []
        for epoch in range(24):
            model.train()
            correct = 0
            for ids in torch.randperm(len(y), generator=order).split(128):
                logits = model(x[ids])
                loss = nn.functional.cross_entropy(logits, y[ids])
                opt.zero_grad()
                loss.backward()
                opt.step()
                correct += int((logits.argmax(1) == y[ids]).sum())
            curve.append(correct / len(y))
            print(kind, epoch + 1, curve[-1], flush=True)
            if epoch + 1 in (8, 24):
                checkpoints.append(
                    dict(
                        epoch=epoch + 1,
                        train_correct=int((predict(model, x) == y).sum()),
                        test_correct=int((predict(model, test) == truth).sum()),
                    )
                )
        pred = predict(model, test)
        matrix = torch.bincount(k * truth + pred, minlength=k * k).reshape(k, k)
        row = dict(
            parameters=sum(p.numel() for p in model.parameters()),
            online_train=curve,
            checkpoints=checkpoints,
            final_train=float((predict(model, x) == y).float().mean()),
            test_correct=int(matrix.trace()),
            confusion=matrix.tolist(),
        )
        result["models"][kind] = row
    Path("results/vision.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
