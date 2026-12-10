"""Train an MLP to estimate the two DoAs from the sample covariance matrix,
then compare it with MUSIC and Capon on the same test set.

Run after:  python make_dataset.py
Usage:      python train.py --epochs 40
"""
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from doa_sim import N
from make_dataset import data_file, model_file
from metrics import classical_estimates, table

ANGLE_SCALE = 30.0      # angles (deg) are divided by this so targets are in ~[-1, 1]


def features(R):
    """Covariance -> real vector. Normalised so the mean diagonal power is 1
    (removes the absolute power scale), real and imaginary parts concatenated."""
    Rn = R / (np.trace(R, axis1=1, axis2=2).real[:, None, None] / N)
    return np.concatenate([Rn.real.reshape(len(R), -1),
                           Rn.imag.reshape(len(R), -1)], axis=1).astype(np.float32)


class MLP(nn.Module):
    def __init__(self, d_in=2 * N * N):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 1024), nn.ReLU(),
            nn.Linear(1024, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, 2),
        )

    def forward(self, x):
        return self.net(x)


def load(name):
    d = np.load(data_file(name))
    return features(d["R"]), (d["theta"] / ANGLE_SCALE).astype(np.float32), d


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    torch.manual_seed(a.seed)

    Xtr, ytr, _ = load("train")
    Xva, yva, _ = load("val")
    Xte, yte, dte = load("test")
    # standardise features with the TRAIN statistics only
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xva, Xte = [(x - mu) / sd for x in (Xtr, Xva, Xte)]

    Xtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    Xva_t, yva_t = torch.from_numpy(Xva), torch.from_numpy(yva)

    model = MLP()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)

    def loss_fn(pred, y):
        # Huber loss in degrees: robust to the few very hard samples
        return F.smooth_l1_loss(pred * ANGLE_SCALE, y * ANGLE_SCALE, beta=1.0)

    best, best_state = 1e9, None
    n = len(Xtr_t)
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, a.batch):
            idx = perm[i:i + a.batch]
            opt.zero_grad()
            loss = loss_fn(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(Xva_t), yva_t).item()
        if val < best:
            best, best_state = val, {k: v.clone() for k, v in model.state_dict().items()}
        print("epoch %2d  val loss %.4f deg" % (ep + 1, val))

    model.load_state_dict(best_state)       # keep the best epoch on VALIDATION
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(Xte)).numpy() * ANGLE_SCALE

    true = dte["theta"]
    meta = dte["meta"]
    est = {"MLP": pred,
           "MUSIC": classical_estimates(dte["R"], "MUSIC"),
           "Capon": classical_estimates(dte["R"], "Capon")}
    print("\nTest set (%d scenarios). Failure = error > 1 deg on either source.\n" % len(true))
    table(est, true, meta)
    torch.save({"model": model.state_dict(), "mu": mu, "sd": sd}, model_file())


if __name__ == "__main__":
    main()
