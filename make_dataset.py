"""Generate a DoA dataset: sample covariance matrices + true angles.

Each sample: a random scenario (target + jammer) seen with K snapshots.
We store the sample covariance matrix R (what MUSIC/Capon and the network see),
the two true angles (sorted), and metadata for stratified evaluation.

    python make_dataset.py
"""
import argparse
import os
import numpy as np
from doa_sim import snapshots, covariance, N

K_CHOICES = [10, 30, 100, 300]


def data_file(name):
    return "data/2x8_%s.npz" % name


def model_file():
    return "mlp_doa_2x8.pt"


def make(n, seed, angle_range=(-20, 20), sep_range=(1, 8)):
    rng = np.random.default_rng(seed)
    R = np.zeros((n, N, N), dtype=np.complex64)
    theta = np.zeros((n, 2), dtype=np.float32)
    meta = np.zeros((n, 4), dtype=np.float32)     # K, separation, snr_low, snr_high
    for i in range(n):
        K = int(rng.choice(K_CHOICES))
        t1 = rng.uniform(*angle_range)
        sep = rng.uniform(*sep_range)              # degrees
        snr = rng.uniform([0, 10], [25, 35])       # source powers in dB over noise
        if rng.random() < 0.5:
            snr = snr[::-1]                        # which source is stronger: random
        X = snapshots([t1, t1 + sep], snr, K, rng)
        R[i] = covariance(X)
        theta[i] = [t1, t1 + sep]
        meta[i] = [K, sep, snr.min(), snr.max()]
    return R, theta, meta


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n_train", type=int, default=60000)
    p.add_argument("--n_val", type=int, default=5000)
    p.add_argument("--n_test", type=int, default=3000)
    a = p.parse_args()
    os.makedirs("data", exist_ok=True)
    for name, n, seed in [("train", a.n_train, 0), ("val", a.n_val, 1),
                          ("test", a.n_test, 2)]:
        R, th, meta = make(n, seed)
        path = data_file(name)
        np.savez_compressed(path, R=R, theta=th, meta=meta)
        print("saved", path, R.shape)
