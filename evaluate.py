"""Evaluate the trained MLP on a NEW simulated test set.

Examples
    # same distribution as training, different random draw
    python evaluate.py --seed 3

    # outside the training ranges (harder): wider angles, closer and wider separations
    python evaluate.py --seed 4 --angle_range -45 45 --sep_range 0.5 12
"""
import argparse
import numpy as np
from make_dataset import make, model_file
from metrics import classical_estimates, table


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--n", type=int, default=3000)
    p.add_argument("--angle_range", type=float, nargs=2, default=[-20, 20])
    p.add_argument("--sep_range", type=float, nargs=2, default=[1, 8])
    p.add_argument("--model", default=None)
    a = p.parse_args()

    import torch
    from train import MLP, features, ANGLE_SCALE

    R, theta, meta = make(a.n, a.seed, a.angle_range, a.sep_range)
    # the checkpoint is your own file (it stores numpy arrays), so weights_only=False
    ck = torch.load(a.model or model_file(), weights_only=False)
    model = MLP()
    model.load_state_dict(ck["model"])
    model.eval()
    X = (features(R) - ck["mu"]) / ck["sd"]
    with torch.no_grad():
        pred = model(torch.from_numpy(X.astype(np.float32))).numpy() * ANGLE_SCALE

    est = {"MLP": pred,
           "MUSIC": classical_estimates(R, "MUSIC"),
           "Capon": classical_estimates(R, "Capon")}
    print("New test set: seed=%d, n=%d, angle_range=%s, sep_range=%s\n"
          % (a.seed, a.n, a.angle_range, a.sep_range))
    table(est, theta, meta)


if __name__ == "__main__":
    main()
