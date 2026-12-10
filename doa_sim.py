"""Array signal simulator + classical DoA baselines (MUSIC, Capon) + Cramer-Rao bound.

Receive array of the radar used in the Thales project: 77 GHz, 16 channels arranged
in two rows of 8 elements. Azimuth only (elevation = 0): both rows then see identical
phases, so there are only 8 distinct positions along x. The element spacing is ASSUMED
to be half a wavelength (the real spacing is not modelled).

Steering vector (x in wavelengths): a(theta) = exp(-j*2*pi*x*sin(theta)).
"""
import argparse
import numpy as np

N = 16                      # number of receive channels (2 rows x 8 elements)
DX = 0.5                    # assumed element spacing along x, in wavelengths
GRID = np.deg2rad(np.arange(-90, 90.001, 0.01))

# x positions in wavelengths: channels 0-7 (row 1) and 8-15 (row 2) share the same x
X = ((np.arange(N) % 8) * DX)[:, None]


def steering(theta):
    """theta in radians, scalar or array -> (N, len(theta))."""
    theta = np.atleast_1d(theta)[None, :]
    return np.exp(-2j * np.pi * X * np.sin(theta))


def d_steering(theta):
    """Derivative of the steering vector with respect to theta (radians)."""
    theta = np.atleast_1d(theta)
    return steering(theta) * (-2j * np.pi * X * np.cos(theta)[None, :])


A_GRID = steering(GRID)


def hpbw_deg():
    """Approximate half-power beamwidth at broadside: 0.886 / (n_x * dx) radians."""
    return np.rad2deg(0.886 / (len(np.unique(X)) * DX))


def snapshots(thetas_deg, powers_db, K, rng, noise_power=1.0):
    """x(t) = sum_k s_k(t) a(theta_k) + n(t); sources are complex Gaussian
    (a noise jammer is noise-like, and so is a fluctuating target)."""
    th = np.deg2rad(np.asarray(thetas_deg, float))
    A = steering(th)
    p = noise_power * 10 ** (np.asarray(powers_db, float) / 10)
    S = np.sqrt(p / 2)[:, None] * (rng.standard_normal((len(th), K))
                                   + 1j * rng.standard_normal((len(th), K)))
    W = np.sqrt(noise_power / 2) * (rng.standard_normal((N, K))
                                    + 1j * rng.standard_normal((N, K)))
    return A @ S + W


def covariance(X_snap):
    return X_snap @ X_snap.conj().T / X_snap.shape[1]


def music_spectrum(R, n_src):
    w, E = np.linalg.eigh(R)            # ascending eigenvalues
    En = E[:, : N - n_src]
    return 1.0 / np.sum(np.abs(En.conj().T @ A_GRID) ** 2, axis=0)


def capon_spectrum(R, loading=1e-3):
    Rl = R + loading * np.trace(R).real / N * np.eye(N)
    Ri = np.linalg.inv(Rl)
    return 1.0 / np.real(np.sum(A_GRID.conj() * (Ri @ A_GRID), axis=0))


def top_peaks(spec, n_peaks):
    """Angles (deg) of the n largest local maxima; None if not enough peaks."""
    loc = np.where((spec[1:-1] > spec[:-2]) & (spec[1:-1] > spec[2:]))[0] + 1
    if len(loc) < n_peaks:
        return None
    best = loc[np.argsort(spec[loc])[::-1][:n_peaks]]
    return np.sort(np.rad2deg(GRID[best]))


def crb_deg(thetas_deg, powers_db, K, noise_power=1.0):
    """Stochastic (unconditional) CRB on the DoAs, in degrees (std dev)."""
    th = np.deg2rad(np.asarray(thetas_deg, float))
    A, D = steering(th), d_steering(th)
    P = np.diag(noise_power * 10 ** (np.asarray(powers_db, float) / 10))
    R = A @ P @ A.conj().T + noise_power * np.eye(N)
    Pi = np.eye(N) - A @ np.linalg.pinv(A)
    H = D.conj().T @ Pi @ D
    M = P @ A.conj().T @ np.linalg.inv(R) @ A @ P
    C = noise_power / (2 * K) * np.linalg.inv(np.real(H * M.T))
    return np.rad2deg(np.sqrt(np.diag(C)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sep", type=float, default=4.5,
                   help="target-jammer separation in degrees (Thales campaign: ~4.5)")
    a = p.parse_args()

    rng = np.random.default_rng(0)
    pw = [20.0, 31.0]                        # target 20 dB, jammer 31 dB SNR
    SEP = a.sep
    print("Array 2x8 | half-power beamwidth ~ %.1f deg | separation here: %.1f deg"
          % (hpbw_deg(), SEP))
    T = 200
    for K in [10, 30, 100, 300, 1000]:
        err = {"MUSIC": [], "Capon": []}
        fail = {"MUSIC": 0, "Capon": 0}
        crb2 = []
        for _ in range(T):
            t1 = rng.uniform(-1, 1)          # off-grid true angles
            th = [t1, t1 + SEP + rng.uniform(-0.3, 0.3)]
            crb2.append(np.mean(crb_deg(th, pw, K) ** 2))
            R = covariance(snapshots(th, pw, K, rng))
            for name, spec in (("MUSIC", music_spectrum(R, 2)),
                               ("Capon", capon_spectrum(R))):
                pk = top_peaks(spec, 2)
                if pk is None:
                    fail[name] += 1
                else:
                    err[name].append(pk - np.array(th))
        out = []
        for name in err:
            e = np.array(err[name])
            out.append("%s rmse=%.3f (unresolved %d%%)"
                       % (name, np.sqrt(np.mean(e ** 2)), 100 * fail[name] // T))
        print("K=%4d | CRB=%.3f deg | %s" % (K, np.sqrt(np.mean(crb2)), " | ".join(out)))
