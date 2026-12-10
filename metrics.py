"""Evaluation: failure rate (error > 1 deg on either source) and RMSE on successes."""
import numpy as np
import doa_sim
from doa_sim import music_spectrum, capon_spectrum, top_peaks

FAIL_DEG = 1.0


def esprit_doa(R, n_src=2):
    """ESPRIT for a lambda/2 ULA with a(theta) = exp(-j*pi*n*sin(theta)).
    No angle grid and no peak search: uses the shift invariance of the signal subspace.
    Only valid for the "ula16" geometry (a regular line of 16 elements)."""
    if doa_sim.GEOMETRY != "ula16":
        raise NotImplementedError("ESPRIT is only implemented for the 'ula16' geometry")
    _, E = np.linalg.eigh(R)
    Es = E[:, -n_src:]
    Phi = np.linalg.pinv(Es[:-1]) @ Es[1:]
    s = np.clip((-np.angle(np.linalg.eigvals(Phi)) / np.pi).real, -1, 1)
    return np.sort(np.rad2deg(np.arcsin(s)))


def classical_estimates(R, method):
    """Run MUSIC, Capon or ESPRIT on each covariance matrix.
    NaN if a spectral method finds fewer than 2 peaks."""
    out = np.full((len(R), 2), np.nan)
    for i, Ri in enumerate(R.astype(np.complex128)):
        if method == "ESPRIT":
            out[i] = esprit_doa(Ri)
            continue
        spec = music_spectrum(Ri, 2) if method == "MUSIC" else capon_spectrum(Ri)
        pk = top_peaks(spec, 2)
        if pk is not None:
            out[i] = pk
    return out


def summarize(est, true):
    """Return (failure rate, RMSE on successful trials) for sorted estimates."""
    est = np.sort(est, axis=1)                       # NaN sorts last, still NaN
    err = est - true
    failed = np.isnan(err).any(axis=1) | (np.abs(err) > FAIL_DEG).any(axis=1)
    ok = ~failed
    rmse = np.sqrt(np.mean(err[ok] ** 2)) if ok.any() else float("nan")
    return failed.mean(), rmse


def table(estimates, true, meta):
    """Print failure rate / RMSE per method, overall and by K and separation."""
    groups = [("all", np.ones(len(true), bool))]
    for K in sorted(set(meta[:, 0].astype(int))):
        groups.append(("K=%d" % K, meta[:, 0] == K))
    for lo, hi in [(1, 2.5), (2.5, 5), (5, 8.01)]:
        groups.append(("sep %.1f-%.1f" % (lo, hi), (meta[:, 1] >= lo) & (meta[:, 1] < hi)))
    groups.append(("weak src < 8 dB", meta[:, 2] < 8))
    names = list(estimates)
    print("%-18s" % "group" + "".join("%-26s" % n for n in names))
    for g, mask in groups:
        row = "%-18s" % g
        for n in names:
            f, r = summarize(estimates[n][mask], true[mask])
            row += "fail %5.1f%% rmse %6.3f  " % (100 * f, r)
        print(row)
