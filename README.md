# DoA jammer localization

Direction-of-arrival (DoA) estimation of a jammer located close to a target, with a 16-element array at 77 GHz.

**Status: work in progress.** A learning-based estimator is under development.

## Motivation

This project extends an industry project carried out at IMT Atlantique for Thales (spatial adaptive anti-jamming on a 77 GHz automotive imaging radar). In that campaign, a noise jammer located about 4.5° from the target, i.e. closer than the array beamwidth (~6.3° for 16 elements), was localized with Capon and MUSIC and then nulled with an LCMV beamformer.

The question explored here: **in which conditions do classical DoA methods break down, and can a learned estimator do better?**

## Setup

- 16-element uniform linear array, half-wavelength spacing
- Two complex Gaussian sources (target and jammer) plus white noise
- Steering vector: `a(θ) = exp(-jπ n sin θ)`, `n = 0..15`
- Baselines: MUSIC (number of sources known), Capon (with diagonal loading)
- Reference: stochastic Cramér-Rao bound (CRB) on both DoAs

## Usage

```
pip install numpy scipy matplotlib
python doa_sim.py
```

## First results

Target SNR 20 dB, jammer SNR 31 dB, 200 Monte Carlo trials per row. Error is the RMSE on the two DoAs, in degrees.

**Separation 2°**

| Snapshots K | CRB | MUSIC | Capon |
|---|---|---|---|
| 10 | 0.072 | 3.694 | 22.218 |
| 30 | 0.042 | 0.061 | 18.026 |
| 100 | 0.023 | 0.024 | 9.183 |
| 300 | 0.013 | 0.014 | 5.913 |
| 1000 | 0.007 | 0.007 | 4.732 |

**Observations**

- MUSIC follows the CRB from K = 30 onwards.
- With very few snapshots (K = 10, for 16 antennas), MUSIC fails: the sample covariance is poorly estimated. This is a regime where a learned estimator may help.
- At 2° separation, Capon no longer resolves the two sources (the two peaks merge, since the separation is smaller than the beamwidth); its error does not decrease with K.
- At 4.5° separation, Capon retains a small bias (about 0.005° at K = 1000) due to its finite resolution and to diagonal loading, while MUSIC stays close to the CRB.

## Limitations

- Simulated data only. Robustness to hardware imperfections (calibration errors, mutual coupling, multipath) is not yet assessed.
- MUSIC is given the true number of sources.
- The current "unresolved" metric only counts missing peaks, not wrong ones; it will be replaced by a failure rate (error > 1°).

## Next steps

- Failure-rate metric and error versus SNR curves
- Neural network estimator (MLP on the sample covariance matrix), compared to MUSIC, Capon and the CRB
- Tests under low SNR, few snapshots, closer sources, and calibration errors
