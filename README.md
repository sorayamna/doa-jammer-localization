# DoA jammer localization

Direction-of-arrival (DoA) estimation of a jammer located close to a target, with the receive array geometry of a 77 GHz automotive imaging radar (two rows of 8 elements). MUSIC and Capon are benchmarked against the Cramér-Rao bound and against a small neural estimator, all on simulated data.

## Motivation

This project extends an industry project carried out at IMT Atlantique for Thales (team of 7 students; spatial adaptive anti-jamming on a 77 GHz radar). In that campaign, a noise jammer located about 4.5° from the target was localized with MUSIC and Capon and then nulled with an LCMV beamformer.

The question explored here: **in which conditions do MUSIC and Capon break down, and can a learned estimator reduce their failures?**

All data in this repository is simulated. No Thales data is included.

## Setup

- 16 receive channels in two rows of 8 elements, azimuth only (elevation = 0). Both rows then see identical phases, so there are 8 distinct positions along the azimuth axis and a half-power beamwidth of about 12.7°. The target-jammer separation of the Thales campaign (4.5°) is about a third of it.
- **Assumption:** element spacing of half a wavelength. The real spacing of the radar is not modelled, so absolute numbers do not transfer to that radar.
- Two complex Gaussian sources (target and jammer) plus white noise; K snapshots.
- Steering vector: `a(θ) = exp(-j·2π·x·sin θ)`, with `x` the element position in wavelengths.
- Baselines: MUSIC (number of sources known) and Capon (with diagonal loading).
- Reference: stochastic Cramér-Rao bound (CRB) on both DoAs.

## Files

| File | Purpose |
|---|---|
| `doa_sim.py` | Simulator, MUSIC, Capon, CRB; prints a benchmark of the Thales scenario |
| `make_dataset.py` | Generates train / validation / test sets (sample covariance matrices and true angles) |
| `metrics.py` | Failure rate and RMSE, by group |
| `train.py` | Trains an MLP and compares it with MUSIC and Capon on the test set |
| `evaluate.py` | Evaluates the trained MLP on new test sets, inside or outside the training ranges |

## Usage

```
pip install numpy torch
python doa_sim.py
python make_dataset.py
python train.py --epochs 40
python evaluate.py --seed 3
python evaluate.py --seed 4 --angle_range -45 45 --sep_range 0.5 12
```

The `data/` folder and the trained model are not versioned; `make_dataset.py` and `train.py` regenerate them.

## Experiment 1: classical methods on the Thales scenario

Separation 4.5°, target SNR 20 dB, jammer SNR 31 dB, 200 Monte Carlo trials per row. Error is the RMSE on the two DoAs, in degrees.

| Snapshots K | CRB | MUSIC | Capon |
|---|---|---|---|
| 10 | 0.132 | 2.280 | 17.424 |
| 30 | 0.076 | 0.098 | 4.941 |
| 100 | 0.042 | 0.044 | 1.325 |
| 300 | 0.024 | 0.025 | 0.273 |
| 1000 | 0.013 | 0.013 | 0.259 |

- MUSIC follows the CRB from K = 30 onwards; with K = 10 it fails.
- Capon needs many more snapshots to separate the two sources, and its error plateaus around 0.26°.

## Experiment 2: learned estimator

**Data.** Random scenarios: target angle in [-20°, 20°], separation in [1°, 8°], K in {10, 30, 100, 300} snapshots, source powers drawn uniformly in [0, 25] dB and [10, 35] dB above noise (randomly assigned to the two sources). Sets: 60 000 train, 5 000 validation, 3 000 test.

**Model.** MLP on the sample covariance matrix (real and imaginary parts, normalised by the mean diagonal power): 512 → 1024 → 512 → 256 → 2 angles, ReLU, Huber loss in degrees, AdamW, cosine learning-rate schedule, 40 epochs; the epoch with the best validation loss is kept. The validation loss decreased until the last epoch. The failure rate is 23.7 % on training scenarios and 30.2 % on test scenarios (3 000 each), i.e. a moderate generalisation gap. Over three training seeds (same dataset), the global test failure rate is 30.1-30.5 %, against 45.4 % for MUSIC and 69.6 % for Capon.

**Metric.** A trial is a failure if the error exceeds 1° on either source (or if MUSIC/Capon finds fewer than two peaks). The RMSE is computed on successful trials only.

Failure rate on two new independent test sets of 3 000 scenarios drawn in the training ranges (mean of the two sets; model trained with seed 0):

| Group | MLP | MUSIC | Capon |
|---|---|---|---|
| All | 29.4 % | 45.8 % | 69.5 % |
| Separation 1-2.5° | 35.0 % | 90.7 % | 100 % |
| K = 10 | 38.2 % | 70.2 % | 74.7 % |
| K = 300 | 23.7 % | 23.4 % | 67.1 % |
| Separation 5-8° | 25.4 % | 17.4 % | 41.4 % |
| Weak source (< 8 dB) | 57.4 % | 69.5 % | 96.3 % |

The learned estimator lowers the failure rate of MUSIC and Capon for closely spaced sources, very few snapshots and weak sources, and is on par with MUSIC at K = 300. MUSIC remains more reliable for well-separated sources, and it is more precise when it succeeds (RMSE on successful trials about 0.20° versus 0.35° for the MLP).

## Experiment 3: outside the training ranges

The MLP was trained with target angles in [-20°, 20°] and separations in [1°, 8°]. Failure rate on new test sets (3 000 scenarios each):

| Test set | MLP | MUSIC | Capon |
|---|---|---|---|
| Wider angles only: [-45°, 45°] | 67.7 % | 49.7 % | 74.5 % |
| Wider separations only: [0.5°, 12°] | 40.6 % | 32.9 % | 49.9 % |
| Both | 73.4 % | 37.2 % | 57.0 % |

The learned estimator does not generalise to angles unseen during training and becomes less reliable than MUSIC, which relies on the array model. For wider separations, its failure rate stays close to that of the training range for separations between 1° and 8°; the increase comes from separations it has not seen. Whether training on wider ranges would fix this has not been tested.

## Limitations

- Simulated data only; ideal array and Gaussian sources. The element spacing is assumed, elevation is not modelled, and robustness to hardware imperfections (calibration errors, mutual coupling, multipath) is not assessed.
- The test sets follow the same distribution as the training set, except in Experiment 3. The results are failure rates over a mixture of scenarios, not over the single scenario of the Thales campaign.
- Three training seeds on the same dataset (global failure rate stable within about 0.4 points, subgroups vary by a few points); the dataset itself was generated once.
- MUSIC is given the true number of sources, and the MLP always outputs two angles.
- The 1° failure threshold is a choice; other thresholds would change the numbers.
- The comparison is limited to the spectral methods studied in the Thales project (MUSIC, Capon). Other classical estimators, such as subspace methods, were not evaluated on this geometry.
- DoA estimation with neural networks is an established topic; this is a small comparative study, not a new method.

## Next steps

- Model the real geometry of the radar (element positions) instead of an assumed half-wavelength spacing
- Add calibration errors between channels
- Train on wider angle and separation ranges and re-test
- Use the estimated angle to build the LCMV null and measure the actual jammer attenuation
