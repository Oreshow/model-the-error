# Model the error, not the flow

A coarse CFD solve is wrong in a consistent way. This project learns that error from a few paired coarse and fine
solves, then adds it back to new coarse solves, so a two-minute run gives close to the answer of a half-hour one.

The test case is the 25° Ahmed body, a standard simplified car shape, swept through yaw angles from 0° to 15°.
The method is snapshot POD (an SVD) of the *difference* between two solvers' surface pressure fields, with a cubic
spline through each modal coefficient.

![Surface pressure error before and after the correction, at a yaw angle the model never saw](figures/summary/holdout.png)

*Error in surface pressure at 6.25° yaw, an angle held out of training. Left: the reference solve. Middle: the cheap
solve's error. Right: what is left after the correction.*

## Results

Trained on seven yaw angles, tested on two (6.25° and 8.75°) that were solved after the models were built.

| | Study A: mesh | Study B: physics |
|---|---|---|
| Cheap solve | coarse mesh, steady RANS (215k cells) | fine mesh, steady RANS (1.44M cells) |
| Reference solve | fine mesh, steady RANS (1.44M cells) | coarse mesh, transient URANS (215k cells) |
| R², before → after (6.25°) | 0.946 → 0.9997 | 0.966 → 0.9999 |
| Error removed (6.25° / 8.75°) | 93.1 % / 90.6 % | 95.6 % / 88.4 % |
| Compute per angle against the reference | 14.3× less | 1.2× less |

Five patterns hold more than 99 % of how the error changes with yaw.

**The correction is not always the best use of the runs.** Interpolating the expensive solves directly, with the same
SVD and splines, beat it on all 18 tests:

![Error per test angle for no correction, the correction and direct interpolation](figures/summary/studyC.png)

One number predicts this before any modelling: the share of variation the first mode holds. It is 96 to 98 % for the
expensive field and only 78 to 82 % for its error, so the field is the easier thing to interpolate. At the ends of the
sweep the correction can be worse than no correction. Mirroring the training set about 0° fixes that at the 0° end.

The practical advice that comes out of it: check that number first, interpolate when the expensive runs bracket the
angle you need, and correct a cheap solve when they don't.

## Run it

Python 3.10 or newer. No OpenFOAM needed, because the 27 solved surfaces are included.

```bash
pip install -r requirements.txt
python scripts/pipeline/run_study.py    # the main results for both studies
python scripts/verify.py                # recompute every result and compare with data/
```

Each takes under two minutes. `verify.py` checks 11,724 numbers across 17 result files.

| Script in `scripts/pipeline/` | What it answers |
|---|---|
| `svd_delta.py` | The method itself: load, map between meshes, SVD, predict, score |
| `run_study.py` | How good is the correction at unseen angles? |
| `ablation.py` | Do the modes matter, or is the average error enough? |
| `forces.py` | Does the corrected field give the right lift and drag? |
| `study_c.py` | Does it beat interpolating the expensive solves? |
| `compressibility.py` | Which is simpler, the field or its error? |
| `reflection.py` | What happens at the edge of the sweep, and does mirroring fix it? |
| `gain.py` | Does a fitted correction weight beat 1? |
| `map_check.py` | How much error does moving between meshes add? |
| `make_*.py` | The figures in `figures/` |

## What's here

```
scripts/        the analysis in Python, and the OpenFOAM drivers
cfd/surfaces/   surface pressure for all 27 solves (9 angles × 3 solver setups)
cfd/case_setup/ OpenFOAM dictionaries and boundary conditions
data/           results as JSON, plus forces and run times for every solve
figures/        figures by study, and summary figures for both
```

## The talk

Presented at the Georgia Tech OMS Analytics Conference on October 8, 2026.
[Watch the recording](https://mediaspace.gatech.edu/media/Oreoluwa%20Sowemimo%3A%20Cheap%20Fluid%20Simulation%2C%20High%20Fidelity%3A%20Learning%20Model%20Discrep/1_q6he6roi)
(57 minutes). The talk also shows the method on a race car. That part is not in this repository.

## Limits

- One shape, one Reynolds number (2.78 million), one parameter. Nothing here supports extrapolating beyond that.
- The fine mesh is not fully converged. Its drag at 0° is 0.322 against 0.285 in the original experiment, so the
  absolute drag values are not validated. The correction is judged against the reference solve, not a wind tunnel.
- Surface pressure only. The exported surfaces carry no skin friction, so lift and drag from `forces.py` are the
  pressure part. The full solver values are in `data/manifests/`.
- Study B is about accuracy, not speed.

## Re-running the CFD

The solves used OpenFOAM v2606 (ESI) and took about 40 hours on 16 ranks. The dictionaries and drivers are the record
of how they were set up, not a one-command rerun: the scripts expect cases under `~/OpenFOAM/run/ahmed`, call a small
memory logger (`memwatch.sh`) that isn't included, and the driver for the steady sweep isn't included either. The body geometry
is `ahmed_25deg_m.stl` from [nathanrooy/ahmed-bluff-body-cfd](https://github.com/nathanrooy/ahmed-bluff-body-cfd).

## Author and license

Ore Sowemimo. Released under the [MIT License](LICENSE).
