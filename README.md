# Exact placement of rigid outriggers in tall buildings

Analysis code, data and results for the paper *Exact placement of rigid outriggers in tall buildings by dynamic programming: optimal levels for wind drift and the cost of mechanical-floor constraints* (N. Praphaphankul, C. Khosakitchalert and C. Thongchom, submitted to the Journal of Building Engineering).

For rigid outriggers on any tapered core, the reduction in top drift is a sum over consecutive outriggers, so the optimal levels follow exactly from a dynamic program in O(N^2 k) operations. The repository holds that method, the models it was checked against, and the results of every study in the paper, so that the method can be applied to another building and the results can be compared with other methods.

## Install

Python 3.11 or later.

```bash
pip install -r requirements.txt
```

`openseespy` is needed only for the three-dimensional models in `opensees/`.

## Use it on your own building

Give the height, the stiffness of the core and of the columns over the height, the distance between the column lines, the wind profile and the storeys where an outrigger may go. The dynamic program returns the optimal levels and the drift ratio (top drift with outriggers over top drift of the bare core).

```python
import sys; sys.path.insert(0, 'continuum')      # run from the repository root
import numpy as np
from tapered import TaperedTower

H, hst = 280.0, 4.0                                  # height and storey height [m]
EI  = lambda z: 4.0e13*(1 - 0.5*z/H)                 # core flexural stiffness [N m2]
EAc = lambda z: 6.0e10*(1 - 0.4*z/H)                 # axial stiffness of the columns on one side [N]
tower = TaperedTower(H, EI, EAc, d=40.0, w_fun=lambda z: (np.maximum(z, 1.0)/H)**0.3)   # d: distance between column lines [m]

floors = np.arange(10, 70)*hst                       # storeys where an outrigger may go
levels, J = tower.dp_rigid(floors, k=3, min_sep_m=2*hst)
print('optimal storeys', [round(z/hst) for z in levels], 'drift ratio', round(J, 4))

mech = np.array([15, 30, 45, 60])*hst                # mechanical floors only
levels_m, J_m = tower.dp_rigid(mech, k=3)
print('mechanical floors', [round(z/hst) for z in levels_m], 'loss %', round(100*(J_m/J - 1), 2))
```

This prints storeys 17, 35, 55 with a drift ratio of 0.4617, and storeys 15, 30, 60 with a loss of 1.14 % when only the mechanical floors are allowed. Flexible outriggers are analysed with `tower.J(levels, S_list)`, where `S_list` holds the rotational flexibility of each outrigger.

## Layout

| Folder | Contents |
|---|---|
| `continuum/` | Compatibility model of the 72-storey benchmark B72 (`model.py`), tapered-core model and the exact dynamic program (`tapered.py`), planar finite-element check (`fe_model.py`), benchmark study (`compute_theory.py`), Jin Mao planar case (`case_jinmao.py`), searches for sizes and levels under a cost cap (`solvers_joint.py`) |
| `data/` | Results written by the `continuum/` scripts |
| `checks/` | Studies of tolerances and constraint costs, dependence on the stiffness ratio, dynamic program against enumeration, base moment, run time and heuristic search, peak inter-storey drift, sizes and levels under a cost cap; each writes the JSON file of the same name |
| `survey/` | As-built outrigger levels of three towers (`towers.json`) analysed over 72 assumed profiles |
| `opensees/` | Three-dimensional OpenSees shell models (`b72_3d.py`, `tower3d.py`, `jinmao3d.py`), the studies that analyse them and their results |

## Studies and results

| Study | Script | Result file | Time |
|---|---|---|---|
| Benchmark B72: optimal levels, interaction of outriggers, sequential placement | `continuum/compute_theory.py` | `data/theory_paper1.json` | about 30 s |
| Planar finite-element check of the continuum model | `continuum/fe_model.py` | `data/fe_stats.json` | seconds |
| Jin Mao Tower, planar tapered model | `continuum/case_jinmao.py` | `data/jinmao.json` | seconds |
| As-built levels of three towers against the optimum | `survey/survey.py` | `survey/survey_results.json` | minutes |
| Flexible outriggers: dynamic program with one-swap search against enumeration; base moment | `checks/check_dp_swap_and_base_moment.py` | printed | minutes |
| Run time; genetic and gradient search against the exact optimum | `checks/check_computation.py` | `checks/computation.json` | about 1 min |
| Tolerances, mechanical floors, equal spacing | `checks/check_flatness_and_constraints.py` | `checks/flatness.json` | minutes |
| Dependence on the core-to-column stiffness ratio | `checks/check_alpha_generality.py` | `checks/alpha_generality.json` | 10 s |
| Chain identity and its extensions | `checks/check_chain_extensions.py`, `checks/check_review_claims.py` | printed, `checks/review_claims.json` | 1 min |
| Peak inter-storey drift | `checks/check_interstorey.py` | `checks/interstorey.json` | 1 min |
| B72 shell model: verification, mesh convergence, enumeration of levels | `opensees/verify.py`, `opensees/study.py`, `opensees/extra_k34.py` | `opensees/verify_3d.json`, `opensees/results_3d.json`, `opensees/extra_k34.json` | about 30 min on 8 cores |
| Realistic tower shell model: all pairs and triples | `opensees/study_tower.py` | `opensees/results_tower.json` | about 90 min |
| Jin Mao shell model | `opensees/study_jinmao.py` | `opensees/results_jinmao.json` | about 20 min |
| Wall, column and truss stresses; beam-theory and equilibrium checks | `opensees/stress_check.py` | `opensees/stress_check.json` | seconds |
| Sizes and levels under a cost cap: enumeration, greedy and local search, 30-seed comparison | `checks/check_costcap.py`, `opensees/study_costcap.py`, then `checks/check_costcap.py --shell` | `checks/costcap.json`, `opensees/results_costcap.json` | about 40 min, and 75 min on 8 cores for the 22,850 shell analyses |

Run every script from the repository root, for example `python checks/check_alpha_generality.py`. The OpenSees studies use all processor cores. The result files in the repository are those reported in the paper.

## Citation

See `CITATION.cff`.

## Licence

MIT; see `LICENSE`.
