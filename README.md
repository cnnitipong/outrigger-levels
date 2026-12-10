# Exact placement of rigid outriggers in tall buildings

Code and data for the paper *Exact placement of rigid outriggers in tall buildings by dynamic programming: optimal levels for wind drift and the cost of mechanical-floor constraints* (N. Praphaphankul and C. Thongchom, submitted to the Journal of Building Engineering).

The paper proves that, for rigid outriggers on any tapered core, the reduction in top drift is a sum over consecutive outriggers, so the optimal levels follow exactly from a dynamic program in O(N^2 k) operations. It then measures how flat the optimum is, what restricting outriggers to mechanical floors costs, how built towers compare, and checks the chosen levels on three-dimensional shell models in OpenSees.

## Install

Python 3.11 or later.

```bash
pip install -r requirements.txt
```

## Layout

| Folder | Contents |
|---|---|
| `continuum/` | Compatibility model of the 72-storey benchmark B72 (`model.py`), tapered-core model and the exact dynamic program (`tapered.py`), planar finite-element check (`fe_model.py`), benchmark results (`compute_theory.py`), Jin Mao planar case (`case_jinmao.py`) |
| `data/` | Results written by the `continuum/` scripts |
| `checks/` | Tolerances and constraint costs, dependence on the stiffness ratio, dynamic program against enumeration, base moment, run time and heuristic search, peak inter-storey drift; each writes the JSON file of the same name; sizes and levels under a cost cap (`check_costcap.py`, searches in `continuum/solvers_joint.py`) |
| `survey/` | As-built outrigger levels of three towers over 72 assumed profiles |
| `opensees/` | Three-dimensional OpenSees shell models (B72, realistic tower, Jin Mao), the studies that analyse them, and the figure scripts |
| `graphical_abstract.py` | Graphical abstract |

## Where each result comes from

| Paper | Script | Output | Time |
|---|---|---|---|
| Figs. 1, 4, 5; interaction and sequential-trap numbers | `continuum/compute_theory.py` | `data/theory_paper1.json` | about 30 s |
| Figs. 2, 3 (planar finite-element check) | `continuum/fe_model.py` | `data/fe_stats.json` | seconds |
| Fig. 6 (Jin Mao, planar) | `continuum/case_jinmao.py` | `data/jinmao.json` | seconds |
| Fig. 7 (three towers) | `survey/survey.py`, `survey/make_survey_fig.py` | `survey/survey_results.json` | minutes |
| Table 2 (flexible outriggers) | `checks/check_dp_swap_and_base_moment.py` | printed | minutes |
| Table 3 (run time, genetic and gradient search) | `checks/check_computation.py` | `checks/computation.json` | about 1 min |
| Table 4 (tolerances, mechanical floors, equal spacing) | `checks/check_flatness_and_constraints.py` | `checks/flatness.json` | minutes |
| Table 5 (dependence on the stiffness ratio) | `checks/check_alpha_generality.py` | `checks/alpha_generality.json` | 10 s |
| Chain identity, base moment | `checks/check_chain_extensions.py`, `checks/check_review_claims.py` | printed, `checks/review_claims.json` | 1 min |
| Peak inter-storey drift (Section 3.2, Supplementary Table S2) | `checks/check_interstorey.py` | `checks/interstorey.json` | 1 min |
| Figs. 8, 9 (3D B72) | `opensees/verify.py`, `opensees/study.py`, `opensees/make_plots.py` | `opensees/verify_3d.json`, `opensees/results_3d.json` | about 30 min on 8 cores |
| Figs. 10, 11 (realistic tower, stresses) | `opensees/study_tower.py`, `opensees/make_tower_plots.py`, `opensees/make_stress_plots.py` | `opensees/results_tower.json`, `opensees/stress_check.json` | about 90 min |
| Fig. 12, Table 6 (Jin Mao 3D) | `opensees/study_jinmao.py`, `opensees/make_jinmao_plots.py` | `opensees/results_jinmao.json` | about 20 min |
| Figs. 13, 14, Table 7 (sizes and levels under a cost cap, Section 6) | `checks/check_costcap.py`, `opensees/study_costcap.py`, then `checks/check_costcap.py --shell`, `checks/fig_costcap.py`, `checks/audit_costcap.py` | `checks/costcap.json`, `opensees/results_costcap.json` | about 40 min, and 75 min on 8 cores for the 22,850 shell analyses |

Run every script from the repository root, for example `python checks/check_alpha_generality.py`. The OpenSees studies use all processor cores. Figure scripts write to `figures/`.

Table and figure numbers refer to the submitted manuscript and may change in revision.

## Licence

MIT; see `LICENSE`.
