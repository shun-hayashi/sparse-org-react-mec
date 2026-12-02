# Supporting data files for "Sparse identification of organic reaction mechanisms from limited kinetic data"
[![Paper](https://img.shields.io/badge/RSC%20Advances-10.1039%2FD6RA09178D-blue)](https://doi.org/10.1039/D6RA09178D)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20473335.svg)](https://doi.org/10.5281/zenodo.20473335)
<br>cite as:
Shun Hayashi, RSC Advances, 2026, Accepted Manuscript, https://doi.org/10.1039/D6RA09178D

## Requirements
- python: 3.11.6
- numpy: 1.26.4
- scipy: 1.11.1
- pandas: 2.0.3
- numba: 0.58.1
- numbalsoda: 0.3.4
- pycma (pip name: cma): 3.2.2
- matplotlib: 3.7.2

See `requirements.txt` for a pip-installable list of these versions.

## Folder Structure
```
.
├── entry01.ipynb … entry10.ipynb           # notebooks: kinetic model optimization for each experimental dataset (entry01–entry10)
├── entry01_apparent.ipynb … entry16_apparent.ipynb  # companion analyses under the "apparent" (no-intermediate) setting (entry01–entry16)
├── entry05_default.ipynb                   # variant run for entry05
├── artificial.ipynb                        # kinetic model optimization on synthetic data
├── bic_discrimination.ipynb                # comparison of four candidate BIC definitions on the synthetic-data validation
├── data                                    # input kinetic data
│   ├── entry01 … entry16                   # experimental concentration time-courses from literature
│   └── artificial                          # synthetic datasets
├── result                                  # kinetic models developed in this study
├── src
│   ├── chemkinetics.py         # main module for optimizing kinetic models
│   ├── ckdg.py                 # kinetic data generator (used for the synthetic data)
│   ├── lr.py                   # enumerate possible elementary steps
│   ├── loss.py                 # loss function
│   ├── literature.py           # analysis pipeline for the experimental datasets
│   ├── artificial.py           # generation and analysis of synthetic data
│   ├── bic_discrimination.py   # BIC-definition comparison used by bic_discrimination.ipynb
│   ├── sm.py                   # adaptive step-size control (StatusManager)
│   └── plot.py                 # plotting utilities
├── requirements.txt
├── README.md
└── LICENSE
```

## Usage Guide: Applying This Framework to New Reaction Systems

This section describes how to apply the sparse-identification workflow used in this study to a
different catalytic reaction, given your own concentration-vs-time data.

### 1. Overview

The workflow represents a candidate reaction mechanism as two integer matrices `l` (reactant
stoichiometry) and `r` (product stoichiometry) plus a vector `k` of rate constants, and fits `k`
to concentration data by minimizing an L1-regularized loss. A lambda-scan drives convergence from
a comprehensive candidate library to a simplified mechanism, and the Bayesian information
criterion (BIC) selects the best model among the scan. The core engine is `src/chemkinetics.py`
(`ChemKinetics` class).

### 2. Data format

Put one CSV file per initial condition in its own folder, e.g. `data/my_reaction/0000.csv`,
`0001.csv`, .... Each file has a `time` column plus one column per traceable (observable) species,
in the same column order across all files. `ChemKinetics.load_data(path)` loads every CSV file in
the folder (sorted by filename) unless an `init_conc.csv` is present, in which case it is used to
determine file order and initial concentrations instead. See `data/entry01/` for a worked example.

### 3. Step 1: Define known species and conservation relations

List the traceable species (in the same order as the CSV columns) and, for each independent mass
balance, how many units of each species it contributes:

```python
import numpy as np
from src.chemkinetics import ChemKinetics

ck = ChemKinetics()
chemformula = ["P", "A", "B", "C"]     # P = product, A/B = substrates, C = catalyst
conservation = [
    [1, 1, 0, 0],  # conservation of A
    [1, 0, 1, 0],  # conservation of B
    [0, 0, 0, 1],  # conservation of C
]
ck.load_data("data/my_reaction")
ck.set_known_species(chemformula, conservation)
ck.plot()   # sanity-check the loaded profiles
```

### 4. Step 2: Build the candidate reaction library (l, r)

Two ways to build `l`/`r`, which can also be combined (start from the auto-generated set and hand-edit
it, or hand-write a small set and extend it):

**(a) Write `l`/`r` by hand.** One row per elementary step, over the full species list in the order
`chemformula` + any untraceable intermediates you want to include. `src/artificial.py`'s
`l_SQ_init`/`r_SQ_init` is a worked example for a coupling reaction A+B→P catalyzed by C via an
intermediate AC:

```python
# species order: [P, A, B, C, AC]
l_init = [
    [0, 1, 0, 1, 0],   # A + C -> AC
    [0, 0, 1, 0, 1],   # B + AC -> P + C
]
r_init = [
    [0, 0, 0, 0, 1],
    [1, 0, 0, 1, 0],
]
ck.l = np.array(l_init, dtype=float)
ck.r = np.array(r_init, dtype=float)
```

Include extra rows for elementary steps you are unsure about (e.g. alternative intermediates or
inhibition steps); the lambda-scan (Section 5) is what prunes the unnecessary ones away.

**(b) Auto-generate a comprehensive set for specified intermediates.** Declare the untraceable
intermediates you want to consider with `set_intermediate`, then let `generate_full_lr` enumerate
every elementary step (up to `max_lhs` reactants per side) over the known + intermediate species:

```python
ck.set_intermediate(
    ["AC", "BC"],               # candidate intermediates
    [
        [1, 0],   # A-content of AC, BC
        [0, 1],   # B-content
        [1, 1],   # C-content
    ],
)
ck.generate_full_lr(max_lhs=2, n_body=5, max_weight=3, delete_same=True, delete_direct=True)
```
`max_lhs` caps the number of reactant molecules per step, `n_body`/`max_weight` cap the
stoichiometric coefficients, `delete_same` drops no-op reactions, and `delete_direct=True` drops
reactions that only involve known (non-intermediate) species. This is the same primitive used
internally by this study's literature-dataset analyses to build a candidate library from an
assumed set of intermediates, without requiring you to enumerate the steps by hand. `ck.l`/`ck.r`
are populated directly — no further assignment is needed before Section 5.

Note that `analyze_artificial_data` in `src/artificial.py` is hardcoded to the specific 6-species
system used for this study's synthetic-data validation (P, A, B, C, AC, BC) and is not directly
reusable for a different reaction — use it only as a reference for the `l`/`r` array format, not as
a function to call on your own data.

### 5. Step 3: Run the lambda-scan

With `ck.l`/`ck.r` set from either approach in Section 4:

```python
ck.alpha = 1e-3
ck.set_savepath("result/my_reaction")
ck.scan_lambda(lam_start=1e-6, lam_end=1e0, lam_amp=10)
```

`alpha` controls the log-scale transformation of rate constants, and `lam_start`/`lam_end`/`lam_amp`
set the regularization-strength scan range. This study found α ≈ 10⁻³ and λ from 10⁻⁶ to 10⁰
(× 10 per step) to work well across a range of noise levels and rate-constant magnitudes; start
from these values and narrow the range once you see where model complexity actually changes for
your system.

### 6. Step 4: Select the best model

`ck.scan_lambda` writes a `result.csv` under the save path, with one row per scanned lambda plus a
`comment == "best_BIC"` row marking the model with the lowest BIC (tie-broken toward fewer
reactions). Load and inspect it with:

```python
ck.load("result/my_reaction", "best_BIC", result=False)
ck.simulate()
print("MRSE:", ck.mrse_all)
ck.print_chem_equation(fmt="{:.2e}")
ck.plot()
```
