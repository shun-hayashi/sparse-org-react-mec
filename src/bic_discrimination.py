import os

import numpy as np
import pandas as pd

from src.chemkinetics import ChemKinetics, gradient, nll_gaussian

# 6-species candidate space used for scan_lambda on the artificial datasets
# (P, A, B, C observed/known; AC, BC untraceable). Matches src/artificial.py.
CHEMFORMULA = ["P", "A", "B", "C", "AC", "BC"]
CONSERVATION = [
    [1, 1, 0, 0, 1, 0],
    [1, 0, 1, 0, 0, 1],
    [0, 0, 0, 1, 1, 1],
]

# The four candidate BIC definitions being compared: NLL evaluated on the
# concentration time-derivative (grad=True) or on the concentration itself
# (grad=False), combined with the parameter count p defined either as the
# size of the reactant stoichiometry matrix (param=l, i.e. Q x S) or as the
# number of rate constants alone (param=k, i.e. Q).
DEFINITIONS = {
    "BIC_A": ("Derivative", "Q x S"),  # grad=True,  param=l (current)
    "BIC_B": ("Derivative", "Q"),      # grad=True,  param=k
    "BIC_C": ("Concentration", "Q x S"),  # grad=False, param=l
    "BIC_D": ("Concentration", "Q"),      # grad=False, param=k
}


def load_ground_truth(param_dir):
    """Load the true (l, r) from original_model/lrk.csv, zero-padded to 6 species."""
    lrk = np.loadtxt(os.path.join(param_dir, "original_model", "lrk.csv"), delimiter=",")
    n_species_true = (lrk.shape[1] - 1) // 2
    l_true = lrk[:, :n_species_true]
    r_true = lrk[:, n_species_true:2 * n_species_true]
    pad = len(CHEMFORMULA) - n_species_true
    if pad > 0:
        l_true = np.hstack([l_true, np.zeros((l_true.shape[0], pad))])
        r_true = np.hstack([r_true, np.zeros((r_true.shape[0], pad))])
    return l_true, r_true


def rows_as_set(l, r):
    """Represent a (l, r) model as an order-independent set of reaction rows."""
    combo = np.round(np.hstack([l, r])).astype(int)
    return frozenset(tuple(row) for row in combo)


def is_correct_structure(l, r, l_true, r_true):
    """True iff the candidate reaction set exactly matches the ground truth."""
    if l.shape[0] != l_true.shape[0]:
        return False
    return rows_as_set(l, r) == rows_as_set(l_true, r_true)


def load_lrk_file(path, n_species):
    """Load a saved [l | r | k] candidate-model file (see ChemKinetics._load_lrk)."""
    lrk = np.loadtxt(path, delimiter=",", dtype=float)
    if lrk.ndim == 1:
        if lrk.size == 0:
            return (np.zeros((0, n_species)), np.zeros((0, n_species)), np.zeros((0,)))
        lrk = lrk[np.newaxis, :]
    l = lrk[:, :n_species]
    r = lrk[:, n_species:2 * n_species]
    k = lrk[:, -1]
    return l, r, k


def compute_nll_pair(ck):
    """Simulate once; return (NLL on dC/dt, NLL on concentration) with per-init sigma."""
    ck.simulate()
    ck.generate_normalized_data(ck.t_all, ck.d_all, ck.z0_all)
    t_max, d_max = ck.norm_param
    _t = ck.t_all / t_max
    _d = ck.d_all / d_max
    _sim = ck.sim_all / d_max
    d_dot, sim_dot = gradient(_d, _sim, _t)
    nll_grad = nll_gaussian(d_dot, sim_dot, sigma_mode="per_init")
    nll_conc = nll_gaussian(_d, _sim, sigma_mode="per_init")
    return nll_grad, nll_conc


def parse_param_folder(name):
    """Parse 'k1_001_k2_010_a_050_b_100_c_001' -> (k1=1, k2=10)."""
    parts = name.split("_")
    d = {parts[i]: parts[i + 1] for i in range(0, len(parts), 2)}
    return int(d["k1"]), int(d["k2"])


def recompute_bic_cache(data_root, result_root, savepath=None):
    """
    Recompute NLL/BIC for every already-optimized candidate model found under
    result_root, without re-running CMA-ES. For each "refine"-stage row of
    each result.csv, reload the fitted (l, r, k), simulate the ODE once, and
    compute the four BIC variants defined in DEFINITIONS.

    Parameters
    ----------
    data_root : str      – e.g. "data/artificial"; per-dataset ground-truth
                            lrk.csv files live under data_root/noise_*/<params>/original_model
    result_root : str    – e.g. "result/artificial"; per-dataset scan results
                            (result.csv + candidate lrk files) live under
                            result_root/noise_*/alpha_*/<params>. Only the
                            alpha_1e-03 lambda-scan (the fixed-alpha setting
                            used for the main artificial-data analysis) is
                            used; other alpha_* directories under
                            result_root/noise_* come from a separate alpha
                            grid-search and are skipped.
    savepath : str or None – if given, save the returned DataFrame as CSV here

    Returns
    -------
    pandas.DataFrame with one row per candidate model (columns: noise, k1, k2,
    alpha, lam, filename, num_eq, is_correct, BIC_A, BIC_B, BIC_C, BIC_D).
    """
    rows = []

    noise_dirs = sorted(d for d in os.listdir(data_root) if d.startswith("noise_"))
    for noise_dir in noise_dirs:
        noise_val = int(noise_dir.split("_")[1]) / 1000.0
        data_noise_root = os.path.join(data_root, noise_dir)
        result_noise_root = os.path.join(result_root, noise_dir)
        if not os.path.isdir(result_noise_root):
            continue

        param_dirs = sorted(
            d for d in os.listdir(data_noise_root)
            if os.path.isdir(os.path.join(data_noise_root, d))
        )
        # result_root also holds directories from a separate alpha grid-search;
        # this analysis only concerns the lambda-scan run at the fixed alpha=1e-3
        # used for the main artificial-data analysis, so restrict to it.
        alpha_dirs = [d for d in os.listdir(result_noise_root) if d == "alpha_1e-03"]

        for param_dir_name in param_dirs:
            k1, k2 = parse_param_folder(param_dir_name)
            data_path = os.path.join(data_noise_root, param_dir_name)
            l_true, r_true = load_ground_truth(data_path)

            # Load the observed data once per dataset; reused for every candidate model.
            ck = ChemKinetics()
            ck.chemformula = list(CHEMFORMULA)
            ck.conservation = [list(c) for c in CONSERVATION]
            ck.load_data(data_path)
            ck.d_all = ck.d_all[:, :3, :]  # only P, A, B are observed over time

            for alpha_dir in alpha_dirs:
                candidate_dir = os.path.join(result_noise_root, alpha_dir, param_dir_name)
                result_csv = os.path.join(candidate_dir, "result.csv")
                if not os.path.isfile(result_csv):
                    continue
                df = pd.read_csv(result_csv)
                df = df[(df["comment"] == "refine") & (df["num_eq"] > 0)]

                alpha_val = float(alpha_dir.replace("alpha_", ""))

                for _, row in df.iterrows():
                    fname = str(int(row["filename"])).zfill(4)
                    lrk_path = os.path.join(candidate_dir, fname + ".csv")
                    if not os.path.isfile(lrk_path):
                        continue
                    l, r, k = load_lrk_file(lrk_path, n_species=len(CHEMFORMULA))
                    if l.shape[0] == 0:
                        continue

                    ck.l, ck.r, ck.k = l, r, k
                    nll_grad, nll_conc = compute_nll_pair(ck)

                    p_k = k.size
                    p_l = l.size
                    lnN = np.log(ck.d_all.size)

                    rows.append({
                        "noise": noise_val,
                        "k1": k1,
                        "k2": k2,
                        "alpha": alpha_val,
                        "lam": row["lam"],
                        "filename": fname,
                        "num_eq": int(row["num_eq"]),
                        "is_correct": is_correct_structure(l, r, l_true, r_true),
                        "BIC_A": 2 * nll_grad + p_l * lnN,  # grad=True,  param="l" (current)
                        "BIC_B": 2 * nll_grad + p_k * lnN,  # grad=True,  param="k"
                        "BIC_C": 2 * nll_conc + p_l * lnN,  # grad=False, param="l"
                        "BIC_D": 2 * nll_conc + p_k * lnN,  # grad=False, param="k"
                    })

    cache = pd.DataFrame(rows)
    if savepath:
        os.makedirs(os.path.dirname(savepath), exist_ok=True)
        cache.to_csv(savepath, index=False)
    return cache


def summarize_bic_discrimination(cache):
    """
    For each of the four candidate BIC definitions, count how the best-BIC
    model (per dataset, argmin over the candidate pool) is classified across
    all artificial datasets in `cache`:
      - Correct   : matches the ground-truth mechanism exactly
      - Nstep=1   : incorrect, single-reaction (under-fit) model
      - Nstep=2   : incorrect two-reaction model (the alternate mechanism via
                    the incorrect intermediate BC)
      - Nstep>=3  : incorrect, redundant/over-fit model

    Parameters
    ----------
    cache : pandas.DataFrame – output of recompute_bic_cache()

    Returns
    -------
    pandas.DataFrame indexed by BIC definition (BIC_A..BIC_D), with columns
    ["NLL basis", "p", "Correct", "Nstep=1", "Nstep=2", "Nstep>=3"]; each
    row's counts sum to the number of datasets in `cache`.
    """
    rows = []
    for bic_col, (nll_basis, p_basis) in DEFINITIONS.items():
        counts = {"Correct": 0, "Nstep=1": 0, "Nstep=2": 0, "Nstep>=3": 0}
        for _, pool in cache.groupby(["noise", "k1", "k2"]):
            best = pool.loc[pool[bic_col].idxmin()]
            if best["is_correct"]:
                counts["Correct"] += 1
            elif best["num_eq"] == 1:
                counts["Nstep=1"] += 1
            elif best["num_eq"] == 2:
                counts["Nstep=2"] += 1
            else:
                counts["Nstep>=3"] += 1
        rows.append({"BIC definition": bic_col, "NLL basis": nll_basis, "p": p_basis, **counts})

    return pd.DataFrame(rows).set_index("BIC definition")
