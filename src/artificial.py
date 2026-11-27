import numpy as np
import os
import itertools
import copy
from dataclasses import dataclass

from src.chemkinetics import ChemKinetics
from src.ckdg import ChemKineticsDataGenerator


# =========================
# Mechanism definition
# =========================
@dataclass
class Mechanism:
    """
    Dataclass representing a chemical reaction mechanism.

    Stoichiometry matrices l and r are converted to float arrays on construction.
    The full set of initial conditions (z0) and rate constant combinations (k_list)
    are generated as the Cartesian product of z0_candidate and k_candidate,
    respectively.

    Attributes
    ----------
    name          : str           – human-readable name of the mechanism
    chemformula   : list of str   – chemical species names
    l             : np.ndarray    – reactant stoichiometry, shape (n_reactions, n_species)
    r             : np.ndarray    – product stoichiometry,  shape (n_reactions, n_species)
    z0_candidate  : list of lists – candidate values for each species' initial concentration
    k_candidate   : list of lists – candidate values for each rate constant
    nobs          : int           – number of observed species
    nknown        : int           – number of species whose initial concentrations are known
                                    (observed species and those whose initial concentration only is known)
    """
    name: str
    chemformula: list
    l: np.ndarray
    r: np.ndarray
    z0_candidate: list
    k_candidate: list
    nobs: int
    nknown: int

    def __post_init__(self):
        self.l = np.array(self.l, dtype=float)
        self.r = np.array(self.r, dtype=float)
        self.z0 = self.cartesian_product(self.z0_candidate)
        self.k_list = self.cartesian_product(self.k_candidate)

    def cartesian_product(self, lists):
        """Return the Cartesian product of a list of value lists as a float array."""
        return np.array(list(itertools.product(*lists)), dtype=float)


# =========================
# Mechanism registry
# =========================
# "SQ": sequential mechanism used as the ground-truth model for artificial data generation.
# Species: P (product), A, B, C (reactants), AC (intermediate complex).
# Reactions: A + C -> AC, AC + B -> P + C.
# nobs=3 (P, A, B are observed); nknown=4 (P, A, B, C are known at t=0).
mechanisms = {
    "SQ": Mechanism(
        name="SQ",
        chemformula=["P", "A", "B", "C", "AC"],
        l=[
            [0, 1, 0, 1, 0],
            [0, 0, 1, 0, 1],
        ],
        r=[
            [0, 0, 0, 0, 1],
            [1, 0, 0, 1, 0],
        ],
        z0_candidate=[
            [0],
            [0.5, 1.0],
            [0.5, 1.0],
            [0.05, 0.1],
        ],
        k_candidate=[
            [10.0],
            [20.0],
        ],
        nobs=3,
        nknown=4,
    ),
}


# Initial candidate reactions for the 6-species system used during analysis.
# The 6 species are [P, A, B, C, AC, BC], where AC and BC are untraceable intermediates.
# Each row is a stoichiometry vector [P, A, B, C, AC, BC].
l_SQ_init = [
    [0, 1, 0, 1, 0, 0],
    [0, 0, 1, 1, 0, 0],
    [0, 0, 1, 0, 1, 0],
    [0, 1, 0, 0, 0, 1],
    [0, 1, 1, 0, 0, 0],
]

r_SQ_init = [
    [0, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 1],
    [1, 0, 0, 1, 0, 0],
    [1, 0, 0, 1, 0, 0],
    [1, 0, 0, 0, 0, 0],
]


# 3-step candidate set obtained by removing, in advance, the two reactions
# of l_SQ_init/r_SQ_init that coincide with the true SQ mechanism (row 0:
# A+C->AC, row 2: B+AC->P+C). Only the three reactions absent from the true
# mechanism remain (B+C->BC, A+BC->P+C, A+B->P).
l_SQ_wrong_init = [
    [0, 0, 1, 1, 0, 0],
    [0, 1, 0, 0, 0, 1],
    [0, 1, 1, 0, 0, 0],
]

r_SQ_wrong_init = [
    [0, 0, 0, 0, 0, 1],
    [1, 0, 0, 1, 0, 0],
    [1, 0, 0, 0, 0, 0],
]


# Registry of candidate reaction sets available for analyze_artificial_data.
# "5cand" is the original full candidate set (2 correct + 3 incorrect
# reactions); "3cand" is the incorrect-only subset defined above. Selecting
# between them by key keeps the analysis routines themselves agnostic to
# which reactions are "correct".
candidate_sets = {
    "5cand": (l_SQ_init, r_SQ_init),
    "3cand": (l_SQ_wrong_init, r_SQ_wrong_init),
}


def generate_artificial_data(savefolder, params, noise, seed=None):
    """
    Generate artificial concentration datasets for all combinations of the given parameters.

    For each combination of k1, k2, a, b, c in `params`, a noisy concentration
    dataset is simulated using the SQ mechanism and saved to disk under `savefolder`.

    Parameters
    ----------
    savefolder : str   – root output directory
    params     : dict  – mapping of parameter names to lists of candidate values;
                         expected keys: 'k1', 'k2', 'a', 'b', 'c'
    noise      : float – relative noise standard deviation passed to add_noise
    seed       : int or None – master random seed for reproducible noise seeds
    """
    base_mec = mechanisms["SQ"]
    rng = np.random.default_rng(seed)

    param_keys = list(params.keys())
    param_values = list(params.values())

    conv = 0.9

    for i, values in enumerate(itertools.product(*param_values)):
        param_dict = dict(zip(param_keys, values))

        k1 = param_dict["k1"]
        k2 = param_dict["k2"]
        a = param_dict["a"]
        b = param_dict["b"]
        c = param_dict["c"]

        savename = os.path.join(
            savefolder,
            f"noise_{noise*1000:04.0f}",
            f"k1_{k1:03d}_k2_{k2:03d}_a_{a*100:03.0f}_b_{b*100:03.0f}_c_{c*100:03.0f}",
        )

        noise_seed = rng.integers(1, int(1e8))

        print(f"i: {i}, noise_seed: {noise_seed}, savename: {savename}")

        mec = copy.deepcopy(base_mec)

        mec.z0_candidate = [
            [0],
            [a, 1],
            [a * b, b],
            [a * c, c],
        ]
        mec.z0 = mec.cartesian_product(mec.z0_candidate)

        ckdg = ChemKineticsDataGenerator()
        ckdg.load_mechanism(mec)
        ckdg.k = np.array([k1, k2])

        ckdg.generate_conc(conv=conv, index=[1, 2])
        ckdg.add_noise(scale=noise, seed=noise_seed)
        ckdg.plot()

        os.makedirs(savename, exist_ok=True)
        ckdg.save_data(savename)


def analyze_artificial_data(
    foldername,
    savefolder,
    smooth=False,
    lam_start=1e-8,
    lam_end=1e02,
    lam_amp=10,
    alpha_start=1e-5,
    alpha_end=1e03,
    alpha_amp=10,
    l_init=None,
    r_init=None,
):
    """
    Run the lambda scan for each value of alpha over the artificial datasets.

    Iterates alpha from alpha_start to alpha_end (multiplicative steps of alpha_amp)
    and calls analyze_artificial_data_scan_lambda for each value.

    Parameters
    ----------
    foldername  : str   – directory containing the artificial dataset subdirectories
    savefolder  : str   – root output directory for results
    smooth      : bool  – if True, resample each time series to 10 points before fitting
    lam_start   : float – first lambda value in the scan
    lam_end     : float – scan stops when lambda exceeds this value
    lam_amp     : float – multiplicative step size for lambda
    alpha_start : float – first alpha value
    alpha_end   : float – scan stops when alpha exceeds this value
    alpha_amp   : float – multiplicative step size for alpha
    l_init      : list of lists or None – candidate reactant stoichiometry rows;
                                          defaults to l_SQ_init if None
    r_init      : list of lists or None – candidate product stoichiometry rows;
                                          defaults to r_SQ_init if None
    """
    alpha = alpha_start

    while alpha <= alpha_end:
        print(f"Running alpha = {alpha:g}")

        analyze_artificial_data_scan_lambda(
            foldername,
            savefolder,
            smooth,
            alpha,
            lam_start,
            lam_end,
            lam_amp,
            l_init=l_init,
            r_init=r_init,
        )

        alpha *= alpha_amp


def analyze_artificial_data_scan_lambda(
    foldername,
    savefolder,
    smooth,
    alpha,
    lam_start,
    lam_end,
    lam_amp,
    l_init=None,
    r_init=None,
):
    """
    Run the lambda scan on all dataset subdirectories for a fixed alpha.

    For each subdirectory in `foldername`, a ChemKinetics object is initialized
    with the given candidate reaction set (l_init/r_init), the data are loaded,
    and scan_lambda is called. Results are saved under
    `savefolder/alpha_{alpha}/{folder}/`.

    Parameters
    ----------
    foldername : str   – directory containing dataset subdirectories
    savefolder : str   – root output directory
    smooth     : bool  – if True, resample each time series to 10 points
    alpha      : float – softplus scale for the k <-> x transformation
    lam_start  : float – first lambda value
    lam_end    : float – maximum lambda value
    lam_amp    : float – multiplicative step size for lambda
    l_init     : list of lists or None – candidate reactant stoichiometry rows;
                                         defaults to l_SQ_init if None
    r_init     : list of lists or None – candidate product stoichiometry rows;
                                         defaults to r_SQ_init if None
    """
    l_init = l_SQ_init if l_init is None else l_init
    r_init = r_SQ_init if r_init is None else r_init

    folders = sorted(
        f for f in os.listdir(foldername)
        if os.path.isdir(os.path.join(foldername, f))
    )

    npoint = 10 if smooth else None

    for folder in folders:
        ck = ChemKinetics()

        ck.chemformula = ["P", "A", "B", "C", "AC", "BC"]
        ck.conservation = [
            [1, 1, 0, 0, 1, 0],
            [1, 0, 1, 0, 0, 1],
            [0, 0, 0, 1, 1, 1],
        ]

        ck.l = np.array(l_init, dtype=float)
        ck.r = np.array(r_init, dtype=float)

        data_path = os.path.join(foldername, folder)
        ck.load_data(data_path, npoint=npoint)

        ck.alpha = float(alpha)

        # Use only first 3 observed species
        ck.d_all = ck.d_all[:, :3, :]

        ck.set_train_data_all()

        savepath = os.path.join(
            savefolder,
            f"alpha_{alpha:.0e}",
            folder,
        )

        print(f"savepath: {savepath}")
        ck.set_savepath(savepath)

        ck.scan_lambda(
            lam_init=None,
            lam_start=lam_start,
            lam_end=lam_end,
            lam_amp=lam_amp,
            seq=False,
            refine=True,
            adaptive=False,
            neq_finetune=None,
        )