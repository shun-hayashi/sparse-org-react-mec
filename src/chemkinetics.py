"""
chemkinetics.py
---------------
Automated discovery and fitting of chemical reaction networks.

Core class: ChemKinetics
  - Represents a reaction network via stoichiometry matrices l (reactants)
    and r (products) and rate constants k.
  - Optimizes k against time-series concentration data using CMA-ES with an L1-type
    sparsity penalty; reactions with k <= k_cut are pruned after each optimization,
    implicitly determining the reaction mechanism.
  - Selects the best-sparse model via BIC scan (scan_lambda).
"""

import os
import numpy as np
import scipy.optimize as op
from scipy.integrate import solve_ivp
import pandas as pd
import cma
import copy
import json
import contextlib
import io
from typing import Callable, List

from src.loss import loss_log, cr_log, args_dtype_cr, create_jit_cr
from numbalsoda import lsoda, address_as_void_pointer
from src.plot import plot
from src.lr import generate_full_lr
from src.sm import StatusManager

# Compile the JIT-accelerated right-hand side for the ODE integrator (numbalsoda).
cr_cfunc = create_jit_cr(cr_log, args_dtype_cr)
funcptr_cr = cr_cfunc.address  # raw function pointer passed to lsoda

class ChemKinetics:
    """
    Chemical kinetics model for automated reaction network discovery.

    Attributes
    ----------
    l : np.ndarray, shape (n_reactions, n_species)
        Stoichiometric coefficients of reactants (left-hand side).
    r : np.ndarray, shape (n_reactions, n_species)
        Stoichiometric coefficients of products (right-hand side).
    k : np.ndarray, shape (n_reactions,)
        Rate constants for each reaction.
    k_max : float
        Upper bound on rate constants during optimization.
    k_cut : float
        Reactions with k <= k_cut are pruned after optimization.
    conservation : list of float
        Total amount of each conserved species (used to enumerate candidate reactions).
    chemformula : list of str
        Names of the chemical species.
    """

    def __init__(
        self,
        func: Callable = funcptr_cr,
        l: np.ndarray = None,
        r: np.ndarray = None,
        k: np.ndarray = None,
        k_max: float = 1e04,
        k_cut: float = 1e-2,
        conservation: List[float] = None,
        chemformula: List[str] = None,
    ):
        self.func = func
        # Defensive copies so that external arrays are not mutated.
        self.l: np.ndarray = l.copy() if l is not None else None
        self.r: np.ndarray = r.copy() if r is not None else None
        self.k: np.ndarray = k.copy() if k is not None else None
        self.k_max = k_max
        self.k_cut = k_cut
        self.conservation = conservation.copy() if conservation is not None else None
        self.chemformula = chemformula.copy() if chemformula is not None else None
        self.lam = 0.       # regularization strength (set during scan_lambda)
        self.alpha = 0.1    # softplus scale for k <-> x transformation
        self.f = None       # current training loss value
        self.loss = None    # raw CMA-ES loss (computed on normalized data)
        self.res_train = None
        self.res_test = None
        # Full dataset (all initial conditions loaded from disk).
        self.t_all: np.ndarray = None
        self.d_all: np.ndarray = None
        self.z0_all: np.ndarray = None
        self.sim_all: np.ndarray = None
        # Training split.
        self.t: np.ndarray = None
        self.d: np.ndarray = None
        self.z0: np.ndarray = None
        self.sim: np.ndarray = None
        # Test split.
        self.t_test = None
        self.d_test = None
        self.z0_test = None
        self.sim_test = None

    def optimize(self, lam: float = 0., alpha: float = 0.1, k: np.ndarray = None, target: float = 0., norm: bool = True, usedata = "train", refine: bool = False, cut: bool = True) -> None:
        """
        Optimize rate constants k via CMA-ES.

        Parameters
        ----------
        lam : float
            L1 regularization weight on the transformed parameters x.
        alpha : float
            Scale of the softplus-like transformation k <-> x (k = (10^x - 1) * alpha).
        k : np.ndarray, optional
            Initial guess for k. Uses self.k if None.
        target : float
            Loss target; once reached, CMA-ES restarts switch to injection mode.
        norm : bool
            Whether to normalize time and concentration before optimization.
        usedata : str
            'train' to use self.t/d/z0, 'all' to use self.t_all/d_all/z0_all.
        refine : bool
            If True, iteratively re-optimize with lam=0 and prune low-k reactions
            until convergence; restore the original model if the loss worsens.
        cut : bool
            If True, prune reactions with k <= k_cut after each optimization.
        """
        if self.l.shape[0] < 1:
            return
        if refine == False:
            self._optimize(lam, alpha, k, target, norm, usedata, cut)
        if refine == True:
            # Save original state in case refining worsens the loss.
            k_original = self.k.copy()
            l_original, r_original = self.l.copy(), self.r.copy()
            f_original = loss_wrap(self.func, self.t, self.d, self.z0, self.l, self.r, self.k, 0., alpha)
            neq_bef = self.l.shape[0]  # track reaction count to detect convergence
            for i in range(99):
                # Stop if the reaction count did not change (converged) or no reactions remain.
                if (i != 0 and self.l.shape[0] == neq_bef) or self.l.shape[0] < 1:
                    break
                neq_bef = self.l.shape[0]
                self._optimize(0., alpha, self.k, target, norm, usedata, cut)
            # Restore the original model if refining made the loss worse.
            if self.f > f_original:
                self.k, self.l, self.r, self.f = k_original, l_original, r_original, f_original
                
    
    def _optimize(self, lam: float, alpha: float, k: np.ndarray, target: float, norm: bool, usedata, cut:bool) -> None:
        """Internal single-pass optimization; called by optimize()."""
        if norm == True:
            # Normalize data so that CMA-ES searches a unit-scale space.
            if usedata == "all":
                t,d,z0 = self.generate_normalized_data(self.t_all,self.d_all,self.z0_all)
            else:
                t,d,z0 = self.generate_normalized_data(self.t,self.d,self.z0)
            if k is not None:
                k = self.generate_normalized_k(k)
            self.loss, self.k = optimize_CMA_scalar(self.func, self.l, self.r, t, d, z0, self.k_max, lam, alpha, k=k, target=target)
            if cut == True:
                self.cut_lrk(k_cut=self.k_cut)
            self.k = self.generate_denormalized_k(self.k)
            self.f = loss_wrap(self.func, self.t, self.d, self.z0, self.l, self.r, self.k, 0., alpha)
        else:
            if usedata == "all":
                t,d,z0 = self.t_all,self.d_all,self.z0_all
            else:
                t,d,z0 = self.t,self.d,self.z0
            self.loss, self.k = optimize_CMA_scalar(self.func, self.l, self.r, t, d, z0, self.k_max, lam, alpha, k=k, target=target)
            if cut == True:
                self.cut_lrk(k_cut=self.k_cut)
            self.f = loss_wrap(self.func, self.t, self.d, self.z0, self.l, self.r, self.k, 0., alpha)
    
    def cut_lrk(self, k_cut: float = 0.) -> None:
        """Remove reactions whose rate constant is at or below k_cut."""
        if self.k.size > 1:
            index = np.where(self.k <= k_cut)
            self.l = np.delete(self.l, index, axis=0)
            self.r = np.delete(self.r, index, axis=0)
            self.k = np.delete(self.k, index, axis=0)

    def save(self, path: str, comment: str) -> None:
        """Persist the current model (l, r, k) and evaluation metrics to disk."""
        self._save_makedirs(path)
        self._save_info(path)
        self._save_result(path, comment)
        
    def _save_makedirs(self, path: str) -> None:
        """Create the output directory if it does not already exist."""
        if not os.path.exists(path):
            os.makedirs(path)
    
    def _save_result(self, path: str, comment: str = "comment") -> None:
        """Append one row to result.csv and write l/r/k to a numbered CSV file."""
        columns = ["filename", "comment", "lam", "alpha", "num_eq", "MRSE_train", "MRSE_test", "MRSE_all", "BIC"]
        path_res = path + "/" + "result.csv"
        
        # Create result.csv with header on the first call.
        if os.path.isfile(path_res) == False:
            df = pd.DataFrame(columns=columns)
            df.to_csv(path_res, mode="x")
        
        df = pd.read_csv(path_res)
        
        # Assign a zero-padded filename index (e.g., "0003").
        if df.empty == True:
            fname = "0000"
        else:
            fname = format(max(df["filename"])+1, "04")
        
        num_eq = self.l.shape[0]
        
        self.simulate()
        loss_train = self.mrse
        loss_test = self.mrse_test
        loss_all = self.mrse_all
        self.calculate_BIC()
        BIC = self.BIC
        savedata = np.array([[fname, comment, self.lam, self.alpha, num_eq, loss_train, loss_test, loss_all, BIC]])
    
        df_add = pd.DataFrame(savedata, columns=columns)
        df_add.to_csv(path_res, mode="a", header=False)
        
        # Write the stoichiometry matrix and rate constants as [l | r | k].
        path_lrk = path + "/" + fname + ".csv"
        lrk = np.hstack([self.l, self.r, self.k.reshape(-1, 1)])
        np.savetxt(path_lrk, lrk,  delimiter=",", fmt='%.5e')
        
        print("save result: %s" % path_lrk)
            
    def _load_lrk(self, path: str, fname: str) -> None:
        """Load stoichiometry matrices and rate constants from a numbered CSV file."""
        lrk = np.loadtxt(path + "/" + fname + ".csv", delimiter=",", dtype=float)
        if (lrk.ndim == 1 and lrk.size == 0) or (lrk.ndim == 2 and lrk.shape[1] == 0):
            print("empty csv detected")
            return 
        # A single-reaction model is stored as a 1-D array; reshape to (1, n_cols).
        if lrk.ndim == 1:
            lrk = lrk[np.newaxis, :]
        # The CSV layout is [l (n_species cols) | r (n_species cols) | k (1 col)].
        l = lrk[:,:int((lrk.shape[1]-1)/2)]
        r = lrk[:,int((lrk.shape[1]-1)/2):lrk.shape[1]-1]
        k = lrk[:,-1]
        self.l = np.array(l)
        self.r = np.array(r)
        self.k = np.array(k)

    def _save_info(self, path: str) -> None:
        """Save hyperparameters and chemical species metadata to info.json."""
        info = {"k_max": self.k_max,
                "k_cut": self.k_cut,
                "conservation": self.conservation,
                "chemformula": self.chemformula,
               }
        fname = path + "/" + "info.json"
        with open(fname, "w") as file:
            json.dump(info, file)
            
    def _load_info(self, path: str) -> None:
        """Restore hyperparameters and chemical species metadata from info.json."""
        fname = path + "/" + "info.json"
        with open(fname, "r") as file:
            info = json.load(file)
        self.k_max = info["k_max"]
        self.k_cut = info["k_cut"]
        self.conservation = info["conservation"]
        self.chemformula = info["chemformula"]

    def _load_result(self, path: str, fname: str) -> None:
        """Restore lam and training/test MRSE for a specific result row."""
        df = pd.read_csv(path + "/" + "result.csv")
        df1 = df.loc[df["filename"] == int(fname)]
        self.lam = df1["lam"].iloc[0]
        self.res_train = df1["MRSE_train"].iloc[0]
        self.res_test = df1["MRSE_test"].iloc[0]
        
    def load(self, path: str, fname=None, result=False) -> None:
        """
        Load a saved model from disk.

        If fname is None, loads the last entry in result.csv (or best_BIC if
        summary.csv exists). Set result=True to also restore lam and MRSE values.
        """
        self._load_info(path)
        if fname == None:
            if os.path.exists(path+"/summary.csv"):
                fname = "best_BIC"
            elif os.path.exists(path+"/result.csv"):
                df = pd.read_csv(path+"/result.csv", dtype=str)
                fname = df.iloc[-1]["filename"].zfill(4)
            else:
                print("fname is None.")
                return
        self._load_lrk(path, fname)
        if result == True:
            self._load_result(path, fname)

    def simulate(self) -> None:
        """
        Integrate the ODE system for all available data splits and compute MRSE.

        Uses scipy.integrate.solve_ivp with dense output so that solutions can be
        evaluated at arbitrary time points.  Populates self.sim, self.sim_test,
        self.sim_all and the corresponding mrse / r2 attributes.
        """
        def _sim(t, z0):
            """Integrate for each initial condition and evaluate at the given time points."""
            if self.l.size == 0 or self.l.shape[1] == 0:
                return np.zeros((t.shape[0], z0.shape[1], t.shape[1]))
            else:
                # Pad z0 with zeros for any untraceable species.
                z0_full = np.hstack([z0, np.zeros((z0.shape[0], self.l.shape[1]-z0.shape[1]))])
                sim = np.empty((z0.shape[0], self.l.shape[1], t.shape[1]))
                for i in range(z0.shape[0]):
                    t_span = np.array([np.min(t[i,:]), np.max(t[i,:])])
                    sol = solve_ivp(fun=chemreact, t_span=t_span, y0 = z0_full[i,:], args=args, dense_output=True)
                    sim[i,:,:] = sol.sol(t[i,:])
                return sim

        def _calc_residuals(d, sim):
            if d is not None:
                residuals = np.sum((d - sim[:,:d.shape[1],:])**2, axis=(1, 2)) / (np.var(d.reshape(d.shape[0],-1)) * np.prod(d.shape[1:]))
                r2 = 1. - residuals
                mrse = np.mean(residuals)
                return r2, mrse
            else:
                return None, None
                
        args = [self.l, self.r, self.k]
        self.mrse_all,self.mrse,self.mrse_test = None,None,None
        if self.t_all is not None:
            self.sim_all = _sim(self.t_all, self.z0_all)
            self.r2_all, self.mrse_all = _calc_residuals(self.d_all, self.sim_all)
        if self.t is not None:
            self.sim = _sim(self.t, self.z0)
            self.r2, self.mrse = _calc_residuals(self.d, self.sim)
        if self.t_test is not None:
            self.sim_test = _sim(self.t_test, self.z0_test)
            self.r2_test, self.mrse_test = _calc_residuals(self.d_test, self.sim_test)
        
    def calculate_loss(self):
        """Compute and store the training loss (lam=0) using the current k."""
        if all_not_none(self.func, self.t, self.d, self.z0, self.l, self.r, self.k):
            self.f = loss_wrap(self.func, self.t, self.d, self.z0, self.l, self.r, self.k, 0., self.alpha)
        else:
            print("Error: One or more required arguments are None.")

    def generate_normalized_data(self, t, d, z0):
        """
        Normalize time and concentration to [0, 1] and cache the scale factors.
        Returns (_t, _d, _z0) and stores [t_max, d_max] in self.norm_param.
        """
        t_max = np.max(t)
        d_max = np.max(d)
        _t = t / t_max
        _d = d / d_max
        _z0 = z0 / d_max
        self.norm_param = [t_max, d_max]
        return _t,_d,_z0

    def generate_normalized_k(self, k):
        """
        Convert physical rate constants to their normalized equivalents.

        For a reaction of order m = sum(l[i,:]), the rate law is
            rate = k * [C]^m
        Under the normalization C' = C/d_max and t' = t/t_max, the normalized
        rate constant satisfies k' = k * t_max * d_max^(m-1).
        """
        t_max = self.norm_param[0]
        d_max = self.norm_param[1]
        k2 = np.empty(k.size)
        for i in range(k.size):
            k2[i] = k[i] * t_max * d_max**(np.sum(self.l[i,:])-1)
        return k2

    def generate_denormalized_k(self, k):
        """
        Convert normalized rate constants back to physical units.

        Inverse of generate_normalized_k: k = k' / t_max * d_max^(1-m).
        """
        t_max = self.norm_param[0]
        d_max = self.norm_param[1]
        k2 = np.empty(k.size)
        for i in range(k.size):
            k2[i] = k[i] * 1/t_max * d_max**(1-np.sum(self.l[i,:]))
        return k2
    
    def load_data(self, path, conv=None, index=0, npoint=None):
        """
        Load time-series concentration data from a directory.

        If init_conc.csv is present, initial concentrations and file names are
        read from it; otherwise all CSV files in the directory are loaded in
        sorted order.

        Parameters
        ----------
        path : str
            Directory containing the data CSV files.
        conv : float, optional
            Conversion fraction at which to truncate each time series
            (e.g., 0.9 keeps data up to 90 % conversion of species `index`).
        index : int
            Species index used to measure conversion (default 0).
        npoint : int, optional
            Number of time points after resampling. Defaults to the minimum
            length across all files.
        """
        fname = path + "/" + "init_conc.csv"
        if os.path.exists(fname):
            print("z0 form initial conc file:", fname)
            df = pd.read_csv(fname, dtype={"Name": "str"})
            # Read initial concentrations (columns 1 onwards; column 0 is the name).
            z0 = np.loadtxt(fname, delimiter=',', skiprows=1, dtype=np.float64)[:,1:]
            datanames = df["Name"] + ".csv"
        else:
            z0 = None
            datanames = np.array(sorted([
                f for f in os.listdir(path) if os.path.isfile(os.path.join(path, f))
            ]))
        
        arrays = []
        for i in range(datanames.size):
            f = path + "/" + datanames[i]
            if os.path.isfile(f):
                _arr = np.loadtxt(f, delimiter=',', comments='#', skiprows=1, dtype=np.float64) 
                arr = _arr.T
                arrays.append(arr)
                
        if npoint is None:
            npoint = min(len(arr[0]) for arr in arrays)
        
        truncated_arrays = []
        truncated_t = []
    
        for arr in arrays:
            time = arr[0, :]
            data = arr[1:, :]
    
            if conv is not None:
                conc = data[index, :]
                start_c = conc[0]
                end_c = conc[-1]
    
                target_c = start_c + (end_c - start_c) * conv
    
                if start_c > end_c:
                    idx = np.argmax(conc <= target_c)
                else:
                    idx = np.argmax(conc >= target_c)
    
                if idx == 0 and (
                    (start_c > end_c and conc[-1] > target_c) or
                    (start_c < end_c and conc[-1] < target_c)
                ):
                    idx = len(time) - 1
    
                time_cut = time[:idx + 1]
                data_cut = data[:, :idx + 1]
            else:
                time_cut = time
                data_cut = data
    
            truncated_t.append(time_cut)
            truncated_arrays.append(data_cut)
    
        if npoint is None:
            npoint = max(len(ti) for ti in truncated_t)
    
        resized_arrays = []
        resized_t = []
        for time, data in zip(truncated_t, truncated_arrays):
            target_time = np.linspace(0, time.max(), npoint)
            new_data = np.array([
                np.interp(target_time, time, data[i, :])
                for i in range(data.shape[0])
            ])
            resized_t.append(target_time)
            resized_arrays.append(new_data)
    
        t = np.stack(resized_t, axis=0)         # (init conc, time)
        d = np.stack(resized_arrays, axis=0)    # (init conc, chem species, time)
            
        if z0 is None:
            z0 = d[:,:,0]
        
        self.t_all = t
        self.d_all = d
        self.z0_all = z0 
        
    def split_data(self, bo, bi = None):
        """
        Select a subset of experiments whose initial conditions fall inside box bo
        but outside the optional inner box bi.

        Parameters
        ----------
        bo : list of (lo, hi) pairs
            Outer bounding box in initial-concentration space.
        bi : list of (lo, hi) pairs, optional
            Inner exclusion box (experiments inside bi are excluded).

        Returns
        -------
        t, d, z0 : np.ndarray
            Time, concentration, and initial-condition arrays for the selected subset.
        """
        def in_box(x, bo, eps=0.0):
            """Return True if vector x lies within the axis-aligned box bo."""
            x = np.asarray(x, dtype=float)
            lo = np.array([min(a,b) for a,b in bo], dtype=float)
            hi = np.array([max(a,b) for a,b in bo], dtype=float)
            return np.all((x >= lo - eps) & (x <= hi + eps))
        def in_box_exclusive(x, bo, bi, eps=0.0):
            """Return True if x is inside bo and outside bi (if given)."""
            inside_bo = in_box(x, bo, eps)
            if not inside_bo:
                return False
            if bi is None:
                return True
            return not in_box(x, bi, eps)
        t = self.t_all
        d = self.d_all
        z0 = self.z0_all
        
        indices = []
        for i in range(z0.shape[0]):
            if in_box_exclusive(z0[i,:], bo, bi):
                indices.append(i)
        return t[indices,:], d[indices,:,:], z0[indices,:]

    def set_train_data(self, bo, bi = None):
        """Set training split to experiments whose z0 falls in box bo (excluding bi)."""
        self.t, self.d, self.z0 = self.split_data(bo, bi)
        print("number of training data;", self.d.shape[0])
        return
        
    def set_test_data(self, bo, bi = None):
        """Set test split to experiments whose z0 falls in box bo (excluding bi)."""
        self.t_test, self.d_test, self.z0_test = self.split_data(bo, bi)
        print("number of test data;", self.d_test.shape[0])
        return

    def set_train_data_all(self):
        """Use the full dataset as the training split (no held-out test set)."""
        self.t, self.d, self.z0 = self.t_all, self.d_all, self.z0_all
        print("number of training data;", self.d.shape[0])
        return

    def split_data_by_time(self, ratio=0.5):
        """
        Split each time series into a training prefix and a test suffix.

        The test set always includes the initial time point (t=0) so that the
        ODE integrator has a valid starting condition when evaluating test loss.

        Parameters
        ----------
        ratio : float
            Fraction of time points used for training (default 0.5).
        """
        t = self.t_all
        d = self.d_all
        z0 = self.z0_all

        index = int(t.shape[1]*ratio)
        self.t, self.d = t[:,:index], d[:,:,:index]
        # Prepend t=0 to the test set so that z0 is well-defined.
        self.t_test = np.concatenate([t[:, [0]], t[:, index:]], axis=1)
        self.d_test = np.concatenate([d[:,:, [0]], d[:,:, index:]], axis=2)
        self.z0, self.z0_test = z0, z0
        return
    
    def plot(self, index=None, ncol = 4, savename=None) -> None:
        """Plot simulated vs. measured concentration traces (delegates to src.plot)."""
        plot(self, index=index, ncol = ncol, savename=savename)

    def print_chem_equation(self, fmt = "{:.2f}"):
        """Print the current reaction network in human-readable arrow notation."""
        eq = chem_equation_str(self.l, self.r, k=self.k, cf=self.chemformula, fmt=fmt)
        print(eq)

    def set_savepath(self, path):
        """Set the directory used by scan_lambda to save intermediate results."""
        self.savepath = path
        
    def scan_lambda(self, lam_init=1e-12, lam_start=1e-6, lam_end=1., lam_amp=100, seq=False, refine=True, adaptive=True, neq_finetune=None):
        """
        Scan the regularization strength lam and select the best-sparse model by BIC.

        Workflow
        --------
        1. Warm-start with lam_init to obtain a dense solution.
        2. Sweep lam from lam_start to lam_end (multiplicative steps of lam_amp).
           - adaptive=True: StatusManager adjusts step size based on how many
             reactions are pruned at each step.
           - adaptive=False: fixed geometric sweep.
        3. After the sweep, reload the result row with the lowest BIC (with a
           tie-break favouring fewer reactions) and save it as "best_BIC".

        Parameters
        ----------
        lam_init : float or None
            Regularization for the initial warm-start run. Skip warm-start if None.
        lam_start : float
            First lam value in the sweep.
        lam_end : float
            Stop the sweep once lam exceeds this value.
        lam_amp : float
            Multiplicative factor applied to lam at each step.
        seq : bool
            If True, each sweep step starts from the previous step's mechanism
            (sequential pruning). If False, each step restarts from the full mechanism.
        refine : bool
            Whether to run a lam=0 refinement pass after each optimization step.
        adaptive : bool
            Use StatusManager for adaptive step control (recommended).
        neq_finetune : int or None
            Passed to StatusManager. When set, enables fine-tuning mode in which
            reactions are pruned one at a time below this reaction count. Default None
            (fine-tuning disabled).
        """
        if lam_init is not None:
            self.lam = lam_init
            self.optimize(lam=self.lam, alpha=self.alpha, refine=False, usedata="train", cut=True)
            self.save(path=self.savepath, comment="init")
            self.optimize(lam=0., alpha=self.alpha, k=self.k, refine=True, usedata="train", cut=True)
            self.save(path=self.savepath, comment="refine")
        # Snapshot the full mechanism before sweeping.
        l_init = copy.deepcopy(self.l)
        r_init = copy.deepcopy(self.r)   

        if adaptive == False:
            self.lam = lam_start
            for _ in range(100):
                self.optimize(lam=self.lam, alpha=self.alpha, refine=False, usedata="train", cut=True)
                self.save(path=self.savepath, comment="scan")
                self.optimize(lam=0., alpha=self.alpha, k=self.k, refine=False, usedata="train", cut=True)
                self.save(path=self.savepath, comment="refine")
                # Increment lam and optionally reset mechanism.
                self.lam = self.lam*lam_amp
                if seq == False:
                    self.l = copy.deepcopy(l_init)
                    self.r = copy.deepcopy(r_init)
                if self.lam > lam_end:
                    break
        else:
            sm = StatusManager(lam=lam_start, lam_amp=lam_amp, lam_end=lam_end, neq_finetune=neq_finetune)
            for _ in range(100):
                # Snapshot the current reaction mechanism before optimizing so that
                # it can be restored if StatusManager rejects the step.
                l_bef, r_bef = copy.deepcopy(self.l), copy.deepcopy(self.r)
                self.lam = sm.lam
                print("lam = %.5f" % self.lam)
                self.optimize(lam=self.lam, alpha=self.alpha, refine=False, usedata="train", cut=True)
                sm.update(self.f, self.k.size)
                self.save(path=self.savepath, comment=sm.status)
                
                if sm.should_refine:
                    self.optimize(lam=0., alpha=self.alpha, k=self.k, refine=True, usedata="train", cut=True)
                    self.save(path=self.savepath, comment="refine")
                    
                if sm.status == "finish":
                    break
                
                if seq == False:
                    self.l, self.r = copy.deepcopy(l_init), copy.deepcopy(r_init)
                elif sm.status != "reject":
                    self.l, self.r = l_bef, r_bef
        
        # Select the model with the lowest BIC among "refine" runs;
        # break ties by choosing the one with the fewest reactions.
        df = pd.read_csv(self.savepath + "/" + "result.csv")
        df_refine = df[df["comment"] == "refine"].sort_values("num_eq", ascending=False).reset_index(drop=True)
        min_val = df_refine["BIC"].min()        
        filtered = df_refine[df_refine["BIC"] < min_val + 0.01]
        min_idx = filtered["num_eq"].idxmin()
        best_row = df_refine.loc[min_idx]
        fname = str(best_row["filename"]).zfill(4)
        self._load_lrk(path=self.savepath, fname=fname)
        self.lam = best_row["lam"]
        self.save(path=self.savepath, comment="best_BIC")
        
    def generate_full_lr(self, max_lhs=2, n_body=5, max_weight=None, delete_same=True, delete_direct=False):
        """
        Enumerate all candidate reactions up to order max_lhs and store in self.l / self.r.

        Parameters
        ----------
        max_lhs : int
            Maximum number of reactant molecules per reaction (reaction order).
        n_body : int
            Maximum total stoichiometric coefficient on either side.
        max_weight : int or None
            Maximum stoichiometric coefficient for a single species.
        delete_same : bool
            Remove reactions where reactants and products are identical (no net change).
        delete_direct : bool
            If True, also remove reactions that involve only known species
            (stored in self.conservation_known).
        """
        self.k = None
        self.l, self.r = generate_full_lr(self.conservation, max_lhs=max_lhs, n_body=n_body, max_weight=max_weight, delete_same=delete_same)
        if delete_direct == True:
            # Build the known-only candidate set and pad with zero columns for
            # intermediate species, then mask those reactions out.
            l_del, r_del = generate_full_lr(self.conservation_known, max_lhs=max_lhs, n_body=n_body, max_weight=max_weight, delete_same=delete_same)
            zeros = np.zeros((l_del.shape[0], self.l.shape[1]-l_del.shape[1]))
            l_del = np.hstack([l_del, zeros])
            r_del = np.hstack([r_del, zeros])
            mask = np.ones(len(self.l), dtype=bool)
            for l_row, r_row in zip(l_del, r_del):
                match = np.all(self.l == l_row, axis=1) & np.all(self.r == r_row, axis=1)
                mask &= ~match
            self.l = self.l[mask]
            self.r = self.r[mask]

    def remove_equation(self, l=None, r=None):
        """
        Remove reactions matching the given reactant and/or product species names.

        Parameters
        ----------
        l : list of str, optional
            Reactant species names (matched against self.chemformula).
        r : list of str, optional
            Product species names. If both l and r are given, both sides must match.
        """
        cf = self.chemformula
        if l is not None:
            l_del = np.zeros(self.l.shape[1])
            for i in range(len(l)):
                idx = cf.index(l[i]) if l[i] in cf else None
                if idx is not None:
                    l_del[idx] += 1
        if r is not None:
            r_del = np.zeros(self.l.shape[1])
            for i in range(len(r)):
                idx = cf.index(r[i]) if r[i] in cf else None
                if idx is not None:
                    r_del[idx] += 1
        idx_del = []
       
        if l is not None and r is not None:
            for i in range(self.l.shape[0]):
                if (self.l[i] == l_del).all() and (self.r[i] == r_del).all():
                    idx_del.append(i)
        elif l is not None:
            for i in range(self.l.shape[0]):
                if (self.l[i] == l_del).all():
                    idx_del.append(i)
        elif r is not None:
            for i in range(self.r.shape[0]):
                if (self.r[i] == r_del).all():
                    idx_del.append(i)
        self.l = np.delete(self.l, idx_del, axis=0)
        self.r = np.delete(self.r, idx_del, axis=0)

    def add_equation(self, l=None, r=None):
        """
        Append a reaction defined by species name lists l (reactants) and r (products).

        The reaction is silently skipped if an identical row already exists in self.l/r.
        """
        cf = self.chemformula
        if self.l is None:
            size = len(cf)
        else:
            size = self.l.shape[1]
        if l is not None:
            l_del = np.zeros(size)
            for i in range(len(l)):
                idx = cf.index(l[i]) if l[i] in cf else None
                if idx is not None:
                    l_del[idx] += 1
        if r is not None:
            r_del = np.zeros(size)
            for i in range(len(r)):
                idx = cf.index(r[i]) if r[i] in cf else None
                if idx is not None:
                    r_del[idx] += 1
        if l is None:
            l_del = np.zeros(size)
        if r is None:
            r_del = np.zeros(size)
        if self.l is None:
            self.l = l_del.reshape(1, -1)
            self.r = r_del.reshape(1, -1)    
        elif np.any(np.all(self.l == l_del, axis=1) & np.all(self.r == r_del, axis=1)):
            pass  # Duplicate reaction; skip.
        else:
            self.l = np.vstack([self.l, l_del])
            self.r = np.vstack([self.r, r_del])

    def calculate_BIC(self, param="l", grad=True):
        """
        Compute the Bayesian Information Criterion for the current model.

        The NLL is evaluated on the full dataset (self.t_all / d_all) after
        normalizing concentrations and time.  When grad=True the NLL is computed
        on time-derivatives (dC/dt) rather than concentrations, which is more
        robust to systematic integration errors.

        Parameters
        ----------
        param : str
            Quantity used as the parameter count p in BIC = 2*NLL + p*ln(N):
            'k'           – number of rate constants only
            'lr_nonzero'  – number of non-zero stoichiometric entries
            'l'           – total entries in the reactant matrix (default)
            'lrk'         – all entries in l, r, and k combined
        grad : bool
            If True, evaluate NLL on d(C)/dt (default). If False, use C directly.
        """
        self.simulate()
        # Normalize before computing NLL so that scale differences across species
        # do not bias the BIC.
        _,_,_ = self.generate_normalized_data(self.t_all,self.d_all,self.z0_all)
        if self.norm_param is not None:
            t_max, d_max = self.norm_param
            _t = self.t_all / t_max
            _d = self.d_all / d_max
            _sim = self.sim_all / d_max
        if grad == True:
            d_dot, sim_dot = gradient(_d, _sim, _t)
            nll = nll_gaussian(d_dot, sim_dot, sigma_mode="per_init")
        else:
            nll = nll_gaussian(_d, _sim, sigma_mode="per_init")

        if param == "k":
            p = self.k.size
        elif param == "lr_nonzero":
            p = np.count_nonzero(self.l) + np.count_nonzero(self.r)
        elif param == "l":
            p = self.l.size
        elif param == "lrk":
            p = self.l.size + self.r.size + self.k.size
        else:
            raise ValueError(f"Unknown param '{param}'. Choose from 'k', 'lr_nonzero', 'l', 'lrk'.")
    
        self.BIC = 2 * nll + p * np.log(self.d_all.size)

    def set_known_species(self, chemformula, conservation):
        """
        Register the set of known species and their conservation amounts.

        Call this before set_intermediate if the network contains untraceable species.
        """
        self.chemformula_known = copy.deepcopy(chemformula)
        self.conservation_known = copy.deepcopy(conservation)
        self.chemformula = copy.deepcopy(chemformula)
        self.conservation = copy.deepcopy(conservation)

    def set_intermediate(self, chemformula, conservation):
        """
        Extend the model with untraceable intermediate species.

        Appends the intermediate names / conservation amounts to the known ones so
        that generate_full_lr can enumerate reactions involving untraceable species.
        """
        self.chemformula = self.chemformula_known + chemformula
        self.conservation = [known + sub for known, sub in zip(self.conservation_known, conservation)]
        

def gradient(d, sim, t):
    """
    Compute time-derivatives of measured and simulated concentration profiles.

    Uses numpy.gradient (second-order central differences at interior points,
    first-order at boundaries).

    Parameters
    ----------
    d   : np.ndarray, shape (n_init, n_species, n_time)  – measured concentrations
    sim : np.ndarray, shape (n_init, n_species, n_time)  – simulated concentrations
    t   : np.ndarray, shape (n_init, n_time)             – time points

    Returns
    -------
    d_dot, sim_dot : np.ndarray  – time-derivative arrays with the same shape as d/sim
    """
    d_dot = np.empty(d.shape)
    sim_dot = np.empty(sim.shape)
    for i in range(d.shape[0]):
        ti = np.asarray(t[i,:])
        di = np.asarray(d[i,:,:])
        simi = np.asarray(sim[i,:,:])
        d_dot[i,:,:] = np.gradient(di, ti, axis=1)
        sim_dot[i,:,:] = np.gradient(simi, ti, axis=1)
    return d_dot, sim_dot
        
            
def nll_gaussian(d, sim, sigma=None, sigma_mode="per_init"):
    """
    Compute the Gaussian negative log-likelihood between d and sim.

    Parameters
    ----------
    d, sim : np.ndarray, shape (n_init, n_species, n_time)
    sigma : float or np.ndarray, optional
        Fixed noise standard deviation. Estimated from residuals if None.
    sigma_mode : str
        Granularity at which sigma is estimated when sigma=None:
        'global'              – one sigma for all data
        'per_species'         – one sigma per chemical species
        'per_init'            – one sigma per initial condition (default)
        'per_init_per_species'– one sigma per (initial condition, species) pair

    Returns
    -------
    nll : float  – total negative log-likelihood
    """
    d = np.asarray(d)
    sim = np.asarray(sim[:,:d.shape[1],:])
    if d.ndim != 3:
        raise ValueError("d and sim must be 3D arrays")

    resid2 = (d - sim)**2
    n_init, n_species, n_time = d.shape
    N_eff = n_init * n_species * n_time
    RSS = np.sum(resid2)

    # Estimate sigma from residuals if not provided.
    if sigma is None:
        if sigma_mode == "global":
            sigma_hat = np.sqrt(RSS / N_eff)
        elif sigma_mode == "per_species":
            rss_sp = np.sum(resid2, axis=(0, 2))   # (n_species,)
            sigma_hat = np.sqrt(rss_sp / (n_init * n_time))
        elif sigma_mode == "per_init":
            rss_init = np.sum(resid2, axis=(1, 2)) # (n_init,)
            sigma_hat = np.sqrt(rss_init / (n_species * n_time))
        elif sigma_mode == "per_init_per_species":
            rss_is = np.sum(resid2, axis=2)        # (n_init, n_species)
            sigma_hat = np.sqrt(rss_is / n_time)
        else:
            raise ValueError("Invalid sigma_mode")
    else:
        sigma_hat = np.asarray(sigma, dtype=float)

    # Evaluate NLL = sum_i [ 0.5*ln(2*pi*s^2) + r_i^2 / (2*s^2) ]
    if sigma_mode == "global":
        s2 = float(sigma_hat)**2
        nll = 0.5 * N_eff * np.log(2 * np.pi * s2) + RSS / (2 * s2)
    elif sigma_mode == "per_species":
        s2 = (sigma_hat**2)[np.newaxis, :, np.newaxis]
        nll = np.sum(0.5 * np.log(2 * np.pi * s2) + resid2 / (2 * s2))
    elif sigma_mode == "per_init":
        s2 = (sigma_hat**2)[:, np.newaxis, np.newaxis]
        nll = np.sum(0.5 * np.log(2 * np.pi * s2) + resid2 / (2 * s2))
    elif sigma_mode == "per_init_per_species":
        s2 = (sigma_hat**2)[:, :, np.newaxis]
        nll = np.sum(0.5 * np.log(2 * np.pi * s2) + resid2 / (2 * s2))
    else:
        raise ValueError("Invalid sigma_mode")

    return nll         
        
def all_not_none(*args):
    """Return True only if every argument is not None."""
    return all(arg is not None for arg in args)  


def optimize_CMA_scalar(funcptr_cr, l, r, t, d, z0, k_max, lam, alpha, k=None, target=0.):
    """
    Dispatch to optimize_CMA (multi-reaction) or optimize_scalar (single reaction).

    CMA-ES requires at least 2 variables, so the 1-D bounded scalar minimizer
    is used when only one reaction (rate constant) remains.
    """
    if l.ndim == 1:
        l = l.reshape(1, -1)
    if l.shape[0] < 1:
        return 0,0
    elif l.shape[0] == 1:
        return optimize_scalar(funcptr_cr=funcptr_cr, l=l, r=r, t=t, d=d, z0=z0, k_max=k_max, lam=lam, alpha=alpha, k=k, target=target)
    else:
        return optimize_CMA(funcptr_cr=funcptr_cr, l=l, r=r, t=t, d=d, z0=z0, k_max=k_max, lam=lam, alpha=alpha, k=k, target=target)

# This function was created by modifying the code found in the CMA API documentation:
# https://cma-es.github.io/apidocs-pycma/cma.evolution_strategy.CMAEvolutionStrategy.html#inject
def optimize_CMA(funcptr_cr, l, r, t, d, z0, k_max, lam, alpha, k=None, target=0.):
    """
    Optimize rate constants via CMA-ES with multi-start restarts.

    The search is performed in the transformed space x = log10(k/alpha + 1) so
    that k is always non-negative and bounded by k_max.  Restarts continue until
    the best-ever loss changes by less than tol_iter or num_restart_max is reached.
    Once the loss falls below `target`, subsequent restarts inject the current best
    solution as an initial candidate (exploitation mode).

    Parameters
    ----------
    funcptr_cr : int
        Raw function pointer for the JIT-compiled ODE right-hand side.
    l, r : np.ndarray  – stoichiometry matrices
    t, d, z0 : np.ndarray  – time, data, initial conditions
    k_max : float  – upper bound on k (in physical units)
    lam : float    – L1 regularization weight on x
    alpha : float  – softplus scale
    k : np.ndarray, optional  – warm-start rate constants
    target : float – loss threshold that triggers injection mode

    Returns
    -------
    best_loss : float
    best_k    : np.ndarray
    """
    tolfun = 1e-6          # CMA-ES internal convergence tolerance
    tol_iter = 1e-5        # inter-restart convergence tolerance
    num_restart_min = 3    # minimum number of restarts before early stopping
    num_restart_max = 9    # hard cap on restarts
    popsize_amp = 1.2      # population size growth factor per restart
    should_inject = False  # flag: True once loss < target
    
    x_max = x_from_k(k_max, alpha)
    bestever = cma.optimization_tools.BestSolution()
    popsize = int(4+3*np.log(l.shape[0]))
    best_f = np.inf
    z0_full = np.hstack([z0, np.zeros((d.shape[0], l.shape[1]-z0.shape[1]))])
    _alpha = np.array([alpha,])
    
    # Seed bestever with the provided warm-start solution.
    if k is not None:
        bestever.x = x_from_k(k, alpha)
        bestever.f = loss_log(bestever.x, funcptr_cr, l, r, _alpha, t, d, z0_full, lam)
    for i in range(num_restart_max+1):
        es = cma.CMAEvolutionStrategy(
            np.random.rand(l.shape[0]) * x_max,
            x_max/4,   # initial standard deviation (sigma0)
            {'bounds': [0, x_max],
             'tolfun': tolfun,
             'popsize': popsize, 
             'verb_append': bestever.evalsall}
        )
        
        if i > 0 and should_inject:
            x_inj = [bestever.x.tolist()]
        while not es.stop():
            if should_inject:
                es.inject(x_inj)
            X = es.ask()
            # Suppress CMA-ES stdout/stderr output during fitness evaluation.
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                fit = [loss_log(x, funcptr_cr, l, r, _alpha, t, d, z0_full, lam) for x in X]
            es.tell(X, fit)
    
        print('termination:', es.stop())
        print('f:', es.best.f)
        
        bestever.update(es.best)
        
        if bestever.f < target:
            should_inject = True

        converged = np.abs(best_f - es.best.f) < tol_iter
        if i > (num_restart_min-1) and converged:    
            print("break, iteration: ", i)
            break 
        best_f = min(best_f, es.best.f)
        popsize = popsize * popsize_amp
    return bestever.f, k_from_x(bestever.x, alpha)

def optimize_scalar(funcptr_cr, l, r, t, d, z0, k_max, lam, alpha, k=None, target=0.):
    """
    Optimize a single rate constant via bounded scalar minimization.

    Uses scipy.optimize.minimize_scalar (bounded method) over [0, x_max].
    This is faster and more reliable than CMA-ES for the 1-D case.

    Parameters
    ----------
    (same as optimize_CMA)

    Returns
    -------
    best_loss : float
    best_k    : np.ndarray, shape (1,)
    """

    z0_full = np.hstack([z0, np.zeros((d.shape[0], l.shape[1]-z0.shape[1]))])

    def loss_temp(x):
        """Compute MRSE loss for scalar x (transformed rate constant)."""
        args = [l, r, k_from_x(x,alpha)]
        sim = np.empty((z0.shape[0], l.shape[1], t.shape[1]))
        for i in range(z0.shape[0]):
            t_span = np.array([np.min(t[i,:]), np.max(t[i,:])])
            sol = solve_ivp(fun=chemreact, t_span=t_span, y0 = z0_full[i,:], args=args, dense_output=True)
            sim[i,:,:] = sol.sol(t[i,:])
        residual = np.sum((d - sim[:,:d.shape[1],:])**2, axis=(1, 2)) / (np.var(d.reshape(d.shape[0],-1)) * np.prod(d.shape[1:]))
        loss = 1/residual.size * np.sum(residual) + lam * np.sum(x)
        return loss
    
    x_max = x_from_k(k_max, alpha)
    
    result = op.minimize_scalar(
        loss_temp,
        bounds=(0., x_max),
        method="bounded",
        options={"xatol": 1e-12}
    )
    return result.fun, k_from_x(np.array([result.x]), alpha)


def loss_wrap(funcptr_cr, t, d, z0, l, r, k, lam, alpha):
    """
    Convenience wrapper: evaluate loss_log for given physical rate constants k.

    Converts k to the transformed variable x, pads z0 with zeros for any
    intermediate species, and calls the JIT-compiled loss function.
    """
    z0_full = np.hstack([z0, np.zeros((z0.shape[0], l.shape[1]-z0.shape[1]))]).astype("float")
    x = x_from_k(k, alpha)
    _alpha = np.array([alpha,])
    loss = loss_log(x, funcptr_cr, l, r, _alpha, t, d, z0_full, lam)
    return loss

def chemreact(t, z, l, r, k):
    """
    ODE right-hand side for mass-action kinetics.

    dz/dt = sum_j  k_j * prod_i(z_i^l_{ji}) * (r_j - l_j)

    Parameters
    ----------
    t : float        – current time (unused; required by solve_ivp API)
    z : np.ndarray   – current concentrations, shape (n_species,)
    l : np.ndarray   – reactant stoichiometry, shape (n_reactions, n_species)
    r : np.ndarray   – product stoichiometry,  shape (n_reactions, n_species)
    k : np.ndarray   – rate constants,          shape (n_reactions,)

    Returns
    -------
    dz : np.ndarray  – concentration time-derivatives, shape (n_species,)
    """
    dz = np.sum((k * np.prod(np.power(z, l), axis = 1)).reshape(-1, 1)*(r - l), axis = 0)
    return dz
    
def x_from_k(k, alpha):
    """Transform physical rate constant k to optimizer variable x: x = log10(k/alpha + 1)."""
    return np.log10(k/alpha+1)

def k_from_x(x, alpha):
    """Inverse of x_from_k: k = (10^x - 1) * alpha."""
    return (10**x-1)*alpha

def chem_equation_str(l, r, k=None, cf=None, fmt = "{:.2f}"):
    """
    Format the reaction network as a human-readable string.

    Each reaction is printed as:
        ( i) A + B  ->  C    k = 0.12

    Parameters
    ----------
    l, r : np.ndarray  – stoichiometry matrices
    k : np.ndarray, optional  – rate constants (zeros if None)
    cf : list of str, optional  – chemical species names
    fmt : str  – format string for rate constant values

    Returns
    -------
    chem_eq_all : str
    """
    chem_eq_all = ""
    length = 15
    if k is None:
        k = np.zeros(l.shape[0])
    # Default species names: Z1, Z2, ...
    chemformula = ["Z" + str(i+1) for i in range(l.shape[1])]
    if cf is not None:
        chemformula[:len(cf)] = cf
    
    for i in range(l.shape[0]):
        chem_eq = "(" + str(i+1).rjust(2) + ") "
        for j in range(l.shape[1]):
            if l[i,j] > 1.:
                chem_eq += str(int(l[i,j])) + " " + chemformula[j]
                chem_eq += " + "
            elif l[i,j] == 1.:
                chem_eq += chemformula[j]
                chem_eq += " + "
        chem_eq = chem_eq[:-3].ljust(length+5)
        chem_eq += " -> "

        for j in range(r.shape[1]):
            if r[i,j] > 1.:
                chem_eq += str(int(r[i,j])) + " " + chemformula[j]
                chem_eq += " + "
            elif r[i,j] == 1.:
                chem_eq += chemformula[j]
                chem_eq += " + "
        chem_eq = chem_eq[:-3].ljust(int(length*2+9))
        chem_eq += " k = " + fmt.format(k[i]) + "\n"
        
        chem_eq_all += chem_eq
    return chem_eq_all