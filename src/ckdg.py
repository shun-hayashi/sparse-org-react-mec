import os
import numpy as np
import pandas as pd
import json
from src.chemkinetics import ChemKinetics

class ChemKineticsDataGenerator(ChemKinetics):
    """
    Subclass of ChemKinetics for generating artificial concentration datasets.

    Adds utilities for simulating concentration profiles from a known reaction
    mechanism, adding multiplicative Gaussian noise, and saving the results to
    CSV files for use as benchmark datasets.
    """
    def __init__(self):
        super().__init__()
        self.z0: np.ndarray = None  # initial concentrations, shape (n_init, n_species)
        self.t: np.ndarray = None   # time grid passed to simulate(), shape (n_init, n_time)
        
    
    def generate_conc(self, z0=None, t=None, point=50, conv=None, index=0) -> None:
        """
        Simulate concentration profiles and optionally adjust the time grid to reach
        a target conversion.

        Parameters
        ----------
        z0    : np.ndarray or None  – initial concentrations; uses self.z0 if None
        t     : np.ndarray or None  – time grid, shape (n_init, n_time);
                                      defaults to linspace(0, 1000, point) if None
        point : int                 – number of time points when t is auto-generated
        conv  : float or None       – target fractional conversion (e.g., 0.9 for 90%).
                                      If given, the time grid is iteratively rescaled
                                      so that species `index` reaches this conversion.
        index : int or list         – species index (or list of indices) used to
                                      measure conversion
        """
        if z0 is None:
            z0 = self.z0
        if t is None:
            t_max = 1000.
            t = np.tile(np.linspace(0, t_max, point), (z0.shape[0], 1))
        self.t = t
        self.simulate()
        sim = self.sim

        # Automatically adjust simulation time so that the target conversion (conv) is approximately achieved
        if conv is not None: 
            
            amp = 3.
            error = 0.05
            
            # Find the time point where the concentration reaches the target conversion level
            for _ in range(3): 
                for i in range(t.shape[0]):
                    if isinstance(index, int):
                        index2 = index
                    elif isinstance(index, list):
                        z0_1d = z0[i,index]
                        index2 = index[np.argmin(z0_1d)]
                    nearest = np.argmin(np.abs(sim[i,index2,:] - z0[i,index2]*(1-conv)))

                    # Extend simulation time if conversion is not reached within current time grid
                    if np.abs(sim[i,index2,nearest]/z0[i,index2] - (1-conv)) < error: 
                        t_end = t[i,nearest]
                    elif nearest != point-1:
                        t_end = t[i,nearest]
                    else: 
                        t_end = np.max(t[i,:]) * conv / (1-np.min(sim[i,index2,:])/z0[i,index2]) *amp
                        
                    t[i,:] = np.linspace(0,t_end,point)
                    
                # Recompute simulation after updating time grid
                self.t = t
                self.simulate()
                sim = self.sim
     
    def save_data(self, path: str, init_conc=False) -> None:
        """
        Save simulated (noisy) concentration data and the original reaction mechanism to disk.

        For each initial condition, a CSV file named with a zero-padded index (e.g., 0000.csv)
        is written under `path`.  The first column is time; subsequent columns are
        concentrations of the known species.  Metadata (mechanism name, species names,
        noise level, etc.) and the stoichiometry/rate-constant table (lrk.csv) are saved
        under `path/original_model/`.

        Parameters
        ----------
        path      : str  – output directory
        init_conc : bool – reserved parameter (not currently used)
        """
        nobs = self.nobs
        nknown = self.nknown

        dobs = self.d[:,:nknown,:]
        # Species in the range [nobs, nknown) are known only at t=0 (initial concentration
        # is given, but not measured over time).  Fill their time series with the t=0 value.
        dobs[:, nobs:nknown, :] = dobs[:, nobs:nknown, 0][:, :, np.newaxis]
        dname = []
        
        self._save_makedirs(path)

        # Save simulated concentration data
        data = np.insert(dobs, obj=0, values=self.t, axis=1)
        header = ",".join(["time"] + self.chemformula[:nknown])
        for i in range(data.shape[0]):
            dname.append(str(i).zfill(4))
            fname = os.path.join(path, str(i).zfill(4) + ".csv")
            np.savetxt(fname, data[i,:,:].T, delimiter=',', fmt='%.5e', header=header, comments='# ')
        

        # Save metadata of the original reaction mechanism
        path2 = path + "/original_model"
        self._save_makedirs(path2)
        info = {"mechanism name": self.name,
                "chemformula": self.chemformula,
                "number of observed species": self.nobs,
                "number of known species": self.nknown,
                "noise level": self.noise_level,
                "noise seed": int(self.noise_seed),
               }
        fname = os.path.join(path2, "info.json")
        with open(fname, "w") as file:
            json.dump(info, file)

        lrk = np.hstack([self.l, self.r, self.k.reshape(-1, 1)])
        np.savetxt(os.path.join(path2, "lrk.csv"), lrk, delimiter=",", fmt='%.5e')
        
    def add_noise(self, scale, seed):
        """
        Add multiplicative Gaussian noise to the simulated concentrations.

        The noisy data are stored in self.d.

        Parameters
        ----------
        scale : float – relative noise standard deviation (e.g., 0.05 for 5%)
        seed  : int   – random seed for noise generation
        """
        self.noise_level = scale
        self.noise_seed = seed
        rng = np.random.default_rng(seed=seed)
        size = self.sim.shape
        
        normal_noise = rng.normal(loc=0, scale=scale, size=size)
        self.d = self.sim * (1+normal_noise)
        self.d[:,:,0] = self.sim[:,:,0]  # Keep t=0 noise-free (initial conditions are exact)

    def load_mechanism(self, mec):
        """
        Initialize the model from a Mechanism dataclass instance.

        Copies stoichiometry matrices, initial conditions, species names,
        and observable/known species counts from `mec` into this object.

        Parameters
        ----------
        mec : Mechanism – reaction mechanism dataclass defined in artificial.py
        """
        self.l, self.r, self.z0 = mec.l, mec.r, mec.z0
        self.name, self.chemformula = mec.name, mec.chemformula
        self.nobs, self.nknown = mec.nobs, mec.nknown
        self.k_list = mec.k_list