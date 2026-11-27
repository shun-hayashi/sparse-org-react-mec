import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import re
import shutil
import glob
from matplotlib.ticker import MultipleLocator

def analyze_literature_data_simple(ck, savepath, alpha=1e-3, lam_init=1e-12, lam_start=1e-6, lam_end=1e-0, lam_amp=10, seq=False, refine=True, adaptive=True, neq_finetune=None):
    """
    Run a lambda scan for a single dataset without intermediate (untraceable) species.

    Parameters
    ----------
    ck           : ChemKinetics – model object with data and candidate reactions already set
    savepath     : str          – output directory for results
    alpha        : float        – softplus scale for the k <-> x transformation
    lam_init     : float        – regularization for the initial warm-start run
    lam_start    : float        – first lambda value in the scan
    lam_end      : float        – scan stops when lambda exceeds this value
    lam_amp      : float        – multiplicative step size for lambda
    seq          : bool         – if True, each sweep step continues from the previous reaction mechanism
    refine       : bool         – if True, run a lam=0 refinement pass after each optimization step
    adaptive     : bool         – use StatusManager for adaptive step control
    neq_finetune : int or None  – number of reactions at which fine-tuning begins in scan_lambda
    """
    ck.alpha = float(alpha)
    ck.set_train_data_all()
    ck.set_savepath(savepath)
    ck.print_chem_equation()
    
    ck.scan_lambda(lam_init=lam_init, lam_start=lam_start, lam_end=lam_end, lam_amp=lam_amp, seq=seq, refine=refine, adaptive=adaptive, neq_finetune=neq_finetune)

def analyze_literature_data(ck, savefolder, chemformula_list, conservation_list, comb, max_lhs=2, n_body=5, max_weight=3, alpha=1e-3, lam_init=1e-12, lam_start=1e-6, lam_end=1e-0, lam_amp=10, seq=False, refine=True, adaptive=True, neq_finetune=None):
    """
    Analyze all combinations of intermediate (untraceable) species and run a lambda scan for each.

    For each combination in `comb`, the model is extended with the corresponding
    intermediate species, candidate reactions are enumerated, and scan_lambda is run.
    A summary CSV is generated at the end.

    Parameters
    ----------
    ck                : ChemKinetics    – model with known-species data already loaded
    savefolder        : str             – root output directory; one subdirectory per combination
    chemformula_list  : list of str     – names of all candidate intermediate species
    conservation_list : list of lists   – conservation amounts for each intermediate species
    comb              : iterable        – each element is a list of indices into chemformula_list
                                          defining one subset of intermediates to include
    max_lhs           : int             – maximum reactant count per reaction
    n_body            : int             – maximum total stoichiometric coefficient
    max_weight        : int             – maximum LHS weight passed to generate_full_lr
    alpha             : float           – softplus scale for the k <-> x transformation
    lam_init          : float           – regularization for the initial warm-start run
    lam_start         : float           – first lambda value in the scan
    lam_end           : float           – scan stops when lambda exceeds this value
    lam_amp           : float           – multiplicative step size for lambda
    seq               : bool            – if True, each step continues from the previous reaction mechanism
    refine            : bool            – if True, run a lam=0 refinement pass after each optimization step
    adaptive          : bool            – use StatusManager for adaptive step control
    neq_finetune      : int or None     – number of reactions at which fine-tuning begins in scan_lambda
    """
    ck.alpha = float(alpha)
    ck.set_train_data_all()
    for i, cols in enumerate(comb):
        intermediate_chemformula = [chemformula_list[j] for j in cols]
        intermediate_conservation = [[row[j] for j in cols] for row in conservation_list]
        
        ck.set_intermediate(intermediate_chemformula, intermediate_conservation)
        ck.generate_full_lr(max_lhs=max_lhs, n_body=n_body, max_weight=max_weight, delete_same=True, delete_direct=True)
        ck.print_chem_equation()
    
        savepath = os.path.join(savefolder, f"{i+1:02d}" + "_" + "_".join([chemformula_list[j] for j in cols]))
        print("savepath:", savepath)
        ck.set_savepath(savepath)
    
        ck.scan_lambda(lam_init=lam_init, lam_start=lam_start, lam_end=lam_end, lam_amp=lam_amp, seq=seq, refine=refine, adaptive=adaptive, neq_finetune=neq_finetune)

    generate_summary(savefolder)

def generate_summary(savefolder):
    """Aggregate the best-BIC model from each intermediate-species subfolder into a single summary CSV."""
    summary_list = []

    def sort_key(x):
        m = re.match(r"(\d+)", x)
        if m:
            return (int(m.group()), x)
        else:
            return (9999, x)
    
    # === Collect "best" rows from each folder ===
    for folder in sorted(os.listdir(savefolder), key=sort_key):
        subdir = os.path.join(savefolder, folder)
        result_path = os.path.join(subdir, "result.csv")
    
        if os.path.isdir(subdir) and os.path.exists(result_path):
            df = pd.read_csv(result_path, dtype={"filename": str})
    
            if "comment" in df.columns and "BIC" in df.columns:
                best_rows = df[df["comment"].isin(["best_BIC"])].copy()
                if not best_rows.empty:
                    best_rows["comment"] = folder  # Replace comment with folder name to track source
                    summary_list.append(best_rows)

    # === Merge and process summary ===
    if summary_list:
        summary_df = pd.concat(summary_list, ignore_index=True)
    
        # Sort by the numeric prefix of the folder name (e.g., "01_AC")
        summary_df["sort_key"] = summary_df["comment"].apply(
            lambda x: int(re.match(r"(\d+)", x).group()) if re.match(r"(\d+)", x) else 9999
        )
        summary_df = summary_df.sort_values("sort_key").drop(columns="sort_key")
        
        # Select the globally best model based on minimum BIC
        best_bic_row = summary_df.loc[summary_df["BIC"].idxmin()].copy()
    
        # Extract original folder name and assign it to the comment field
        foldername = best_bic_row["comment"] 
        filename = best_bic_row["filename"]
        filename2 = "best_BIC"
        best_bic_row["filename"] = filename2
        best_bic_row["comment"] = foldername
    
        summary_df = pd.concat([summary_df, pd.DataFrame([best_bic_row])], ignore_index=True)
    
        source_folder = os.path.join(savefolder, foldername)
        summary_folder = os.path.join(savefolder, "summary")
        os.makedirs(summary_folder, exist_ok=True)

        summary_path = os.path.join(summary_folder, "summary.csv")
        summary_df.to_csv(summary_path, index=False)
        print(f"Saved summary to: {summary_path}")
        
        # Copy info.json
        info_src = os.path.join(source_folder, "info.json")
        if os.path.exists(info_src):
            shutil.copy(info_src, summary_folder)
            print(f"Copied: info.json → {summary_folder}")
        else:
            print(f"Warning: {info_src} not found.")
        
        # Copy filename.csv as best_BIC.csv
        csv_src = os.path.join(source_folder, f"{filename}.csv")
        csv_dst = os.path.join(summary_folder, filename2+".csv")
        
        if os.path.exists(csv_src):
            shutil.copy(csv_src, csv_dst)
            print(f"Copied: {csv_src} → {csv_dst}")
        else:
            print(f"Warning: {csv_src} not found.")
            
                
    else:
        print("No 'best' entries found in any result.csv.")
    
def plot_results(savefolder, savename=None, show_label=True):
    """
    Plot BIC and MRSE versus number of reactions for all intermediate-species combinations.

    Reads `result.csv` from each subdirectory of `savefolder` (skipping "summary"),
    extracts rows tagged as "refine", and draws two stacked subplots sharing the
    x-axis (number of reactions): BIC on top and MRSE on the bottom.

    Parameters
    ----------
    savefolder : str        – root directory containing per-combination result subdirectories
    savename   : str or None – if given, the figure is saved to this path at 300 dpi
    show_label : bool        – if True, draw a legend identifying each combination
    """
    width = 5
    height = 4

    rows = []

    # Collect data
    for csv_path in glob.glob(savefolder + "/*/result.csv"):
        folder = os.path.basename(os.path.dirname(csv_path))

        if folder == "summary":
            continue

        df = pd.read_csv(csv_path)
        df_refine = df[df["comment"] == "refine"]

        for _, r in df_refine.iterrows():
            rows.append({
                "folder": folder,
                "lam": np.log10(r["lam"]),
                "num_eq": r["num_eq"],
                "MRSE_train": r["MRSE_train"],
                "BIC": r["BIC"]
            })

    summary_df = pd.DataFrame(rows)

    # Create subplots (2 rows)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(width, height), sharex=True)

    # BIC plot
    for folder, g in summary_df.groupby("folder"):
        g = g.sort_values("num_eq")
        ax1.plot(g["num_eq"], g["BIC"], marker="o", label=folder)

    ax1.set_ylabel("BIC")
    ax1.xaxis.set_minor_locator(MultipleLocator(1))

    # MRSE plot
    for folder, g in summary_df.groupby("folder"):
        g = g.sort_values("num_eq")
        ax2.plot(g["num_eq"], g["MRSE_train"], marker="s", label=folder)

    ax2.set_ylabel("MRSE")
    ax2.xaxis.set_minor_locator(MultipleLocator(1))

    # Set y-axis limits for MRSE
    ymax = min(summary_df["MRSE_train"].max() + 0.001, 0.02)
    ax2.set_ylim(bottom=0.0, top=ymax)

    # Shared x-axis label
    ax2.set_xlabel(r"$N_{\mathrm{step}}$")

    # Single legend (centered between plots)
    if show_label:
        handles, labels = ax1.get_legend_handles_labels()

        leg = fig.legend(
            handles,
            labels,
            loc="center",
            bbox_to_anchor=(0.8, 0.5),
            ncol=1
        )

        leg.get_frame().set_facecolor('none')
        leg.get_frame().set_edgecolor('none')

    # Layout adjustment
    fig.subplots_adjust(right=0.6)
    fig.tight_layout(rect=[0, 0, 0.6, 1])

    # Save figure (optional)
    if savename is not None:
        fig.savefig(savename, dpi=300, transparent=True, bbox_inches="tight")

    plt.show()