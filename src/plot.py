import numpy as np
import matplotlib.pyplot as plt

def plot(ck, index=None, ncol=4, savename=None) -> None:
    """
    Plot measured concentration data and simulated trajectories for a ChemKinetics object.

    Parameters
    ----------
    ck       : ChemKinetics  – model object containing d, sim, t, z0, and chemformula
    index    : None | int | list/np.ndarray
        Which experiments to plot.  None plots all; an int selects a single experiment;
        a list/array selects multiple experiments.
    ncol     : int  – maximum number of columns in the subplot grid (default 4)
    savename : str or None  – if given, the figure is saved to this path at 300 dpi
    """
    # Initialize full datasets if not already set
    if ck.d_all is None:
        ck.d_all = ck.d
        ck.sim_all = ck.sim
        ck.t_all = ck.t
        ck.z0_all = ck.z0

    # =========================
    # Data selection logic
    # =========================
    if index is None:
        # Use all data
        d = ck.d_all
        sim = ck.sim_all
        t = ck.t_all
        z0 = ck.z0_all

    elif isinstance(index, int):
        # Single index -> keep dimension (1, ...)
        d = ck.d_all[index:index+1, :, :]
        sim = ck.sim_all[index:index+1, :, :] if ck.sim_all is not None else None
        t = ck.t_all[index:index+1, :]
        z0 = ck.z0_all[index:index+1, :]

    elif isinstance(index, (list, np.ndarray)):
        # Multiple indices
        d = ck.d_all[index, :, :]
        sim = ck.sim_all[index, :, :] if ck.sim_all is not None else None
        t = ck.t_all[index, :]
        z0 = ck.z0_all[index, :]

    # =========================
    # Titles representing initial concentrations
    # =========================
    def format_val(x):
        """Format a single float for use in subplot titles (initial concentration labels)."""
        # If integer → no decimal
        if np.isclose(x, int(x)):
            xi = int(x)
            # Large integer → scientific notation
            if abs(xi) >= 1e5:
                return f"{xi:.1e}".replace("e+0", "e").replace("e+", "e")
            else:
                return f"{xi}"
        # Small number → 2 significant digits
        elif abs(x) < 1e-2:
            return f"{x:.2g}"
        # Otherwise → 2 decimal places
        else:
            return f"{x:.2f}"

    title = []
    for i in range(z0.shape[0]):
        _title = "(" + ', '.join(format_val(x) for x in z0[i,:]) + ")"
        title.append(_title)

    # =========================
    # Colors
    # =========================
    nobs = ck.d_all.shape[1]
    cmap = plt.get_cmap('viridis')
    color1 = ["r", "g", "b"] + [cmap(i / nobs) for i in range(nobs)]

    if sim is not None:
        extra = sim.shape[1] - nobs
        color2 = color1[:nobs] + [str(i/(extra)*0.5+0.5) for i in range(extra)] if extra > 0 else color1[:nobs]

    # =========================
    # Labels
    # =========================
    label = None
    if ck.chemformula is not None:
        label = ck.chemformula.copy()

    if sim is not None:
        rest = sim.shape[1] - len(label)
        for i in range(rest):
            label.append(f"{i+1:02}")

    # =========================
    # Figure layout
    # =========================
    rows_count = int(d.shape[0]-1)//ncol + 1
    cols_count = min(int(d.shape[0]), ncol)
    width = min(2.5 * d.shape[0], 10)
    height = 2.5 * rows_count + 1.5

    fig = plt.figure(figsize=(width, height))
    axes = []

    for i in range(d.shape[0]):
        axes.append(fig.add_subplot(rows_count, cols_count, i+1))
        plt.title(title[i])

        # Plot simulation data
        if sim is not None:
            for j in range(min(4, sim.shape[1])):
                _label = "sim (" + label[j] + ")"
                axes[i].plot(t[i,:], sim[i,j,:],
                             label=_label, color=color2[j], lw=2, alpha=0.7)

        # Plot observed data
        if d is not None:
            for j in range(d.shape[1]):
                _label = "d (" + label[j]+ ")"
                axes[i].scatter(t[i,:], d[i,j,:],
                                label=_label, color=color1[j], s=10)

            axes[i].set_ylim(0, d[i,:,:].max()*1.05)

        axes[i].set_ylabel("conc")
        axes[i].set_xlabel("time")

    # =========================
    # Legend
    # =========================
    handles0, labels0 = axes[0].get_legend_handles_labels()

    ncol_legend = 8 
    n = len(handles0)
    nrow = int(np.ceil(n / ncol_legend))

    # Reorder handles/labels to row-major order
    order = []
    for col in range(ncol_legend):
        for row in range(nrow):
            idx = row * ncol_legend + col
            if idx < n:
                order.append(idx)

    handles = [handles0[i] for i in order]
    labels = [labels0[i] for i in order]

    legendtitle = "init conc: (" + ', '.join(label[:z0.shape[1]]) + ")"

    leg = fig.legend(handles, labels, ncol=ncol_legend, loc='lower center',
                 borderaxespad=0, title=legendtitle,
                 bbox_to_anchor=(0.5, 0.01))

    leg.get_frame().set_facecolor('none')
    leg.get_frame().set_edgecolor('none')

    # =========================
    # Layout adjustment
    # =========================
    fig.subplots_adjust(wspace=0.5, hspace=0.5)
    bottom = 1.5 / height
    fig.subplots_adjust(left=0.07, right=0.98, bottom=bottom, top=0.98)
    
    # =========================
    # Save figure (optional)
    # =========================
    if savename is not None:
        fig.savefig(savename, dpi=300, transparent=True, bbox_inches="tight")
