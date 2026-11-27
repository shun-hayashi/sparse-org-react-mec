import numpy as np
import numba as nb
from numba import types
from numbalsoda import lsoda, address_as_void_pointer

# C-compatible struct layout used to pass array metadata (pointer + shape)
# to the Numba cfunc that evaluates the ODE right-hand side.
# Each array is represented by its memory address (int64) and its dimensions.
args_dtype_cr = types.Record.make_c_struct([
                    ('address_l', types.int64),   # pointer to reactant stoichiometry matrix l
                    ('len_l_0', types.int64),      # number of reactions (rows of l)
                    ('len_l_1', types.int64),      # number of species (columns of l)
                    ('address_r', types.int64),    # pointer to product stoichiometry matrix r
                    ('len_r_0', types.int64),
                    ('len_r_1', types.int64),
                    ('address_x', types.int64),    # pointer to transformed rate constants x
                    ('len_x', types.int64),
                    ('address_alpha', types.int64),# pointer to softplus scale parameter alpha
                    ('len_alpha', types.int64),
])


def cr_log(t, z_, dz_, l, r, x, alpha):
    """
    ODE right-hand side for mass-action kinetics using transformed rate constants.

    Rate constants are stored as x = log10(k/alpha + 1), so k = (10^x - 1)*alpha.
    This log-space parameterization keeps k non-negative throughout optimization.

    Parameters
    ----------
    t     : float         – current time (unused; required by the integrator API)
    z_    : pointer       – current concentrations (length n_species)
    dz_   : pointer       – output buffer for dz/dt (length n_species)
    l     : np.ndarray    – reactant stoichiometry, shape (n_reactions, n_species)
    r     : np.ndarray    – product stoichiometry,  shape (n_reactions, n_species)
    x     : np.ndarray    – transformed rate constants, shape (n_reactions,)
    alpha : np.ndarray    – softplus scale, shape (1,)
    """
    z = nb.carray(z_, l.shape[1])
    dz = nb.carray(dz_, l.shape[1])
    temp = np.zeros(l.shape[1])
    for j in range(x.shape[0]):
        # k_j = (10^x_j - 1) * alpha;  flux_j = k_j * prod_i(z_i^l_{ji})
        temp += (10**x[j]-1) * alpha[0] * np.prod(np.power(z, l[j,:]))*(r[j,:]-l[j,:])
    for i in range(dz.shape[0]):
        dz[i] = temp[i]

# This function was created by modifying the code found in the numbalsoda documentation:
# https://github.com/Nicholaswogan/numbalsoda/blob/main/passing_data_to_rhs_function.ipynb
def create_jit_cr(cr, args_dtype):
    jitted_cr = nb.njit(cr)
    @nb.cfunc(types.void(types.double,
             types.CPointer(types.double),
             types.CPointer(types.double),
             types.CPointer(args_dtype)))
    def wrapped(t, u, du, user_data_p):
        # unpack p and arr from user_data_p
        user_data = nb.carray(user_data_p, 1)
        len_l_0 = user_data[0].len_l_0
        len_l_1 = user_data[0].len_l_1
        l = nb.carray(address_as_void_pointer(user_data[0].address_l),(len_l_0, len_l_1), dtype=np.float64)
        len_r_0 = user_data[0].len_r_0
        len_r_1 = user_data[0].len_r_1
        r = nb.carray(address_as_void_pointer(user_data[0].address_r),(len_r_0, len_r_1), dtype=np.float64)
        len_x = user_data[0].len_x
        x = nb.carray(address_as_void_pointer(user_data[0].address_x),(len_x,), dtype=np.float64)
        len_alpha = user_data[0].len_alpha
        alpha = nb.carray(address_as_void_pointer(user_data[0].address_alpha),(len_alpha,), dtype=np.float64)
        # then we call the jitted rhs function, passing in data
        jitted_cr(t, u, du, l, r, x, alpha) 
    return wrapped

@nb.njit(parallel = True)
def loss_log(x, funcptr_cr, l, r, alpha, t, d, z0_full, lam):
    """
    Compute the regularized MRSE loss over all initial conditions in parallel.

    Each initial condition is integrated independently using numbalsoda (LSODA),
    enabling parallelization with Numba's prange.  The loss is:

        L = mean_i [ RSS_i / TSS_i ] + lam * sum(x)

    where RSS is the residual sum of squares, TSS is the total sum of squares,
    and the L1 penalty lam * sum(x) encourages sparsity in x (and hence in k).

    Parameters
    ----------
    x          : np.ndarray – transformed rate constants, shape (n_reactions,)
    funcptr_cr : int        – raw function pointer to the cfunc ODE right-hand side
    l, r       : np.ndarray – stoichiometry matrices, shape (n_reactions, n_species)
    alpha      : np.ndarray – softplus scale, shape (1,)
    t          : np.ndarray – time points, shape (n_init, n_time)
    d          : np.ndarray – measured concentrations, shape (n_init, n_obs, n_time)
    z0_full    : np.ndarray – initial conditions (incl. untraceable species), shape (n_init, n_species)
    lam        : float      – L1 regularization weight

    Returns
    -------
    loss : float
    """
    # Pack array pointers and shapes into the struct expected by the cfunc.
    args_cr = np.array((l.ctypes.data,
                 l.shape[0],
                 l.shape[1],
                 r.ctypes.data,
                 r.shape[0],
                 r.shape[1],
                 x.ctypes.data,
                 x.shape[0],
                alpha.ctypes.data,
                 alpha.shape[0],
                 ),dtype="int64")

    sol = np.empty((d.shape[0], l.shape[1], d.shape[2]), dtype = 'float64')
    usol = np.empty((d.shape[2], l.shape[1]), dtype = 'float64')
    t_eval = np.empty(t.shape[1], dtype = 'float64')
    success = True
    loss: float = 0.0
    residual = np.empty(d.shape[0], dtype = 'float64')

    for i in nb.prange(d.shape[0]):
        t_eval = t[i,:].astype('float64')
        usol, success = lsoda(funcptr_cr, z0_full[i, :], t_eval, data = args_cr)
        sol[i,:,:] = usol.T
        # Normalized residual (MRSE) for this initial condition.
        residual[i] = np.sum((d[i,:,:] - sol[i,:d.shape[1],:])**2) / np.sum((d[i,:,:]-np.mean(d[i,:,:]))**2)

    loss = 1/residual.size * np.sum(residual) + lam * np.sum(x)
    return loss
