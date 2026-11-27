import numpy as np
from itertools import combinations_with_replacement
import itertools

def lr_all(n, n_body):
    """
    Enumerate all possible reactant/product stoichiometry pairs for n species.

    Generates every combination with replacement of species indices up to total
    stoichiometric coefficient n_body, splits the result into left-hand side (l)
    and right-hand side (r) matrices, and removes reactions where l == r (no net change).

    Parameters
    ----------
    n      : int – number of chemical species
    n_body : int – maximum total stoichiometric coefficient on each side

    Returns
    -------
    l, r : np.ndarray, shape (n_reactions, n_species) – stoichiometry matrices
    """
    comb = []
    for i in range(n_body):
        comb = comb + list(combinations_with_replacement(range(2*n),i+1))
    lr = np.empty((len(comb), 2*n))
    for i in range(lr.shape[0]):
        for j in range(lr.shape[1]):
            lr[i,j] = comb[i].count(j)
    l = lr[:,:n]
    r = lr[:,n:]

    lr_index = np.empty(0)
    for i in range(l.shape[0]):
        if np.array_equal(l[i,:], r[i,:]): # Left-hand side and right-hand side are identical
            lr_index = np.append(lr_index, i)
    lr_index = [int(i) for i in lr_index]
    l = np.delete(l, lr_index, axis=0)
    r = np.delete(r, lr_index, axis=0)
    return l, r

def generate_full_lr(_conservation, max_lhs=2, n_body=5, max_weight=None, delete_same=True):
    """
    Generate the candidate reaction set that satisfies conservation constraints.

    Starting from all possible stoichiometry pairs (via lr_all), reactions are
    removed if they violate mass conservation, exceed the maximum reactant count,
    contain the same species on both sides (optional), or exceed the weight limit.

    Parameters
    ----------
    _conservation : array-like, shape (n_constraints, n_species)
        Conservation matrix; each row defines one conserved quantity
        (e.g., atom counts).  A reaction is valid only if
        sum(l * conservation[j]) == sum(r * conservation[j]) for all j.
    max_lhs    : int          – maximum number of reactant molecules (reaction order)
    n_body     : int          – maximum total stoichiometric coefficient passed to lr_all
    max_weight : int or None  – if set, reactions whose LHS total weight exceeds this
                                value are discarded (weight = sum of conservation rows)
    delete_same : bool        – if True, remove reactions where the same species
                                appears on both sides

    Returns
    -------
    l, r : np.ndarray, shape (n_reactions, n_species)
    """
    conservation = np.array(_conservation)
    l, r = lr_all(conservation.shape[1], n_body)

    lr_index = np.empty(0)
    for i in range(l.shape[0]):
        for j in range(conservation.shape[0]): # Mass conservation
            if np.sum(l[i,:]*conservation[j]) != np.sum(r[i,:]*conservation[j]):
                lr_index = np.append(lr_index, i) 
        if delete_same == True:
            if np.sum(l[i,:]*r[i,:]) != 0: # If the same compound appears in both LHS and RHS
                lr_index = np.append(lr_index, i)
        if max_weight is not None:
            weight = np.sum(conservation, axis=0)
            if np.sum(l[i,:]*weight) > max_weight: # Remove reactions that exceed the allowed total weight (e.g., number of atoms or functional groups)
                lr_index = np.append(lr_index, i)
        if np.sum(l[i,:]) > max_lhs: # Limit the number of species on the LHS (up to max_lhs)
            lr_index = np.append(lr_index, i) 
    lr_index = [int(i) for i in lr_index]
    l = np.delete(l, lr_index, axis=0)
    r = np.delete(r, lr_index, axis=0)
    
    return l, r

