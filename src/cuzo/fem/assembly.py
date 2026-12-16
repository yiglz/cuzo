"""Sparse global assembly: element matrices → COO triplets → one CSC matrix, vectorised over all elements."""

import numpy as np
import scipy.sparse as sp


def assemble(n_dofs: int, elements: np.ndarray, ke: np.ndarray) -> sp.csc_matrix:
    """Sum the (m, k, k) element matrices into an (n, n) sparse matrix; duplicates are added."""
    k = elements.shape[1]
    rows = np.repeat(elements, k, axis=1).ravel()
    cols = np.tile(elements, (1, k)).ravel()
    return sp.coo_matrix((ke.reshape(-1), (rows, cols)), shape=(n_dofs, n_dofs)).tocsc()
