"""Linear shear of a square lattice of hinged bars."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve


def shear(q, locks) -> float:
    """Return the minimum squared bar extension for unit top displacement.

    Rows run downwards. Bottom and top have prescribed displacements (0,0)
    and (1,0). A tiny diagonal shift selects a solution for free mechanisms.
    Only bar extensions contribute to K. For 12–16 cell samples treat K
    below 1e-10 as numerically zero.
    """
    q = np.asarray(q)
    locks = np.asarray(locks, dtype=bool)
    if q.ndim != 2 or q.shape != locks.shape or q.shape[0] < 2 or not q.shape[1]:
        raise ValueError("expected matching grids with at least two rows and one column")
    h, w = q.shape
    horizontal = q[:, :-1] * q[:, 1:] == -1
    vertical = q[:-1] * q[1:] == -1
    return network_shear(horizontal, vertical, locks)


def network_shear(horizontal, vertical, locks):
    """Use the actual occupied edges, including partially bonded sheets."""
    h, w = locks.shape
    if horizontal.shape != (h,w-1) or vertical.shape != (h-1,w):
        raise ValueError("inconsistent edge masks")
    # Each locked corner braces the opposite diagonal of its cell.
    tl = locks[:-1, :-1] & horizontal[:-1] & vertical[:, :-1]
    tr = locks[:-1, 1:] & horizontal[:-1] & vertical[:, 1:]
    bl = locks[1:, :-1] & horizontal[1:] & vertical[:, :-1]
    br = locks[1:, 1:] & horizontal[1:] & vertical[:, 1:]
    if not (tl | tr | bl | br).any():
        return 0.0

    nodes = np.arange(h * w).reshape(h, w)
    cell = nodes[:-1, :-1]
    right = nodes[:, :-1][horizontal]
    down = nodes[:-1][vertical]
    # Duplicate rows add stiffness when both corners brace the same bar.
    se = np.concatenate((cell[tr], cell[bl]))
    sw = np.concatenate((cell[tl], cell[br])) + 1
    i = np.concatenate((right, down, se, sw))
    j = np.concatenate((right + 1, down + w, se + w + 1, sw + w - 1))
    dx, dy = j % w - i % w, j // w - i // w
    direction = np.column_stack((dx, dy)) / np.hypot(dx, dy)[:, None]

    # One row per bar, two displacement columns per node.
    columns = np.column_stack((2*i, 2*i+1, 2*j, 2*j+1))
    coeff = np.hstack((direction, -direction))
    bars = csr_matrix((coeff.ravel(), columns.ravel(), np.arange(0, 4*i.size+1, 4)),
                      shape=(i.size, 2*h*w))
    bars.eliminate_zeros()
    extension = direction[:, 0] * ((i < w).astype(float) - (j < w))
    if h > 2:
        free = bars[:, 2*w:-2*w]
        stiffness = free.T @ free
        stiffness.setdiag(stiffness.diagonal() + 1e-12)
        u = spsolve(stiffness, -(free.T @ extension))
        extension += free @ u
    return float(extension @ extension)
