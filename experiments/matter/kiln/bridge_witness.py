"""Two fixed sheets with equal vertical conductance and unequal shear stiffness."""
from fractions import Fraction as Q
import json
from math import isclose
from pathlib import Path

from core import World
from samples import crystal, stiffness
from sheet import network_conductance

N = 7


def sheet(cuts):
    grid = crystal(N, N)
    links = World(grid, 1, bonded=True).b
    for x, y in cuts:
        links[2*(N*y+x)] = 0
    return World(grid, 1, bonded=links)


def bars(w):
    horizontal, vertical = w.adjacency()
    # Every node reaches the intact top row by its column. The potential
    # (6-y)/6 balances each interior site, irrespective of horizontal cuts.
    assert vertical.all() and horizontal[0].all() and horizontal[-1].all()
    rods = [(int(w.i[e]), int(w.j[e])) for e in w.b.nonzero()[0]]
    braces = []
    for p in (w.z == 3).nonzero()[0]:
        y, x = divmod(int(p), N)
        for a in (x-1, x):
            if 0 <= a < N-1 and horizontal[y, a]:
                for b in (y-1, y):
                    if 0 <= b < N-1 and vertical[b, x]:
                        # Connect the two neighbours of this locked corner.
                        braces.append((N*y+2*a+1-x, N*(2*b+1-y)+x))
    return rods, braces


def solve(matrix):
    """Exact elimination of a positive semidefinite system with consistent RHS."""
    n = len(matrix)
    u = [Q(0)]*n
    for i, row in enumerate(matrix):
        if not row[i]:  # Zero pivot implies a zero remaining row. Choose u_i = 0.
            assert not any(row[i:])
            continue
        for other in matrix[i+1:]:
            if other[i]:
                factor = Q(other[i], row[i])
                for j in range(i, n+1):
                    if row[j]:
                        other[j] -= factor*row[j]
    for i in reversed(range(n)):
        row = matrix[i]
        if row[i]:
            u[i] = (row[-1]-sum(row[j]*u[j] for j in range(i+1, n)))/row[i]
    return u


def shear(edges):
    # Twice the energy has integral weights 2 for axial rods and 1 for
    # diagonals when projected on the unnormalised edge vectors.
    n = 2*N*(N-2)
    matrix = [[0]*(n+1) for _ in range(n)]
    terms = []
    for a, b in edges:
        dx, dy = b%N-a%N, b//N-a//N
        weight = 2//(dx*dx+dy*dy)
        coeff = {2*(p-N)+axis: sign*d for p, sign in ((a, 1), (b, -1))
                 for axis, d in enumerate((dx, dy)) if d and N <= p < N*(N-1)}
        offset = Q(dx*((a < N)-(a >= N*(N-1))-(b < N)+(b >= N*(N-1))), 2)
        terms.append((weight, coeff, offset))
        for i, c in coeff.items():
            for j, d in coeff.items():
                matrix[i][j] += weight*c*d
            matrix[i][-1] -= weight*c*offset
    u = solve(matrix)
    k = sum(weight*(offset+sum(c*u[i] for i, c in coeff.items()))**2
            for weight, coeff, offset in terms)/2
    field = [Q(1, 2), 0]*N + u + [Q(-1, 2), 0]*N
    # Translate the centred solution to the boundary convention of elastic.py.
    return k, [[float(x+Q(1, 2)), float(y)] for x, y in zip(field[::2], field[1::2])]


def measure(cuts):
    w = sheet(cuts)
    rods, braces = bars(w)
    assert isclose(network_conductance(*w.adjacency()), N/(N-1), rel_tol=1e-12)
    k, field = shear(rods+braces)
    assert isclose(float(k), stiffness(w), rel_tol=0, abs_tol=1e-10)
    return k, dict(cuts=cuts, bars=rods, braces=braces, u=field,
                   k=float(k), k_exact=str(k))


def main():
    full, ref = measure([])
    assert full == Q(4736, 13161)
    assert len(ref['bars']) == 84 and len(ref['braces']) == 36
    cases = []
    values = []
    for mask in range(64):
        cuts = [(x, 4 if mask & (1 << x) else 2) for x in range(N-1)]
        k, record = measure(cuts)
        assert len(record['bars']) == 78 and len(record['braces']) == 24
        record.update(relative_k=float(k/full), relative_k_exact=str(k/full))
        cases.append(record)
        values.append(k)

    balanced = [m for m in range(64) if m.bit_count() == 3]
    preset = max(balanced, key=values.__getitem__)
    best = values[preset]
    assert len(balanced) == 20 and values[0] == values[63] == 0 < best < full
    assert best == Q(125718439658441, 665091631208415)
    assert isclose(float(best/full), 0.5252846312322291, rel_tol=1e-14)
    g = Q(N, N-1)
    result = dict(coordinates="i=7*y+x, x right, y down. Cuts are left endpoints [x,y].",
                  displacement="u[i]=[dx,dy]. Top (1,0), bottom (0,0).",
                  mask="Bit x set means cut at y=4, otherwise y=2.",
                  grid=crystal(N, N).tolist(), heat_per_node=0,
                  G=float(g), G_exact=str(g), full=float(full), reference=ref,
                  preset=preset, cases=cases)
    path = Path(__file__).parent/'results'/'bridge_witness.json'
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, separators=(',', ':'))+'\n', encoding='utf-8')
    print(f"mask={preset}, K={best}, K/full={float(best/full)}, G={g}")


if __name__ == '__main__':
    main()
