#!/usr/bin/env python3
"""
Adjoint Optimization for Shape Filling on a 3D Hexagonal Lattice
=================================================================
Implements the full pipeline:

  § 1  Direction system & Cartesian map
  § 2  HexShape  – target voxel set
  § 3  Sub-structures & shape-specific library
  § 4  Spring-lattice FEM (3-DOF/node, SIMP)
  § 5  Admissibility pruning  →  set A
  § 6  Adjoint optimisation loop (OC + λ sparsity, p-continuation)
  § 7  Greedy exact-cover binary recovery
  § 8  Connectivity-JSON output  {"Mk": {direction: ["Mj","STD"], …}}
  § 9  Tile file export  (dummy_shape.json format, one file per tile)
  § 10 Built-in example shapes
  § 11 CLI / main

Interface-count constraint
--------------------------
A sub-structure may span at most 2 interfaces in every cube-axial
direction (Q, R, S, Z).  With the hex lattice this means each local
neighbourhood Δ is bounded by S=1 (2 planar interfaces per axis) and
Nz=5 (up to 4 vertical interfaces).  Lateral directions (Q, R, S) are
independently constrained to at most 2 bonds per axis, enforced in
build_shape_library.  A single-voxel fallback tile is always available
so every voxel can be covered even in degenerate shapes.

Usage
-----
  python adjoint_hex.py                      # three built-in examples
  python adjoint_hex.py --json shape.json    # from connectivity JSON
  python adjoint_hex.py --json shape.json --lambda 0.02 --n-iter 40 --S 1 --Nz 5
"""

import argparse, itertools, json, os, sys
import numpy as np
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import spsolve
from collections import defaultdict
from typing import Dict, FrozenSet, List, Set, Tuple

# ─────────────────────────────────────────────────────────────────────────────
# § 1  Direction system
# ─────────────────────────────────────────────────────────────────────────────
#  Cube-axial coords: (q, r, z),  s = −q − r  (implicit)
#  6 planar neighbours S1-S6, 2 vertical ZU / ZD

DIRS: Dict[str, Tuple[int, int, int]] = {
    "S1": ( 1,  0,  0), "S2": ( 1, -1,  0), "S3": ( 0, -1,  0),
    "S4": (-1,  0,  0), "S5": (-1,  1,  0), "S6": ( 0,  1,  0),
    "ZU": ( 0,  0,  1), "ZD": ( 0,  0, -1),
}
OPP: Dict[str, str] = {
    "S1": "S4", "S4": "S1", "S2": "S5", "S5": "S2",
    "S3": "S6", "S6": "S3", "ZU": "ZD", "ZD": "ZU",
}

def _cart(dq: int, dr: int, dz: int,
          size: float = 1.0, hz: float = 1.0) -> np.ndarray:
    """Cube-axial offset  →  Cartesian unit vector."""
    v = np.array([size * (3 ** 0.5 * dq + 3 ** 0.5 / 2 * dr),
                  size * 1.5 * dr,
                  hz * dz], dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v

CART: Dict[str, np.ndarray] = {d: _cart(*v) for d, v in DIRS.items()}

Voxel = Tuple[int, int, int]   # (q, r, z)
Pair  = Tuple[int, Voxel]      # (library_index, anchor)


# ─────────────────────────────────────────────────────────────────────────────
# § 2  HexShape
# ─────────────────────────────────────────────────────────────────────────────
class HexShape:
    """Immutable set of (q, r, z) voxels with O(1) lookup and a stable index."""

    def __init__(self, voxels):
        self.voxels: FrozenSet[Voxel] = frozenset(tuple(v) for v in voxels)
        # canonical ordering: z-first, then q, then r
        self.vlist: List[Voxel] = sorted(self.voxels,
                                         key=lambda v: (v[2], v[0], v[1]))
        self.idx:   Dict[Voxel, int] = {v: i for i, v in enumerate(self.vlist)}
        self.N:     int = len(self.vlist)

    def __contains__(self, v) -> bool: return tuple(v) in self.voxels
    def __len__(self)         -> int:  return self.N

    @classmethod
    def from_connectivity(cls, data: dict) -> "HexShape":
        """
        Reconstruct voxel coordinates from a connectivity-JSON dict by BFS.
        The root module is placed at (0, 0, 0); every neighbour is placed
        according to the labelled direction.
        """
        if not data:
            return cls([])
        root   = next(iter(data))
        coords: Dict[str, Voxel] = {root: (0, 0, 0)}
        queue  = [root]
        seen   = {root}
        while queue:
            nd  = queue.pop(0)
            q, r, z = coords[nd]
            for direction, payload in data[nd].items():
                nb = payload[0]          # ["Mj", "STD"]
                if nb not in seen and nb in data:
                    dq, dr, dz   = DIRS[direction]
                    coords[nb]   = (q + dq, r + dr, z + dz)
                    seen.add(nb)
                    queue.append(nb)
        return cls(list(coords.values()))


# ─────────────────────────────────────────────────────────────────────────────
# § 3  Sub-structures & library
# ─────────────────────────────────────────────────────────────────────────────
class Sub:
    """Binary pattern b: Δ → {0,1} on the local lattice."""

    def __init__(self, pattern: Dict[Voxel, int], name: str = ""):
        self.pattern: Dict[Voxel, int] = {tuple(k): int(v)
                                           for k, v in pattern.items()}
        self.name    = name
        self.support: FrozenSet[Voxel] = frozenset(
            k for k, v in self.pattern.items() if v)

    def __call__(self, lc: Voxel) -> int:
        return self.pattern.get(tuple(lc), 0)

    @property
    def vf(self) -> float:
        return len(self.support) / max(len(self.pattern), 1)


def build_delta(S: int = 1, Nz: int = 5) -> List[Voxel]:
    """
    Local Δ lattice:  |q̃|, |r̃|, |s̃| ≤ S  and  0 ≤ z̃ < Nz.
    Default (S=1, Nz=5) → 7 planar × 5 vertical = 35 voxels.

    Δ defines the bounding neighbourhood for candidate sub-structures.
    The lateral interface-count constraint (≤ 2 bonds per Q/R/S axis) is
    enforced separately in build_shape_library.  Nz=5 allows up to
    4 z-transitions per column without violating the lateral constraint.
    """
    return [(q, r, z)
            for q in range(-S, S + 1)
            for r in range(-S, S + 1) if abs(q + r) <= S
            for z in range(Nz)]


def build_library(delta: List[Voxel], S: int = 1, Nz: int = 3) -> List[Sub]:
    """
    Standard 6-element library.
    The *unit* element (support = {(0,0,0)}) is always admissible and serves
    as the exact-cover fallback in binary recovery.
    """
    def mk(name, fn):
        return Sub({v: int(bool(fn(*v))) for v in delta}, name)

    return [
        mk("solid",  lambda q, r, z: True),
        mk("bottom", lambda q, r, z: z == 0),
        mk("top",    lambda q, r, z: z == Nz - 1),
        mk("shell",  lambda q, r, z:
            max(abs(q), abs(r), abs(q + r)) == S or z in (0, Nz - 1)),
        mk("center", lambda q, r, z: q == 0 and r == 0),
        mk("unit",   lambda q, r, z: q == 0 and r == 0 and z == 0),
    ]


# Lateral axis steps (one canonical direction per axis):
#   Q-axis (constant-r lines): (dq=+1, dr= 0)  → S1/S4 bonds
#   R-axis (constant-q lines): (dq= 0, dr=+1)  → S6/S3 bonds
#   S-axis (constant-s lines): (dq=+1, dr=-1)  → S2/S5 bonds
_LATERAL_STEPS: List[Tuple[int, int]] = [(1, 0), (0, 1), (1, -1)]


def _lateral_bond_counts(supp: FrozenSet[Voxel]) -> List[int]:
    """
    Count the total number of undirected lateral bond pairs per axis.

    A bond pair of axis (dq, dr) exists at (q, r, z) iff both (q, r, z)
    and (q+dq, r+dr, z) are in supp.  The count is summed across ALL
    voxels and all z-levels.

    This is the binding "interface" constraint:
      - A 2-column × 2-layer tile has 2 lateral bonds per axis (one per
        z-layer) → admitted at max_lat_bonds = 2.
      - A 2-column × 3-layer tile has 3 lateral bonds → rejected.
      - A flat 7-cell hex disk has 4 Q/R/S bonds (four adjacent pairs each,
        all at z=0) → rejected; it must be split into smaller sub-tiles.

    Returns [Q-bond-count, R-bond-count, S-bond-count].
    """
    return [
        sum(1 for (q, r, z) in supp if (q + dq, r + dr, z) in supp)
        for dq, dr in _LATERAL_STEPS
    ]


def _is_hex_connected(voxels: FrozenSet[Voxel]) -> bool:
    """Return True iff voxels form a single connected component under hex adjacency."""
    if len(voxels) <= 1:
        return True
    start = next(iter(voxels))
    visited = {start}
    stack = [start]
    while stack:
        q, r, z = stack.pop()
        for dq, dr, dz in DIRS.values():
            nb = (q + dq, r + dr, z + dz)
            if nb in voxels and nb not in visited:
                visited.add(nb)
                stack.append(nb)
    return len(visited) == len(voxels)


# Maximum local_sup size for which we enumerate connected proper subsets.
# For |local_sup| ≤ this value, all connected subsets of size 2…|local_sup|-1
# are added to the library so that voxels left over after a large tile is
# placed (e.g. 3 outer hex voxels after the 4-voxel centre tile) still have
# valid multi-voxel candidates.
_MAX_SUBSET_SOURCE: int = 8


def build_shape_library(shape: HexShape, S: int = 1, Nz: int = 5,
                        max_lat_bonds: int = 2,
) -> Tuple[List[Sub], List[Pair]]:
    """
    Shape-specific sub-structure library (§ 3, Interface-count constraint).

    For every anchor v ∈ I and every vertical extent nz ∈ {1, …, Nz} the
    candidate support is
        supp(b^{v,nz}) = { x̃ ∈ Δ(S,nz) : v + x̃ ∈ I }
    A candidate is admitted only if it satisfies the interface-count constraint:
      • At most max_lat_bonds (= 2) undirected bonds in every lateral axis
        (Q, R, S).

    Sweeping nz=1…Nz is necessary because a tile that is too wide or too
    tall accumulates too many lateral bonds.  Example: a 2-column × 3-layer
    tile has 3 R-bonds (rejected); the same anchor at nz=2 gives 2 R-bonds
    (admitted).  A flat 7-cell hex disk has 4 bonds per axis and is rejected;
    its edge anchors produce valid 4-voxel sub-tiles.

    For each admitted local_sup with |local_sup| ≤ _MAX_SUBSET_SOURCE (= 8),
    all connected proper subsets of size ≥ 2 that satisfy the bond constraint
    are also added to the library at the same anchor.  This covers the case
    where a large tile "uses up" a hub voxel (e.g. the hex centre M4), leaving
    outer voxels that are mutually connected but not reachable by any remaining
    full-intersection tile.

    Identical support patterns are deduplicated.  Returns (library, admissible_pairs).
    """
    full_delta = build_delta(S, Nz)   # used for Sub pattern keys (full extent)
    seen: Dict[FrozenSet[Tuple[int, int, int]], int] = {}
    lib:  List[Sub]  = []
    A:    List[Pair] = []
    # Track (local_sup, anchor) pairs already added to avoid duplicates
    added: Set[Tuple[FrozenSet[Tuple[int,int,int]], Voxel]] = set()

    for nz in range(1, Nz + 1):
        delta = build_delta(S, nz)
        for anchor in shape.vlist:
            aq, ar, az = anchor
            local_sup: FrozenSet[Tuple[int, int, int]] = frozenset(
                (lq, lr, lz)
                for lq, lr, lz in delta
                if (aq + lq, ar + lr, az + lz) in shape
            )
            if not local_sup:
                continue
            # ── Interface-count constraint ────────────────────────────────────
            # Reject if any lateral axis carries more than max_lat_bonds bonds.
            # A 2-column × 3-layer tile has 3 R-bonds per axis → rejected.
            # The same anchor with nz=2 gives 2 R-bonds → admitted.
            if any(c > max_lat_bonds for c in _lateral_bond_counts(local_sup)):
                continue
            # ─────────────────────────────────────────────────────────────────
            key = (local_sup, anchor)
            if key in added:
                continue   # this (pattern, anchor) pair already registered
            added.add(key)
            if local_sup not in seen:
                pattern = {tuple(v): int(v in local_sup)
                           for v in full_delta}
                sub = Sub(pattern, name=f"shape_{len(lib)}")
                lib.append(sub)
                seen[local_sup] = len(lib) - 1
            A.append((seen[local_sup], anchor))

            # ── Connected proper sub-tiles ────────────────────────────────────
            # Enumerate all connected subsets of local_sup with size 2 …
            # |local_sup|−1.  This ensures that voxels remaining after a large
            # tile is chosen (e.g. 3 outer hex voxels once the centre is taken)
            # still have valid multi-voxel candidates.  Example: anchor M7
            # yields local_sup = {M3,M4,M6,M7}; the subset {M3,M6,M7} (M4
            # removed) is connected, satisfies ≤ 2 bonds per axis, and is
            # added here so it can be used when M4 is already covered.
            if len(local_sup) <= _MAX_SUBSET_SOURCE:
                vlist = list(local_sup)
                for size in range(2, len(local_sup)):
                    for combo in itertools.combinations(vlist, size):
                        sub_sup = frozenset(combo)
                        if not _is_hex_connected(sub_sup):
                            continue
                        if any(c > max_lat_bonds
                               for c in _lateral_bond_counts(sub_sup)):
                            continue
                        sub_key = (sub_sup, anchor)
                        if sub_key in added:
                            continue
                        added.add(sub_key)
                        if sub_sup not in seen:
                            pattern = {tuple(v): int(v in sub_sup)
                                       for v in full_delta}
                            s = Sub(pattern, name=f"shape_{len(lib)}")
                            lib.append(s)
                            seen[sub_sup] = len(lib) - 1
                        A.append((seen[sub_sup], anchor))
            # ─────────────────────────────────────────────────────────────────

    # ── Single-voxel fallback ─────────────────────────────────────────────────
    # Guarantee that every shape voxel has at least a unit tile covering just
    # itself, so the backtracking exact-cover always has a valid solution even
    # when the shape geometry prevents any multi-voxel candidate from satisfying
    # the interface-count constraint for some voxel.
    unit_sup: FrozenSet[Tuple[int, int, int]] = frozenset({(0, 0, 0)})
    for anchor in shape.vlist:
        key = (unit_sup, anchor)
        if key not in added:
            added.add(key)
            if unit_sup not in seen:
                pattern = {tuple(v): int(v in unit_sup) for v in full_delta}
                sub = Sub(pattern, name="unit")
                lib.append(sub)
                seen[unit_sup] = len(lib) - 1
            A.append((seen[unit_sup], anchor))

    return lib, A


# ─────────────────────────────────────────────────────────────────────────────
# § 4  Spring-lattice FEM
# ─────────────────────────────────────────────────────────────────────────────
class FEM:
    """
    3-DOF spring-lattice FEM on a HexShape.

    Bond stiffness:
        k_{ij}  = ½ (E_i + E_j)
        E_i     = E_min + ρ_i^p (E₀ − E_min)          [SIMP]

    Voxel sensitivity (adjoint):
        α_x = −dJ/dρ_x
            = Σ_{bonds (x,y)} ½·p·ρ_x^{p-1}·(E₀−E_min)·(Δu·n̂)²  ≥ 0

    BCs: fully clamp z = z_min; uniform −z force on z-bonded nodes at z = z_max.
    """

    def __init__(self, shape: HexShape, E0: float = 1.0, E_min: float = 1e-4,
                 size: float = 1.0, hz: float = 1.0):
        self.shape = shape
        self.E0    = E0
        self.E_min = E_min
        self.N     = shape.N
        self.ndof  = 3 * shape.N

        # ── Bond list: (node_i, node_j, unit_vec) ────────────────────────────
        seen:  Set[Tuple[int, int]] = set()
        bonds: List[Tuple[int, int, np.ndarray]] = []
        for v in shape.vlist:
            i = shape.idx[v]
            q, r, z = v
            for dname, (dq, dr, dz) in DIRS.items():
                nb  = (q + dq, r + dr, z + dz)
                if nb in shape:
                    j   = shape.idx[nb]
                    key = (min(i, j), max(i, j))
                    if key not in seen:
                        seen.add(key)
                        bonds.append((i, j, _cart(dq, dr, dz, size, hz)))
        self.bonds = bonds

        # ── Boundary conditions ───────────────────────────────────────────────
        z_vals        = [v[2] for v in shape.vlist]
        z_min, z_max  = min(z_vals), max(z_vals)
        fixed: Set[int] = set()
        for v in shape.vlist:
            if v[2] == z_min:
                i = shape.idx[v]
                fixed.update([3 * i, 3 * i + 1, 3 * i + 2])
        self.fixed = sorted(fixed)
        self.free  = [d for d in range(self.ndof) if d not in fixed]

        # ── Load vector ───────────────────────────────────────────────────────
        # In the spring-lattice model every bond resists only axial
        # (along-bond) relative displacement.  A top-layer voxel connected
        # only via planar (S1–S6) bonds has *no* axial path for vertical
        # load: its z-DOF is stiffened only by Tikhonov regularisation ε·I,
        # giving displacement ≈ F/ε and compliance ≈ 1/ε ≈ 10⁷ — which
        # dominates J and destroys sensitivities.
        # Fix: restrict Γ_N to top-layer nodes that have a downward z-bond
        # (i.e. their z−1 neighbour is also in the shape).  These are the
        # nodes that sit on a genuine axial load path to the fixed base.
        self.f = np.zeros(self.ndof)
        top    = [v for v in shape.vlist if v[2] == z_max]
        if top:
            top_loaded = [v for v in top if (v[0], v[1], v[2] - 1) in shape]
            if not top_loaded:      # degenerate (single-layer): use all top
                top_loaded = top
            for v in top_loaded:
                i = shape.idx[v]
                self.f[3 * i + 2] = -1.0 / len(top_loaded)

    # ── Stiffness assembly ────────────────────────────────────────────────────
    def _assemble(self, rho: np.ndarray, p: float = 3.0) -> csr_matrix:
        K = lil_matrix((self.ndof, self.ndof))
        dE = self.E0 - self.E_min
        for i, j, n in self.bonds:
            Ei  = self.E_min + max(rho[i], 0.0) ** p * dE
            Ej  = self.E_min + max(rho[j], 0.0) ** p * dE
            Ke  = 0.5 * (Ei + Ej) * np.outer(n, n)
            di, dj = 3 * i, 3 * j
            K[di:di+3, di:di+3] += Ke
            K[dj:dj+3, dj:dj+3] += Ke
            K[di:di+3, dj:dj+3] -= Ke
            K[dj:dj+3, di:di+3] -= Ke
        return csr_matrix(K)

    # ── Forward solve  K u = f ────────────────────────────────────────────────
    def solve(self, rho: np.ndarray, p: float = 3.0,
              reg: float = 1e-7) -> np.ndarray:
        """
        Solve with Tikhonov regularisation (reg·I) to handle under-constrained
        nodes: spring-lattice nodes bonded along fewer than 3 independent
        Cartesian directions have zero stiffness in some DOFs.
        """
        from scipy.sparse import eye as speye
        K   = self._assemble(rho, p)
        u   = np.zeros(self.ndof)
        if not self.free:
            return u
        Kff = K[np.ix_(self.free, self.free)].tocsr()
        Kff = Kff + reg * speye(Kff.shape[0], format="csr")
        try:
            u[self.free] = spsolve(Kff, self.f[self.free])
        except Exception as ex:
            print(f"  [FEM] solver warning: {ex}", file=sys.stderr)
        return u

    # ── Mean compliance  J = f·u ──────────────────────────────────────────────
    def compliance(self, rho: np.ndarray, p: float = 3.0) -> float:
        return float(self.f @ self.solve(rho, p))

    # ── Voxel sensitivities ───────────────────────────────────────────────────
    def sensitivities(self, rho: np.ndarray, p: float = 3.0) -> np.ndarray:
        u     = self.solve(rho, p)
        alpha = np.zeros(self.N)
        dE    = self.E0 - self.E_min
        for i, j, n in self.bonds:
            du = u[3*i:3*i+3] - u[3*j:3*j+3]
            e  = float((du @ n) ** 2)           # squared spring extension
            alpha[i] += 0.5 * p * max(rho[i], 1e-9) ** (p - 1) * dE * e
            alpha[j] += 0.5 * p * max(rho[j], 1e-9) ** (p - 1) * dE * e
        return alpha


# ─────────────────────────────────────────────────────────────────────────────
# § 5  Admissibility pruning  →  A
# ─────────────────────────────────────────────────────────────────────────────
def prune(shape: HexShape, library: List[Sub]) -> List[Pair]:
    """
    A = { (j, anchor) : τ(supp(b^j)) ⊆ I }

    For each (library element, anchor voxel) pair check that every solid
    voxel in the sub-structure maps into the target shape.
    Void voxels may fall anywhere — only solid ones are constrained.
    This is the one-time geometric pre-processing step from §4 / Remark 4.2.
    """
    A: List[Pair] = []
    for anchor in shape.vlist:
        aq, ar, az = anchor
        for j, sub in enumerate(library):
            if all((aq + lq, ar + lr, az + lz) in shape
                   for lq, lr, lz in sub.support):
                A.append((j, anchor))
    return A


# ─────────────────────────────────────────────────────────────────────────────
# § 6  Adjoint optimisation loop
# ─────────────────────────────────────────────────────────────────────────────
def _rho_from_xi(xi: np.ndarray, A: List[Pair],
                 lib: List[Sub], shape: HexShape) -> np.ndarray:
    """Relaxed density ρ̂_x = Σ_{(j,τ)∈A} ξ_{j,τ} b^j(τ⁻¹(x)), clipped to [0,1]."""
    rho = np.zeros(shape.N)
    for k, (j, (aq, ar, az)) in enumerate(A):
        for lq, lr, lz in lib[j].support:
            gv = (aq + lq, ar + lr, az + lz)
            if gv in shape:
                rho[shape.idx[gv]] += xi[k]
    return np.clip(rho, 0.0, 1.0)


def _aggregate_phi(A: List[Pair], lib: List[Sub],
                   alpha: np.ndarray, shape: HexShape) -> np.ndarray:
    """
    Φ(b^j, τ) = Σ_{x̃∈Δ} b^j(x̃) · α_{τ(x̃)}
    No indicator needed: admissibility guarantees τ(supp) ⊆ I.
    """
    Phi = np.empty(len(A))
    for k, (j, (aq, ar, az)) in enumerate(A):
        Phi[k] = sum(alpha[shape.idx[(aq + lq, ar + lr, az + lz)]]
                     for lq, lr, lz in lib[j].support
                     if (aq + lq, ar + lr, az + lz) in shape)
    return Phi


def adjoint_optimize(
        shape:   HexShape,
        lib:     List[Sub],
        A:       List[Pair],
        lam:     float = 0.01,
        p0:      float = 1.0,
        p_max:   float = 3.0,
        n_iter:  int   = 40,
        eta:     float = 0.5,
        tol:     float = 1e-4,
        E0:      float = 1.0,
        E_min:   float = 1e-4,
        verbose: bool  = True,
) -> Tuple[np.ndarray, List[dict]]:
    """
    OC-style update with ℓ¹ sparsity penalty λ and p-continuation.

    Update rule (per voxel x):
        ξ_k  ∝  max(Φ_k − λ, 0)^η   for every pair k covering x
    Normalised so Σ_{k covers x} ξ_k = 1  (partition constraint).

    Returns xi (nA,) and iteration history list.
    """
    fem = FEM(shape, E0, E_min)
    nA  = len(A)

    if nA == 0:
        print("  [ERROR] No admissible pairs – library too large for this shape.",
              file=sys.stderr)
        return np.zeros(0), []

    # ── Coverage index ────────────────────────────────────────────────────────
    covers:   Dict[Voxel, List[int]] = defaultdict(list)   # voxel → [pair idx]
    pair_cov: Dict[int, List[Voxel]] = defaultdict(list)   # pair  → [voxels]
    for k, (j, (aq, ar, az)) in enumerate(A):
        for lq, lr, lz in lib[j].support:
            gv = (aq + lq, ar + lr, az + lz)
            if gv in shape:
                covers[gv].append(k)
                pair_cov[k].append(gv)

    uncov_vox = [v for v in shape.vlist if v not in covers]
    if uncov_vox and verbose:
        print(f"  [WARN] {len(uncov_vox)} voxels have no admissible pair.",
              file=sys.stderr)

    # ── Initialise ξ: uniform over admissible pairs per voxel ─────────────────
    xi = np.zeros(nA)
    for ks in covers.values():
        for k in ks:
            xi[k] += 1.0 / len(ks)
    for k in range(nA):
        nc = len(pair_cov[k])
        if nc:
            xi[k] /= nc

    # ── p-continuation schedule ───────────────────────────────────────────────
    p_sched = np.linspace(p0, p_max, max(4, n_iter // 5))
    its_per_p = max(1, n_iter // len(p_sched))
    history: List[dict] = []

    for p in p_sched:
        for it in range(its_per_p):
            rho   = _rho_from_xi(xi, A, lib, shape)
            alpha = fem.sensitivities(rho, p)
            J     = fem.compliance(rho, p)
            Phi   = _aggregate_phi(A, lib, alpha, shape)

            # ── OC update: soft-assign each voxel among its covering pairs ────
            xi_new = np.zeros(nA)
            cnt    = np.zeros(nA)

            for ks in covers.values():
                # shifted sensitivity:  max(Φ_k − λ, 0)^η
                sc = np.array([max(Phi[k] - lam, 0.0) ** eta for k in ks])
                s  = sc.sum()
                if s < 1e-12:
                    sc = np.ones(len(ks)); s = float(len(ks))
                sc /= s                         # normalise within voxel
                for idx, k in enumerate(ks):
                    xi_new[k] += sc[idx]
                    cnt[k]    += 1

            # Average over all voxels each pair covers
            for k in range(nA):
                if cnt[k]:
                    xi_new[k] /= cnt[k]

            change = np.linalg.norm(xi_new - xi) / (np.linalg.norm(xi) + 1e-12)
            xi     = xi_new

            K_approx = int((xi > 0.3).sum())
            rec = dict(p=round(float(p), 3), J=round(float(J), 6),
                       K_approx=K_approx, change=round(float(change), 6))
            history.append(rec)

            if verbose:
                print(f"  p={p:.2f}  iter={it+1:2d}  "
                      f"J={J:.5f}  K≈{K_approx:4d}  Δξ={change:.5f}")
            if change < tol:
                break

    return xi, history


# ─────────────────────────────────────────────────────────────────────────────
# § 7  Binary recovery (backtracking exact-cover)
# ─────────────────────────────────────────────────────────────────────────────
def binary_recovery(
        xi:           np.ndarray,
        A:            List[Pair],
        lib:          List[Sub],
        shape:        HexShape,
        unit_penalty: int  = 5,
        verbose:      bool = True,
) -> List[Pair]:
    """
    Finds a minimum-cost exact-cover partition using backtracking DFS.

    Candidates are sorted by their adjoint-optimised xi value descending.
    xi[k] is the direct output of the adjoint/OC optimisation: it encodes
    how much the optimiser wants to use pair k.  High-xi tiles are explored
    first; unit tiles have near-zero xi (the sparsity penalty λ drives their
    sensitivity Φ below the threshold) and therefore appear last naturally.

    Each tile carries a cost:
      - Non-unit tile : cost = 1
      - Unit (single-voxel) tile : cost = unit_penalty  (default 5)

    The DFS minimises total weighted cost so that unit-tile-heavy branches
    are pruned in favour of solutions built from the tiles the adjoint
    method preferred.

    Returns the list of active (j, anchor) pairs — a valid exact partition.
    """
    # Pre-compute coverage for every admissible pair.
    # Primary sort key: xi[k] descending  — adjoint optimisation output.
    # Secondary key: coverage size descending — geometric efficiency.
    # This directly uses the continuous relaxation result to guide the
    # combinatorial exact-cover step, rather than re-deriving from Phi.
    cands: List[Tuple[float, int, int, FrozenSet[Voxel]]] = []
    for k, (j, (aq, ar, az)) in enumerate(A):
        cov = frozenset(
            (aq + lq, ar + lr, az + lz)
            for lq, lr, lz in lib[j].support
            if (aq + lq, ar + lr, az + lz) in shape
        )
        if cov:
            cands.append((float(xi[k]), len(cov), k, cov))
    cands.sort(key=lambda t: (t[0], t[1]), reverse=True)

    # Cost per candidate index (into cands)
    def _tile_cost(k: int) -> int:
        j, _ = A[k]
        return unit_penalty if lib[j].name == "unit" else 1

    universe: FrozenSet[Voxel] = frozenset(shape.voxels)
    best:      List[int] = []
    best_cost: List[int] = [10 ** 9]   # mutable sentinel

    def backtrack(uncovered: FrozenSet[Voxel],
                  chosen:    List[int],
                  cur_cost:  int,
                  start:     int) -> None:
        if not uncovered:
            if cur_cost < best_cost[0]:
                best[:] = list(chosen)
                best_cost[0] = cur_cost
            return
        # Prune: current cost already meets or exceeds best — no improvement
        # possible regardless of what tiles remain.
        if cur_cost >= best_cost[0]:
            return
        for i in range(start, len(cands)):
            _, _, k, cov = cands[i]
            if cov <= uncovered:
                chosen.append(i)
                backtrack(uncovered - cov, chosen,
                          cur_cost + _tile_cost(k), i + 1)
                chosen.pop()

    backtrack(universe, [], 0, 0)

    active = [A[cands[i][2]] for i in best] if best else []

    if verbose:
        covered = sum(
            len(frozenset(
                (aq + lq, ar + lr, az + lz)
                for lq, lr, lz in lib[j].support
                if (aq + lq, ar + lr, az + lz) in shape
            ))
            for j, (aq, ar, az) in active
        )
        print(f"  K* = {len(active)} tiles  |  "
              f"{covered}/{shape.N} voxels covered  |  "
              f"library elements used: "
              f"{len({lib[j].name for j, _ in active})}")

    return active


# ─────────────────────────────────────────────────────────────────────────────
# § 8  Connectivity-JSON output
# ─────────────────────────────────────────────────────────────────────────────
def to_connectivity_json(
        active: List[Pair],
        lib:    List[Sub],
        shape:  HexShape,
) -> dict:
    """
    Returns one connectivity matrix per tile (sub-structure).

    When K*=1 the result has a single key "tile_1".
    When K*>1 the result has keys "tile_1", "tile_2", … with one entry
    per placed sub-structure.  Each tile's matrix shows all connections
    for its voxels — both internal (within the tile) and external (to a
    voxel belonging to a different tile).

    Global module IDs (M1, M2, …) are assigned once across all tiles in
    (z, q, r) order so they are consistent between tiles.
    """
    # ── Collect solid voxels per tile ────────────────────────────────────────
    tile_voxels: List[Set[Voxel]] = []
    for j, (aq, ar, az) in active:
        tvox: Set[Voxel] = set()
        for lq, lr, lz in lib[j].support:
            gv = (aq + lq, ar + lr, az + lz)
            if gv in shape:
                tvox.add(gv)
        if tvox:
            tile_voxels.append(tvox)

    if not tile_voxels:
        return {}

    # ── Assign global module IDs (consistent across tiles) ───────────────────
    all_solid: Set[Voxel] = set().union(*tile_voxels)
    vlist = sorted(all_solid, key=lambda v: (v[2], v[0], v[1]))
    v2id  = {v: f"M{i + 1}" for i, v in enumerate(vlist)}

    # ── Build one connectivity dict per tile ─────────────────────────────────
    result: dict = {}
    for tile_idx, tvox in enumerate(tile_voxels):
        tile_key  = f"tile_{tile_idx + 1}"
        tile_conn: dict = {}
        for v in sorted(tvox, key=lambda v: (v[2], v[0], v[1])):
            q, r, z = v
            conns = {
                d: [v2id[(q + dq, r + dr, z + dz)], "STD"]
                for d, (dq, dr, dz) in DIRS.items()
                if (q + dq, r + dr, z + dz) in all_solid
            }
            if conns:
                tile_conn[v2id[v]] = conns
        if tile_conn:
            result[tile_key] = tile_conn

    return result


def tiling_report(active: List[Pair], lib: List[Sub], shape: HexShape) -> List[dict]:
    """Human-readable summary row per tile."""
    rows = []
    for k, (j, anchor) in enumerate(active):
        sub = lib[j]
        aq, ar, az = anchor
        n_solid = sum(1 for lq, lr, lz in sub.support
                      if (aq + lq, ar + lr, az + lz) in shape)
        rows.append({
            "tile":          k + 1,
            "element":       sub.name,
            "vf":            round(sub.vf, 3),
            "anchor":        list(anchor),
            "solid_in_shape": n_solid,
        })
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# § 9  Tile file export
# ─────────────────────────────────────────────────────────────────────────────

# Template matching the dummy_shape.json structure that downstream tools consume.
_TILE_FILE_TEMPLATE: dict = {
    "building_blocks":   None,
    "ignore_generation": False,
    "repulsive_type":    "X",
    "bond_families": {
        "STD": {
            "bonds_attractive":  5,
            "bonds_neutral":     3,
            "bonds_repulsive":   0,
            "min_xy_fe":         0,
            "max_xy_fe":         200,
            "max_xy_overlap":    0.2,
            "xy_trials":         10,
            "z_bonds":           6,
            "min_z_fe":          0,
            "max_z_fe":          200,
            "max_z_overlap":     0.0,
            "z_trials":          1,
        }
    },
}


def save_tile_files(
        conn:       dict,
        shape_name: str,
        output_dir: str,
) -> List[str]:
    """
    Write one dummy_shape.json-format file per tile in conn.

    Each output file is structured as:
        {
            "<tile_key>": {
                "building_blocks": null,
                "ignore_generation": false,
                "repulsive_type": "X",
                "bond_families": { "STD": { … } },
                "bond_map": { "M1": { … }, … }
            }
        }

    Files are named  <shape_name>_<tile_key>.json  and written to output_dir.
    Returns the list of file paths written.
    """
    os.makedirs(output_dir, exist_ok=True)
    # Strip directory and extension from shape_name for use in file stem
    stem = os.path.splitext(os.path.basename(shape_name))[0]

    paths: List[str] = []
    for tile_key, bond_map in conn.items():
        filename = f"{stem}_{tile_key}.json"
        filepath = os.path.join(output_dir, filename)
        doc = {
            tile_key: {
                **_TILE_FILE_TEMPLATE,
                "bond_map": bond_map,
            }
        }
        with open(filepath, "w") as fh:
            json.dump(doc, fh, indent=4)
        paths.append(filepath)

    return paths


def _build_voxel_to_monomer(data: dict) -> Dict[Voxel, str]:
    """
    BFS traversal of the input connectivity JSON, mirroring
    ``HexShape.from_connectivity``, to build a voxel→monomer-ID map.

    The root monomer (first key) is placed at (q=0, r=0, z=0); each
    neighbour listed in a DIRS slot is placed at the corresponding offset.
    This matches exactly how the ILP/merge pipeline assigns voxel coordinates,
    so the returned map can be used to translate voxels back to the original
    monomer IDs.
    """
    root   = next(iter(data))
    coords: Dict[str, Voxel] = {root: (0, 0, 0)}
    queue  = [root]
    while queue:
        nd = queue.pop(0)
        q, r, z = coords[nd]
        for direction, payload in data[nd].items():
            if direction not in DIRS:
                continue          # skip "color" and other non-direction keys
            nb = payload[0]
            if nb not in coords and nb in data:
                dq, dr, dz  = DIRS[direction]
                coords[nb]  = (q + dq, r + dr, z + dz)
                queue.append(nb)
    return {v: k for k, v in coords.items()}


def save_colored_master_file(
        active:        List[Pair],
        lib:           List["Sub"],
        shape:         "HexShape",
        original_data: dict,
        shape_name:    str,
        output_dir:    str,
) -> str:
    """
    Write a colored master JSON based on the original connectivity data,
    adding a ``"color"`` hex field to each monomer whose tile group is known.

    Colors are assigned directly from the post-ILP / post-merge ``active``
    tile list (each entry is a ``(library_index, anchor_voxel)`` pair).
    The voxels of each tile are translated back to the original monomer IDs
    via a BFS traversal of ``original_data`` that mirrors
    ``HexShape.from_connectivity``.

    All monomers that belong to the same tile receive the same color.
    Monomers that do not appear in any tile are written without a color field.

    Parameters
    ----------
    active        : post-merge active tile list — ``List[Pair]`` where
                    ``Pair = (library_index, anchor_voxel)``.
    lib           : shape library (``List[Sub]``), indexed by ``library_index``.
    shape         : ``HexShape`` of the target structure.
    original_data : flat monomer connectivity dict (the input JSON),
                    keyed by monomer ID.
    shape_name    : path or stem used to derive the output file name.
    output_dir    : directory in which to write the output file.

    Returns
    -------
    Absolute path of the written file  (<stem>_colored.json).
    """
    import colorsys

    # ── Build voxel → original-monomer-ID map (BFS, matching HexShape.from_connectivity) ──
    voxel_to_monomer = _build_voxel_to_monomer(original_data)

    # ── Map each original monomer ID to its tile index ────────────────────────
    monomer_to_tile: Dict[str, int] = {}
    for tile_idx, (j_idx, (aq, ar, az)) in enumerate(active):
        for lq, lr, lz in lib[j_idx].support:
            gv = (aq + lq, ar + lr, az + lz)
            if gv in shape:
                monomer_id = voxel_to_monomer.get(gv)
                if monomer_id is not None:
                    monomer_to_tile[monomer_id] = tile_idx

    # ── Generate perceptually distinct colors (evenly spaced HSV hues) ───────
    n_tiles = len(active)
    palette: List[str] = []
    for i in range(n_tiles):
        h = i / max(n_tiles, 1)
        r, g, b = colorsys.hsv_to_rgb(h, 0.70, 0.90)
        palette.append(f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}")

    # ── Clone original data and inject color ──────────────────────────────────
    colored: dict = {}
    for monomer, sides in original_data.items():
        entry = dict(sides)
        tile_idx = monomer_to_tile.get(monomer)
        if tile_idx is not None:
            entry["color"] = palette[tile_idx]
        colored[monomer] = entry

    os.makedirs(output_dir, exist_ok=True)
    stem     = os.path.splitext(os.path.basename(shape_name))[0]
    out_path = os.path.join(output_dir, f"{stem}_colored.json")
    with open(out_path, "w") as fh:
        json.dump(colored, fh, indent=2)
    return out_path


# ─────────────────────────────────────────────────────────────────────────────
# § 10  Built-in example shapes
# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
def make_dumbbell() -> HexShape:
    """
    Central column of 6 hex voxels + 3 arms at base + 3 arms at top.
    Reproduces the 12-module connectivity from the specification example.
    """
    vox = [(0, 0, z) for z in range(6)]
    for d in ("S3", "S4", "S5"):          # base arms
        dq, dr, _ = DIRS[d]
        vox.append((dq, dr, 0))
    for d in ("S1", "S6", "S5"):          # top arms
        dq, dr, _ = DIRS[d]
        vox.append((dq, dr, 5))
    return HexShape(vox)


def make_tube(radius: int = 2, height: int = 6) -> HexShape:
    """Hollow hexagonal tube (outer shell only)."""
    return HexShape([
        (q, r, z)
        for z in range(height)
        for q in range(-radius, radius + 1)
        for r in range(-radius, radius + 1)
        if max(abs(q), abs(r), abs(q + r)) == radius
    ])


def make_pillar(width: int = 2, height: int = 6) -> HexShape:
    """Solid hexagonal pillar."""
    return HexShape([
        (q, r, z)
        for z in range(height)
        for q in range(-width, width + 1)
        for r in range(-width, width + 1)
        if max(abs(q), abs(r), abs(q + r)) <= width
    ])


# ─────────────────────────────────────────────────────────────────────────────
# § 11  Full pipeline
# ─────────────────────────────────────────────────────────────────────────────
def run(shape: HexShape, name: str,
        lam: float = 0.01, n_iter: int = 30,
        S: int = 1, Nz: int = 5,
        unit_penalty: int = 5,
        output_dir: str = None,
        verbose: bool = True) -> dict:
    """End-to-end pipeline: shape-library → optimise → recover → output.

    unit_penalty controls how strongly single-voxel fallback tiles are
    discouraged in the binary recovery step.  A value of 5 means a unit
    tile counts as 5 regular tiles in the weighted exact-cover cost,
    so solutions with fewer unit tiles are always preferred.

    If output_dir is given, each recovered tile is saved as a separate
    dummy_shape.json-format file in that directory.
    """

    sep = "=" * 62
    print(f"\n{sep}")
    print(f"  {name.upper()}  │  {shape.N} voxels  │  λ={lam}  S={S}  Nz={Nz}")
    print(sep)

    # ── Shape-specific library (max 2 interfaces per direction) ───────────────
    # Each sub-structure's support = shape ∩ Δ(anchor); all pairs are
    # admissible by construction — no separate pruning step is needed.
    lib, A = build_shape_library(shape, S, Nz)
    delta  = build_delta(S, Nz)

    # Check whether the shape is maximally connected (fits in one Δ-ball)
    max_cov   = max((len(lib[j].support) for j, _ in A), default=0)
    is_max_conn = max_cov == shape.N          # one sub-structure covers all

    print(f"  Library : {len(lib)} shape-specific elements  │  |Δ| = {len(delta)}")
    print(f"  |A|     : {len(A)} admissible pairs")
    print(f"  Maximally connected: {'YES  (K*=1 expected)' if is_max_conn else 'NO   (K*>1 expected)'}\n")

    # ── Adjoint optimisation ──────────────────────────────────────────────────
    xi, history = adjoint_optimize(shape, lib, A, lam=lam, n_iter=n_iter,
                                   verbose=verbose)

    # ── Binary recovery ───────────────────────────────────────────────────────
    print("\n[Binary recovery]")
    active = binary_recovery(xi, A, lib, shape,
                             unit_penalty=unit_penalty, verbose=verbose)

    # ── Final metrics ─────────────────────────────────────────────────────────
    fem     = FEM(shape)
    rho_bin = np.zeros(shape.N)
    solid:  Set[Voxel] = set()
    for j, (aq, ar, az) in active:
        for lq, lr, lz in lib[j].support:
            gv = (aq + lq, ar + lr, az + lz)
            if gv in shape:
                solid.add(gv)
                rho_bin[shape.idx[gv]] = 1.0
    J_final = fem.compliance(rho_bin, p=3.0)

    # ── Output ────────────────────────────────────────────────────────────────
    conn = to_connectivity_json(active, lib, shape)

    result = {
        "shape":        name,
        "n_voxels":     shape.N,
        "n_solid":      len(solid),
        "n_tiles":      len(active),
        "compliance":   round(J_final, 6),
        "lambda":       lam,
        "S":            S,
        "Nz":           Nz,
        "tiling":       tiling_report(active, lib, shape),
        "connectivity": conn,
    }

    print(f"\n  ✓  compliance J = {J_final:.5f}   "
          f"K* = {len(active)} tiles   "
          f"solid = {len(solid)}/{shape.N} voxels")
    print("\n[Connectivity JSON]")
    if len(conn) == 1:
        # K*=1: print the single tile's connectivity directly
        only_tile = next(iter(conn.values()))
        print(json.dumps(only_tile, indent=4))
    else:
        # K*>1: print each sub-structure's connectivity separately
        for tile_key, tile_conn in conn.items():
            print(f"\n  -- {tile_key} --")
            print(json.dumps(tile_conn, indent=4))

    # ── Save per-tile dummy_shape.json files ──────────────────────────────────
    if output_dir and conn:
        paths = save_tile_files(conn, name, output_dir)
        print(f"\n[Tile files → {output_dir}]")
        for p in paths:
            print(f"  {p}")

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Adjoint optimisation for 3-D hex-lattice shape filling.")
    parser.add_argument("--json",   type=str,   default=None,
                        help="Path to connectivity-JSON file for the target shape.")
    parser.add_argument("--lambda", dest="lam", type=float, default=0.01,
                        help="Sparsity penalty λ (def. 0.01).")
    parser.add_argument("--n-iter", dest="n_iter", type=int, default=30,
                        help="Total OC iterations (def. 30).")
    parser.add_argument("--S",      type=int,   default=1,
                        help="Sub-structure planar radius (def. 1).")
    parser.add_argument("--Nz",          type=int,   default=5,
                        help="Sub-structure height in layers (def. 5; allows up to 4 z-transitions).")
    parser.add_argument("--unit-penalty", dest="unit_penalty", type=int, default=5,
                        help="Cost of a single-voxel fallback tile relative to a regular tile "
                             "(def. 5).  Higher values more strongly discourage unit tiles.")
    parser.add_argument("--quiet",  action="store_true",
                        help="Suppress per-iteration output.")
    args = parser.parse_args()

    verbose = not args.quiet

    if args.json:
        # ── User-supplied shape from connectivity JSON ─────────────────────
        with open(args.json) as fh:
            data = json.load(fh)
        # Accept either bare dict or nested under a key
        if isinstance(data, dict) and all(k.startswith("M") for k in data):
            conn_data = data
        else:
            conn_data = next(iter(data.values()))   # first value if wrapped

        # Save tile files alongside the input JSON
        input_dir  = os.path.dirname(os.path.abspath(args.json))
        shape      = HexShape.from_connectivity(conn_data)
        result     = run(shape, args.json, lam=args.lam, n_iter=args.n_iter,
                         S=args.S, Nz=args.Nz,
                         unit_penalty=args.unit_penalty,
                         output_dir=input_dir, verbose=verbose)
        out_path = "result_custom.json"
        with open(out_path, "w") as fh:
            json.dump(result, fh, indent=2)
        print(f"\n  → Saved: {out_path}")

    else:
        # ── Built-in examples ──────────────────────────────────────────────
        examples = [
            (make_dumbbell(),                "dumbbell", 0.005, 30),
            (make_tube(radius=2, height=6),  "tube",     0.010, 25),
            (make_pillar(width=2, height=6), "pillar",   0.005, 25),
        ]
        all_results: dict = {}
        for shape, name, lam, n_iter in examples:
            r = run(shape, name, lam=lam, n_iter=n_iter,
                    S=args.S, Nz=args.Nz,
                    unit_penalty=args.unit_penalty, verbose=verbose)
            all_results[name] = r
            out_path = f"result_{name}.json"
            with open(out_path, "w") as fh:
                json.dump(r, fh, indent=2)
            print(f"  → Saved: {out_path}")

        with open("results_all.json", "w") as fh:
            json.dump(all_results, fh, indent=2)
        print("\n  → Combined: results_all.json")
