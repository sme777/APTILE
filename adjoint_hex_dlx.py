#!/usr/bin/env python3
"""
Adjoint Optimisation + MRV-DLX Binary Recovery for Shape Filling
=================================================================
Implements the full pipeline described in main_revised.tex, replacing the
greedy backtracking exact-cover (§ 7 of adjoint_hex.py) with Knuth's
Algorithm X + Dancing Links guided by the Minimum Remaining Values (MRV)
heuristic and adjoint-weighted branch ordering (§ 8 of main_revised.tex).

All infrastructure (HexShape, build_shape_library, FEM, adjoint_optimize,
to_connectivity_json, save_tile_files, …) is imported directly from
adjoint_hex.py.  Only the binary recovery step is replaced.

Algorithm summary (§ 8, main_revised.tex)
------------------------------------------
Pre-processing:
  1. Threshold: keep pairs with ξ* ≥ ε_ξ; always keep unit fallbacks.
  2. Global pre-sort by ξ* descending (ties: coverage size descending).
  3. Greedy MRV pass → initial upper bound C_best.

Search(∅, 0):
  1. If cur_cost ≥ C_best → prune.
  2. MRV column i* = argmin_{active voxels} s(x).  If s(i*)=0 → infeasible.
  3. Cover column i* (DLX).
  4. Branch over eligible tiles for i* in ξ-descending order:
       a. Cover all other columns of the chosen tile.
       b. Recurse with accumulated cost.
       c. Uncover in reverse (backtrack).
  5. Uncover column i*.

Post-processing coalesce pass:
  After the main search, any voxels still covered by single-voxel fallback
  tiles are collected into a residual set.  Admissible pairs whose entire
  footprint lies within this set are re-sorted by ξ (multi-voxel first) and
  a second DLX pass is run on just those voxels to absorb as many single-voxel
  tiles as possible into genuine multi-voxel tiles.

Usage
-----
  python adjoint_hex_dlx.py                       # built-in examples
  python adjoint_hex_dlx.py --json shape.json
  python adjoint_hex_dlx.py --json shape.json --lambda 0.02 --n-iter 40
"""

import argparse, json, os, sys
import numpy as np
from typing import Dict, List, Optional, Set, Tuple

# ── Reuse all infrastructure from adjoint_hex ─────────────────────────────────
from adjoint_hex import (
    DIRS, OPP, CART,
    Voxel, Pair,
    HexShape, Sub,
    build_delta, build_library, build_shape_library,
    FEM,
    _rho_from_xi, _aggregate_phi,
    adjoint_optimize,
    to_connectivity_json,
    tiling_report,
    save_tile_files,
    make_dumbbell, make_tube, make_pillar,
)


# ─────────────────────────────────────────────────────────────────────────────
# § 1  Dancing Links (DLX) data structure
#      Definition 8.4 of main_revised.tex
# ─────────────────────────────────────────────────────────────────────────────

class _Col:
    """
    Column header node — one per voxel (item to cover).
    Stores the current column score s(x) = number of eligible tiles
    that cover voxel x (maintained exactly by cover/uncover).
    """
    __slots__ = ("L", "R", "U", "D", "size", "idx")

    def __init__(self, idx: int):
        self.L = self.R = self     # horizontal list (column headers)
        self.U = self.D = self     # vertical list (sentinel = self)
        self.size: int = 0         # column score s(x)
        self.idx: int  = idx       # voxel index 0..N-1


class _Node:
    """
    Data node — one per non-zero entry in the exact cover matrix.
    Each node belongs to exactly one column (voxel) and one row (tile).
    """
    __slots__ = ("L", "R", "U", "D", "C", "row_id")

    def __init__(self, col: _Col, row_id: int):
        self.L = self.R = self     # horizontal list (siblings in same tile row)
        self.U = col               # vertical list (initialised as sentinel)
        self.D = col
        self.C: _Col   = col       # column header
        self.row_id: int = row_id  # tile index in the sorted pair array


class DLX:
    """
    Dancing Links structure for Algorithm X (Knuth 2000).

    'Columns' ↔ voxels   (items to cover, rows of the exact cover matrix A).
    'Rows'    ↔ tiles     (options, columns of A).

    Cover/uncover implement Definition 8.4 of main_revised.tex.
    mrv_col() implements Definition 8.3 (MRV column selection).
    """

    def __init__(self, n_voxels: int):
        self._root = _Col(-1)
        self.cols: List[_Col] = []

        prev = self._root
        for i in range(n_voxels):
            c = _Col(i)
            c.L = prev;        c.R = self._root
            prev.R = c;        self._root.L = c
            c.U = c;           c.D = c
            prev = c
            self.cols.append(c)

    def add_row(self, col_indices: List[int], row_id: int) -> None:
        """Add a tile (row) covering the given voxel (column) indices."""
        first: Optional[_Node] = None
        for ci in col_indices:
            col = self.cols[ci]
            node = _Node(col, row_id)
            node.U = col.U;    node.D = col
            col.U.D = node;    col.U = node
            col.size += 1
            if first is None:
                first = node
            else:
                node.L = first.L;  node.R = first
                first.L.R = node;  first.L = node

    def cover(self, c: _Col) -> None:
        """Cover column c (remove it and all conflicting rows from the search)."""
        c.R.L = c.L
        c.L.R = c.R
        i = c.D
        while i is not c:
            j = i.R
            while j is not i:
                j.D.U = j.U
                j.U.D = j.D
                j.C.size -= 1
                j = j.R
            i = i.D

    def uncover(self, c: _Col) -> None:
        """Uncover column c (exact reverse of cover)."""
        i = c.U
        while i is not c:
            j = i.L
            while j is not i:
                j.C.size += 1
                j.D.U = j
                j.U.D = j
                j = j.L
            i = i.U
        c.R.L = c
        c.L.R = c

    def mrv_col(self) -> Optional[_Col]:
        """
        MRV rule: return the active column with minimum score, or None if all
        columns are covered.
        """
        root = self._root
        if root.R is root:
            return None
        best = root.R
        c = best.R
        while c is not root:
            if c.size < best.size:
                best = c
            c = c.R
        return best


# ─────────────────────────────────────────────────────────────────────────────
# § 2  Shared DLX construction + search kernel
# ─────────────────────────────────────────────────────────────────────────────

def _build_dlx(pair_vix: List[List[int]], n_voxels: int) -> DLX:
    """Build a fresh DLX from a list of per-pair voxel-index lists."""
    dlx = DLX(n_voxels)
    for pi, vix in enumerate(pair_vix):
        dlx.add_row(vix, pi)
    return dlx


def _greedy_init(
        dlx:       DLX,
        pair_vix:  List[List[int]],
        pair_xi:   List[float],
        pair_cost: List[int],
) -> Tuple[List[int], int]:
    """
    MRV-greedy pass (Definition 8.5, main_revised.tex).
    Consumes the DLX — do not reuse it afterwards.
    Returns (list of committed pair indices, total cost).
    """
    chosen: List[int] = []
    cost: int = 0
    while True:
        col = dlx.mrv_col()
        if col is None:
            break
        if col.size == 0:
            dlx.cover(col)      # skip — unit fallbacks should prevent this
            continue
        rows = []
        r = col.D
        while r is not col:
            rows.append(r)
            r = r.D
        rows.sort(
            key=lambda node: (pair_xi[node.row_id], len(pair_vix[node.row_id])),
            reverse=True,
        )
        row = rows[0]
        pi  = row.row_id
        chosen.append(pi)
        cost += pair_cost[pi]
        dlx.cover(col)
        j = row.R
        while j is not row:
            dlx.cover(j.C)
            j = j.R
    return chosen, cost


def _dlx_exact_cover(
        pair_vix:  List[List[int]],
        pair_xi:   List[float],
        pair_cost: List[int],
        n_voxels:  int,
) -> List[int]:
    """
    Run MRV-DLX exact cover (Algorithm 1, main_revised.tex) on a given set
    of voxels and pairs.  Returns the list of chosen pair indices.

    Greedy initialisation provides the starting upper bound; the DFS with
    MRV column selection and adjoint-weighted branch ordering finds the
    minimum-cost exact cover.
    """
    # Greedy → initial upper bound
    greedy_dlx           = _build_dlx(pair_vix, n_voxels)
    greedy_sol, C_best_0 = _greedy_init(greedy_dlx, pair_vix, pair_xi, pair_cost)

    best_sol:  List[List[int]] = [list(greedy_sol)]
    best_cost: List[int]       = [C_best_0]

    sys.setrecursionlimit(max(sys.getrecursionlimit(), n_voxels * 6 + 2000))

    search_dlx = _build_dlx(pair_vix, n_voxels)

    def _search(chosen: List[int], cur_cost: int) -> None:
        if cur_cost >= best_cost[0]:
            return
        col = search_dlx.mrv_col()
        if col is None:
            best_sol[0]  = list(chosen)
            best_cost[0] = cur_cost
            return
        if col.size == 0:
            return
        search_dlx.cover(col)
        rows = []
        r = col.D
        while r is not col:
            rows.append(r)
            r = r.D
        rows.sort(
            key=lambda node: (pair_xi[node.row_id],
                              len(pair_vix[node.row_id])),
            reverse=True,
        )
        for row in rows:
            pi = row.row_id
            chosen.append(pi)
            covered_cols = []
            j = row.R
            while j is not row:
                search_dlx.cover(j.C)
                covered_cols.append(j.C)
                j = j.R
            _search(chosen, cur_cost + pair_cost[pi])
            chosen.pop()
            for c in reversed(covered_cols):
                search_dlx.uncover(c)
        search_dlx.uncover(col)

    _search([], 0)
    return best_sol[0]


# ─────────────────────────────────────────────────────────────────────────────
# § 3  MRV-DLX binary recovery
# ─────────────────────────────────────────────────────────────────────────────

def binary_recovery_dlx(
        xi:           np.ndarray,
        A:            List[Pair],
        lib:          List[Sub],
        shape:        HexShape,
        xi_thresh:    float = 1e-4,
        unit_penalty: int   = 5,
        verbose:      bool  = True,
) -> List[Pair]:
    """
    MRV-guided Algorithm X with Dancing Links binary recovery.

    Implements Algorithm 1 of main_revised.tex (§ 8), then runs a
    coalesce pass (_coalesce_unit_tiles) to absorb any remaining
    single-voxel fallback tiles into multi-voxel tiles.

    Parameters
    ----------
    xi           : converged relaxation values from adjoint_optimize
    A            : admissible (library_idx, anchor) pairs
    lib          : sub-structure library
    shape        : HexShape defining the target voxel set
    xi_thresh    : drop pairs with ξ < xi_thresh; unit fallbacks always kept
    unit_penalty : cost of single-voxel fallback tiles (default 5)
    verbose      : print progress

    Returns
    -------
    List of active (library_idx, anchor) pairs forming a valid exact partition.
    """
    N = shape.N
    if N == 0:
        return []

    def _is_unit(j: int) -> bool:
        return lib[j].name == "unit" or len(lib[j].support) == 1

    def _cost(j: int) -> int:
        return unit_penalty if _is_unit(j) else 1

    # ── Build active pair list ────────────────────────────────────────────────
    records: List[Tuple] = []
    for k, (j, (aq, ar, az)) in enumerate(A):
        vix = [
            shape.idx[(aq + lq, ar + lr, az + lz)]
            for lq, lr, lz in lib[j].support
            if (aq + lq, ar + lr, az + lz) in shape
        ]
        if not vix:
            continue
        xi_val = float(xi[k]) if k < len(xi) else 0.0
        if xi_val >= xi_thresh or _is_unit(j):
            records.append((xi_val, len(vix), k, j, vix))

    if not records:
        records = []
        for k, (j, (aq, ar, az)) in enumerate(A):
            vix = [
                shape.idx[(aq + lq, ar + lr, az + lz)]
                for lq, lr, lz in lib[j].support
                if (aq + lq, ar + lr, az + lz) in shape
            ]
            if vix:
                records.append((float(xi[k]) if k < len(xi) else 0.0,
                                len(vix), k, j, vix))

    # Global pre-sort: ξ desc, coverage size desc
    records.sort(key=lambda r: (r[0], r[1]), reverse=True)

    n_pairs    = len(records)
    pair_xi    = [r[0] for r in records]
    pair_cost  = [_cost(r[3]) for r in records]
    pair_vix   = [r[4] for r in records]
    pair_A_idx = [r[2] for r in records]

    if verbose:
        print(f"  [DLX] {n_pairs} active pairs  "
              f"(xi_thresh={xi_thresh},  N={N} voxels)")

    # ── Run MRV-DLX exact cover ───────────────────────────────────────────────
    best_indices = _dlx_exact_cover(pair_vix, pair_xi, pair_cost, N)
    active       = [A[pair_A_idx[pi]] for pi in best_indices]

    if verbose:
        covered: Set[Voxel] = set()
        for j_idx, (aq, ar, az) in active:
            for lq, lr, lz in lib[j_idx].support:
                gv = (aq + lq, ar + lr, az + lz)
                if gv in shape:
                    covered.add(gv)
        n_unit = sum(1 for j_idx, _ in active if _is_unit(j_idx))
        print(f"  [DLX] K* = {len(active)} tiles  |  "
              f"{len(covered)}/{N} voxels covered  |  "
              f"unit tiles = {n_unit}")

    # ── Coalesce single-voxel tiles ───────────────────────────────────────────
    active = _coalesce_unit_tiles(active, A, lib, shape, xi, verbose=verbose)

    return active


# ─────────────────────────────────────────────────────────────────────────────
# § 4  Post-processing coalesce pass
# ─────────────────────────────────────────────────────────────────────────────

def _coalesce_unit_tiles(
        active:  List[Pair],
        A:       List[Pair],
        lib:     List[Sub],
        shape:   HexShape,
        xi:      np.ndarray,
        verbose: bool = True,
) -> List[Pair]:
    """
    Absorb single-voxel fallback tiles into multi-voxel tiles.

    After the main DLX pass, some voxels may be covered only by unit
    (single-voxel) fallback tiles.  These voxels are often adjacent to each
    other and can be jointly covered by a multi-voxel tile whose footprint
    lies entirely within the residual single-voxel set.  This function:

      1. Collects all voxels currently covered by unit tiles → unit_voxels.
      2. Finds every admissible pair (j, τ) ∈ A whose footprint ⊆ unit_voxels.
      3. Re-runs _dlx_exact_cover on unit_voxels with those pairs, favouring
         multi-voxel tiles (cost weight identical to the main pass).
      4. Returns the updated active list:
           multi-voxel tiles from the original pass
         + re-covered tiles from the coalesce pass.

    The pass iterates until no further improvement is possible (convergence
    is guaranteed because each iteration strictly reduces the unit-tile count
    or terminates unchanged).
    """
    def _is_unit(j: int) -> bool:
        return lib[j].name == "unit" or len(lib[j].support) == 1

    # Build a lookup: original A index → xi value
    xi_for_A = {k: float(xi[k]) if k < len(xi) else 0.0
                for k in range(len(A))}

    n_unit_before = sum(1 for j, _ in active if _is_unit(j))
    if n_unit_before == 0:
        return active

    for _pass in range(shape.N):          # at most N passes (terminates early)
        multi_active = [(j, anc) for j, anc in active if not _is_unit(j)]
        unit_active  = [(j, anc) for j, anc in active if _is_unit(j)]

        if not unit_active:
            break

        # Voxels still covered by unit tiles
        unit_voxels: Set[Voxel] = set()
        for j_idx, (aq, ar, az) in unit_active:
            for lq, lr, lz in lib[j_idx].support:
                gv = (aq + lq, ar + lr, az + lz)
                if gv in shape:
                    unit_voxels.add(gv)

        # Admissible pairs whose entire footprint ⊆ unit_voxels
        # Use ALL pairs (no xi threshold) to maximise merging opportunity;
        # xi still governs branch ordering.
        mini_records: List[Tuple] = []
        for k, (j, (aq, ar, az)) in enumerate(A):
            cov = frozenset(
                (aq + lq, ar + lr, az + lz)
                for lq, lr, lz in lib[j].support
                if (aq + lq, ar + lr, az + lz) in shape
            )
            if cov and cov <= unit_voxels:
                mini_records.append((xi_for_A[k], len(cov), k, j, cov))

        if not mini_records:
            break

        # Sort: multi-voxel first (coverage > 1 prioritised), then ξ desc,
        # then coverage size desc — so adjacent unit-tile voxels are joined.
        mini_records.sort(
            key=lambda r: (r[1] > 1, r[0], r[1]),
            reverse=True,
        )

        # Build compact arrays for the mini DLX
        vox_list  = sorted(unit_voxels, key=lambda v: (v[2], v[0], v[1]))
        vox_idx   = {v: i for i, v in enumerate(vox_list)}
        N_mini    = len(vox_list)

        pair_vix_m  = [[vox_idx[v] for v in r[4]] for r in mini_records]
        pair_xi_m   = [r[0] for r in mini_records]
        # Give unit tiles a high cost so multi-voxel tiles are preferred
        pair_cost_m = [5 if _is_unit(r[3]) else 1 for r in mini_records]
        pair_A_m    = [A[r[2]] for r in mini_records]

        best_indices = _dlx_exact_cover(pair_vix_m, pair_xi_m, pair_cost_m, N_mini)
        merged       = [pair_A_m[pi] for pi in best_indices]

        active = multi_active + merged

        n_unit_after = sum(1 for j, _ in active if _is_unit(j))
        if n_unit_after >= len(unit_active):
            break                           # no improvement — stop

    n_unit_after = sum(1 for j, _ in active if _is_unit(j))
    if verbose and n_unit_before > 0:
        absorbed = n_unit_before - n_unit_after
        print(f"  [coalesce] unit tiles: {n_unit_before} → {n_unit_after}"
              f"  ({absorbed} absorbed into multi-voxel tiles)")

    return active


# ─────────────────────────────────────────────────────────────────────────────
# § 5  Full pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run(
        shape:        HexShape,
        name:         str,
        lam:          float = 0.01,
        n_iter:       int   = 30,
        S:            int   = 1,
        Nz:           int   = 5,
        xi_thresh:    float = 1e-4,
        unit_penalty: int   = 5,
        output_dir:   str   = None,
        verbose:      bool  = True,
) -> dict:
    """
    End-to-end pipeline: shape-library → adjoint optimise → MRV-DLX recover
    → coalesce unit tiles → connectivity JSON → (optional) tile file export.
    """
    sep = "=" * 62
    print(f"\n{sep}")
    print(f"  {name.upper()}  │  {shape.N} voxels  │  λ={lam}  S={S}  Nz={Nz}")
    print(sep)

    lib, A  = build_shape_library(shape, S, Nz)
    delta   = build_delta(S, Nz)
    max_cov = max((len(lib[j].support) for j, _ in A), default=0)
    is_max  = max_cov == shape.N

    print(f"  Library : {len(lib)} shape-specific elements  │  |Δ| = {len(delta)}")
    print(f"  |A|     : {len(A)} admissible pairs")
    print(f"  Maximally connected: "
          f"{'YES  (K*=1 expected)' if is_max else 'NO   (K*>1 expected)'}\n")

    xi, history = adjoint_optimize(shape, lib, A, lam=lam, n_iter=n_iter,
                                   verbose=verbose)

    print("\n[MRV-DLX binary recovery]")
    active = binary_recovery_dlx(
        xi, A, lib, shape,
        xi_thresh=xi_thresh,
        unit_penalty=unit_penalty,
        verbose=verbose,
    )

    fem     = FEM(shape)
    rho_bin = np.zeros(shape.N)
    solid: Set[Voxel] = set()
    for j_idx, (aq, ar, az) in active:
        for lq, lr, lz in lib[j_idx].support:
            gv = (aq + lq, ar + lr, az + lz)
            if gv in shape:
                solid.add(gv)
                rho_bin[shape.idx[gv]] = 1.0
    J_final = fem.compliance(rho_bin, p=3.0)

    conn = to_connectivity_json(active, lib, shape)

    result = {
        "shape":       name,
        "n_voxels":    shape.N,
        "n_solid":     len(solid),
        "n_tiles":     len(active),
        "compliance":  round(J_final, 6),
        "lambda":      lam,
        "S":           S,
        "Nz":          Nz,
        "xi_thresh":   xi_thresh,
        "tiling":      tiling_report(active, lib, shape),
        "connectivity": conn,
    }

    print(f"\n  ✓  compliance J = {J_final:.5f}   "
          f"K* = {len(active)} tiles   "
          f"solid = {len(solid)}/{shape.N} voxels")
    print("\n[Connectivity JSON]")
    if len(conn) == 1:
        print(json.dumps(next(iter(conn.values())), indent=4))
    else:
        for tile_key, tile_conn in conn.items():
            print(f"\n  -- {tile_key} --")
            print(json.dumps(tile_conn, indent=4))

    if output_dir and conn:
        paths = save_tile_files(conn, name, output_dir)
        print(f"\n[Tile files → {output_dir}]")
        for p in paths:
            print(f"  {p}")

    return result


# ─────────────────────────────────────────────────────────────────────────────
# § 6  CLI / main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Adjoint optimisation + MRV-DLX binary recovery "
                    "for 3-D hex-lattice shape filling.")
    parser.add_argument("--json",         type=str,   default=None,
                        help="Path to connectivity-JSON for the target shape.")
    parser.add_argument("--lambda",       dest="lam", type=float, default=0.01,
                        help="Sparsity penalty λ (default 0.01).")
    parser.add_argument("--n-iter",       dest="n_iter", type=int, default=30,
                        help="Total OC iterations (default 30).")
    parser.add_argument("--S",            type=int,   default=1,
                        help="Sub-structure planar radius (default 1).")
    parser.add_argument("--Nz",           type=int,   default=5,
                        help="Sub-structure height in layers (default 5).")
    parser.add_argument("--xi-thresh",    dest="xi_thresh", type=float,
                        default=1e-4,
                        help="ξ threshold for pair pruning (default 1e-4). "
                             "Unit fallbacks are always retained.")
    parser.add_argument("--unit-penalty", dest="unit_penalty", type=int,
                        default=5,
                        help="Cost of a single-voxel fallback tile relative "
                             "to a regular tile (default 5).")
    parser.add_argument("--quiet",        action="store_true",
                        help="Suppress per-iteration output.")
    args = parser.parse_args()

    verbose = not args.quiet

    if args.json:
        with open(args.json) as fh:
            data = json.load(fh)
        if isinstance(data, dict) and all(k.startswith("M") for k in data):
            conn_data = data
        else:
            conn_data = next(iter(data.values()))

        input_dir = os.path.dirname(os.path.abspath(args.json))
        shape     = HexShape.from_connectivity(conn_data)
        result    = run(
            shape, args.json,
            lam=args.lam, n_iter=args.n_iter,
            S=args.S, Nz=args.Nz,
            xi_thresh=args.xi_thresh,
            unit_penalty=args.unit_penalty,
            output_dir=input_dir,
            verbose=verbose,
        )
        out_path = "result_custom_dlx.json"
        with open(out_path, "w") as fh:
            json.dump(result, fh, indent=2)
        print(f"\n  → Saved: {out_path}")

    else:
        examples = [
            (make_dumbbell(),                "dumbbell", 0.005, 30),
            (make_tube(radius=2, height=6),  "tube",     0.010, 25),
            (make_pillar(width=2, height=6), "pillar",   0.005, 25),
        ]
        all_results: dict = {}
        for shape, name, lam, n_iter in examples:
            r = run(shape, name, lam=lam, n_iter=n_iter,
                    S=args.S, Nz=args.Nz,
                    xi_thresh=args.xi_thresh,
                    unit_penalty=args.unit_penalty, verbose=verbose)
            all_results[name] = r
            out_path = f"result_{name}_dlx.json"
            with open(out_path, "w") as fh:
                json.dump(r, fh, indent=2)
            print(f"  → Saved: {out_path}")

        with open("results_all_dlx.json", "w") as fh:
            json.dump(all_results, fh, indent=2)
        print("\n  → Combined: results_all_dlx.json")
