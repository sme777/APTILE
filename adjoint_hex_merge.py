#!/usr/bin/env python3
"""
Adjoint + ILP + Post-Processing Tile Merge for Shape Filling
=============================================================
Extends adjoint_hex_ilp.py with the post-processing tile-merge pass
described in Section 7 of main_v4.2.tex.

After binary recovery (Algorithm 1, main_ilp.tex), a greedy merge pass
inspects every pair of adjacent tiles and consolidates them into a single
tile whenever the merged support satisfies the neighbourhood constraints
(S, N_z) — i.e., the merge is "feasible" per Definition 7.1, main_v4.2.tex:

  (i)   The combined support is connected in the voxel graph.
  (ii)  There exists an anchor v in the combined support such that the
        hex-Chebyshev planar distance from v to every other voxel is ≤ S.
  (iii) The z-range of the combined support is ≤ N_z − 1.
  (iv)  Each lateral axis (Q, R, S) carries at most max_lat_bonds = 2
        undirected bond pairs — the same interface-count constraint enforced
        by build_shape_library.  A 7-cell hex disk has 4 Q/R/S bonds and is
        rejected; a 2-column × 2-layer tile has 2 and is admitted.

Merge pairs are scored by the gain function (Equation merge_gain,
main_v4.2.tex):

  gain(k, l) = 1 + γ_unit · 1[|supp(k)|=1 or |supp(l)|=1]
                 − μ · |Φ(k) − Φ(l)|

and processed in decreasing gain order until no positive-gain merge
remains (Algorithm 2, main_v4.2.tex).

All key functions from adjoint_hex_ilp.py are preserved and re-exported;
only run() is extended to include the merge step.

Usage
-----
  python adjoint_hex_merge.py                       # built-in examples
  python adjoint_hex_merge.py --json shape.json
  python adjoint_hex_merge.py --json shape.json --lambda 0.02 --n-iter 40
  python adjoint_hex_merge.py --json shape.json --merge-mu 0.0
"""

import argparse, json, os, sys
import numpy as np
from typing import Dict, List, Optional, Set, Tuple

from scipy.sparse import csc_matrix

# ── Base infrastructure ────────────────────────────────────────────────────────
from adjoint_hex import (
    DIRS, OPP, CART, Voxel, Pair,
    HexShape, Sub,
    build_delta, build_library, build_shape_library,
    _lateral_bond_counts,
    FEM,
    _rho_from_xi, _aggregate_phi,
    adjoint_optimize,
    to_connectivity_json,
    tiling_report,
    save_tile_files,
    save_colored_master_file,
    make_dumbbell, make_tube, make_pillar,
)

# ── ILP binary recovery (re-exported unchanged) ───────────────────────────────
from adjoint_hex_ilp import (
    _build_cover_matrix,
    _solve_via_highspy,
    _solve_via_scipy,
    _solve_ilp,
    binary_recovery_ilp,
)

# ── Greedy warm-start + coalesce (reused from adjoint_hex_dlx) ────────────────
from adjoint_hex_dlx import (
    _build_dlx,
    _greedy_init,
    _coalesce_unit_tiles,
)


# ─────────────────────────────────────────────────────────────────────────────
# § 1  Merge helpers
# ─────────────────────────────────────────────────────────────────────────────

def _voxel_support(
        j_idx:  int,
        anchor: Voxel,
        lib:    List[Sub],
        shape:  HexShape,
) -> Set[Voxel]:
    """Return the set of in-shape absolute voxels for a placed tile."""
    aq, ar, az = anchor
    return {
        (aq + lq, ar + lr, az + lz)
        for lq, lr, lz in lib[j_idx].support
        if (aq + lq, ar + lr, az + lz) in shape
    }


def _is_connected(voxels: Set[Voxel]) -> bool:
    """
    BFS connectivity check on the hex voxel graph.

    Two voxels are neighbours if they differ by exactly one DIRS step.
    An empty or singleton set is trivially connected.
    """
    if len(voxels) <= 1:
        return True
    start   = next(iter(voxels))
    visited: Set[Voxel] = {start}
    queue   = [start]
    dir_vecs = list(DIRS.values())
    while queue:
        q, r, z = queue.pop()
        for dq, dr, dz in dir_vecs:
            nb = (q + dq, r + dr, z + dz)
            if nb in voxels and nb not in visited:
                visited.add(nb)
                queue.append(nb)
    return len(visited) == len(voxels)


def _hex_chebyshev_planar(v1: Voxel, v2: Voxel) -> int:
    """
    Hex Chebyshev (cube-coordinate ∞-norm) distance between two voxels,
    ignoring the z-coordinate.

    In axial hex coordinates (q, r), the cube-coordinate ∞-norm is:
        max(|dq|, |dr|, |dq + dr|)
    which coincides with the build_delta lateral-extent condition:
        |q| ≤ S, |r| ≤ S, |q+r| ≤ S  ⟺  max(|q|,|r|,|q+r|) ≤ S.
    """
    dq = v1[0] - v2[0]
    dr = v1[1] - v2[1]
    return max(abs(dq), abs(dr), abs(dq + dr))


def _tiles_adjacent(vs_a: Set[Voxel], vs_b: Set[Voxel]) -> bool:
    """
    Return True iff at least one voxel of vs_a is a DIRS-neighbour of
    some voxel in vs_b (i.e., the tiles share a lattice edge).
    """
    dir_vecs = list(DIRS.values())
    for qa, ra, za in vs_a:
        for dq, dr, dz in dir_vecs:
            if (qa + dq, ra + dr, za + dz) in vs_b:
                return True
    return False


def _merge_feasible(
        voxels:        Set[Voxel],
        S:             int,
        Nz:            int,
        max_lat_bonds: int = 2,
) -> bool:
    """
    Test merge feasibility (Definition 7.1, main_v4.2.tex) with all four
    conditions that must hold simultaneously:

    Parameters
    ----------
    voxels        : combined support of two candidate tiles (absolute coords).
    S             : planar half-extent (same parameter as build_delta / run).
    Nz            : vertical height limit (same as build_delta / run).
    max_lat_bonds : maximum undirected lateral bond pairs per Q/R/S axis
                    (default 2, matching build_shape_library).

    Conditions
    ----------
    (i)   Connectivity — voxels form a connected subgraph of the hex lattice.
    (ii)  Lateral extent — ∃ anchor v ∈ voxels s.t.
              max_{x ∈ voxels} hex_chebyshev_planar(x, v) ≤ S.
          Equivalent to: combined (q,r) projection fits in a hex ball of
          radius S, matching the build_delta constraint.
    (iii) Vertical extent — z_max − z_min ≤ N_z − 1.
    (iv)  Interface-count — each lateral axis (Q, R, S) carries at most
          max_lat_bonds undirected bond pairs in the merged support.
          This is the same constraint enforced by build_shape_library:
          a 7-cell hex disk yields 4 Q/R/S bonds → rejected;
          a 2-column × 2-layer tile yields 2 → admitted.
    """
    if not voxels:
        return False

    # (i) connectivity
    if not _is_connected(voxels):
        return False

    # (iii) vertical extent
    zs = [v[2] for v in voxels]
    if max(zs) - min(zs) > Nz - 1:
        return False

    # (ii) lateral extent — try every voxel as candidate anchor
    lateral_ok = False
    for av in voxels:
        if all(_hex_chebyshev_planar(v, av) <= S for v in voxels):
            lateral_ok = True
            break
    if not lateral_ok:
        return False

    # (iv) interface-count constraint (identical to build_shape_library check)
    if any(c > max_lat_bonds for c in _lateral_bond_counts(frozenset(voxels))):
        return False

    return True


def _sub_from_voxels(voxels: Set[Voxel], name: str = "merged") -> Tuple[Sub, Voxel]:
    """
    Construct a Sub object and canonical anchor from an absolute voxel set.

    The anchor is the lexicographically smallest voxel (q, r, z).
    The Sub pattern maps local offset → 1 for every voxel in the set.
    """
    anchor    = min(voxels)           # (q, r, z) lex min
    aq, ar, az = anchor
    pattern   = {(vq - aq, vr - ar, vz - az): 1
                 for vq, vr, vz in voxels}
    return Sub(pattern, name=name), anchor


# ─────────────────────────────────────────────────────────────────────────────
# § 2  Post-processing tile merge   (Algorithm 2, main_v4.2.tex)
# ─────────────────────────────────────────────────────────────────────────────

def merge_tiles(
        active:        List[Pair],
        lib:           List[Sub],
        shape:         HexShape,
        S:             int   = 1,
        Nz:            int   = 5,
        unit_penalty:  int   = 5,
        mu:            float = 0.0,
        max_lat_bonds: int   = 2,
        tile_phi:      Optional[List[float]] = None,
        verbose:       bool  = True,
) -> Tuple[List[Pair], List[Sub]]:
    """
    Post-processing greedy tile merge (Algorithm 2, main_v4.2.tex).

    Starting from the ILP partition tiling ``active``, the algorithm:

    1.  Builds an adjacency graph G_T among tiles.
    2.  For every adjacent pair, tests merge feasibility
        (Definition 7.1, main_v4.2.tex) — connectivity, lateral extent (S),
        vertical extent (Nz), AND the interface-count constraint
        (≤ max_lat_bonds bond pairs per Q/R/S axis) — then computes:

            gain(k,l) = 1
                      + γ_unit · 1[|supp(k)|=1 OR |supp(l)|=1]
                      − μ · |Φ(k) − Φ(l)|

    3.  Processes pairs in decreasing gain order (singletons first).
        Each tile participates in at most one merge per pass.
    4.  Repeats until no positive-gain merge remains.

    Parameters
    ----------
    active        : list of (library_idx, anchor) from binary_recovery_ilp.
    lib           : sub-structure library (will be extended with new Sub
                    objects for merged tiles).
    shape         : target HexShape.
    S             : planar half-extent constraint (matches run() parameter).
    Nz            : vertical height constraint (matches run() parameter).
    unit_penalty  : γ_unit — singleton-tile bonus in the gain formula.
    mu            : μ — sensitivity-imbalance penalty weight.  Set to 0 to
                    disable (default), giving pure count-reduction priority.
    max_lat_bonds : maximum undirected lateral bond pairs per Q/R/S axis
                    (default 2, matching build_shape_library).  Merges that
                    would exceed this limit are rejected — this prevents
                    7-cell hex disks (4 bonds/axis) and other over-wide
                    patterns from being created by the merge step.
    tile_phi      : optional list of per-tile Φ values (length = len(active)).
                    Used only when μ > 0.  If None and μ > 0, treated as 0.
    verbose       : print merge statistics.

    Returns
    -------
    (new_active, new_lib)
        new_active : merged partition as (lib_idx, anchor) pairs; references
                     entries in new_lib.
        new_lib    : extended library; original entries are unchanged; merged
                     tiles are appended as new Sub objects.
    """
    if not active:
        return active, lib

    # ── Build per-tile voxel sets ─────────────────────────────────────────────
    n_start   = len(active)
    tv: List[Optional[Set[Voxel]]] = [
        _voxel_support(j, anc, lib, shape)
        for j, anc in active
    ]
    # Assign per-tile phi (used only when mu > 0)
    phi: List[float] = (
        list(tile_phi) if tile_phi is not None else [0.0] * n_start
    )
    if len(phi) < n_start:
        phi.extend([0.0] * (n_start - len(phi)))

    # ── Iterative greedy merge ────────────────────────────────────────────────
    pass_count = 0
    total_merges = 0

    while True:
        pass_count += 1

        # Indices of still-alive tiles
        alive = [i for i, vs in enumerate(tv) if vs]

        # Build scored candidate list for this pass
        candidates: List[Tuple[float, int, int]] = []
        for ii, i in enumerate(alive):
            for j in alive[ii + 1:]:
                if not _tiles_adjacent(tv[i], tv[j]):
                    continue
                combined = tv[i] | tv[j]
                if not _merge_feasible(combined, S, Nz, max_lat_bonds):
                    continue
                singleton = (len(tv[i]) == 1) or (len(tv[j]) == 1)
                gain = (
                    1.0
                    + (unit_penalty if singleton else 0.0)
                    - mu * abs(phi[i] - phi[j])
                )
                if gain <= 0.0:
                    continue
                candidates.append((gain, i, j))

        if not candidates:
            break   # no positive-gain merge remains → done

        # Sort: highest gain first; ties broken by singleton involvement
        # (singleton pairs naturally have higher gain via unit_penalty)
        candidates.sort(key=lambda x: x[0], reverse=True)

        merged_this_pass: Set[int] = set()
        pass_merges = 0

        for gain, i, j in candidates:
            if i in merged_this_pass or j in merged_this_pass:
                continue
            # Re-verify after previous merges in this pass may have changed tv[i]
            combined = tv[i] | tv[j]
            if not _merge_feasible(combined, S, Nz, max_lat_bonds):
                continue

            # Perform merge: absorb j into i
            phi[i]  = (phi[i] + phi[j]) / 2.0
            tv[i]   = combined
            tv[j]   = None          # mark j as consumed

            merged_this_pass.add(i)
            merged_this_pass.add(j)
            pass_merges += 1

        total_merges += pass_merges
        if pass_merges == 0:
            break   # guard against infinite loop (shouldn't happen)

    # ── Reconstruct (active, lib) with merged tiles ───────────────────────────
    new_lib: List[Sub] = list(lib)
    new_active: List[Pair] = []

    for vs in tv:
        if not vs:
            continue    # consumed
        new_idx = len(new_lib)
        new_sub, anchor = _sub_from_voxels(vs, name=f"merged_{new_idx}")
        new_lib.append(new_sub)
        new_active.append((new_idx, anchor))

    n_end = len(new_active)
    if verbose:
        print(f"  [merge] {n_start} → {n_end} tiles "
              f"(reduced by {n_start - n_end}, "
              f"{pass_count} pass{'es' if pass_count != 1 else ''})")

    return new_active, new_lib


# ─────────────────────────────────────────────────────────────────────────────
# § 3  Full pipeline (with merge step)
# ─────────────────────────────────────────────────────────────────────────────

def run(
        shape:         HexShape,
        name:          str,
        lam:           float = 0.01,
        n_iter:        int   = 30,
        S:             int   = 1,
        Nz:            int   = 6,
        xi_thresh:     float = 1e-4,
        unit_penalty:  int   = 5,
        time_limit:    float = 60.0,
        merge_mu:      float = 0.0,
        max_lat_bonds: int   = 2,
        output_dir:    str   = None,
        original_data: dict  = None,
        verbose:       bool  = True,
) -> dict:
    """
    End-to-end pipeline with post-processing merge:

      shape-library → adjoint optimise → ILP binary recovery
      → coalesce unit tiles → **post-processing merge**
      → connectivity JSON → (optional) tile files.

    Parameters
    ----------
    shape, name, lam, n_iter, S, Nz, xi_thresh, unit_penalty,
    time_limit, output_dir, verbose
        — identical to adjoint_hex_ilp.run().
    merge_mu      : μ parameter for the merge-gain sensitivity penalty.
                    Default 0.0 disables the penalty (pure tile-count reduction).
    max_lat_bonds : maximum undirected lateral bond pairs per Q/R/S axis
                    permitted in a merged tile (default 2, matching
                    build_shape_library).  Prevents the merge step from
                    producing over-wide patterns such as the 7-cell hex disk
                    (which has 4 bonds per axis).
    """
    sep = "=" * 62
    print(f"\n{sep}")
    print(f"  {name.upper()}  │  {shape.N} voxels  │  "
          f"λ={lam}  S={S}  Nz={Nz}")
    print(sep)

    lib, A  = build_shape_library(shape, S, Nz)
    delta   = build_delta(S, Nz)
    max_cov = max((len(lib[j].support) for j, _ in A), default=0)
    is_max  = max_cov == shape.N

    print(f"  Library : {len(lib)} shape-specific elements  │  "
          f"|Δ| = {len(delta)}")
    print(f"  |A|     : {len(A)} admissible pairs")
    print(f"  Maximally connected: "
          f"{'YES  (K*=1 expected)' if is_max else 'NO   (K*>1 expected)'}\n")

    xi, history = adjoint_optimize(shape, lib, A, lam=lam, n_iter=n_iter,
                                   verbose=verbose)

    # ── ILP binary recovery (Algorithm 1, main_ilp.tex) ──────────────────────
    print("\n[ILP binary recovery]")
    active = binary_recovery_ilp(
        xi, A, lib, shape,
        lam          = lam,
        xi_thresh    = xi_thresh,
        unit_penalty = unit_penalty,
        time_limit   = time_limit,
        verbose      = verbose,
    )

    # ── Post-processing tile merge (Algorithm 2, main_v4.2.tex) ──────────────
    print("\n[Post-processing tile merge]")
    active, lib = merge_tiles(
        active, lib, shape,
        S             = S,
        Nz            = Nz,
        unit_penalty  = unit_penalty,
        mu            = merge_mu,
        max_lat_bonds = max_lat_bonds,
        verbose       = verbose,
    )

    # ── Compliance evaluation ─────────────────────────────────────────────────
    fem      = FEM(shape)
    rho_bin  = np.zeros(shape.N)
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
        "shape":        name,
        "n_voxels":     shape.N,
        "n_solid":      len(solid),
        "n_tiles":      len(active),
        "compliance":   round(J_final, 6),
        "lambda":       lam,
        "S":            S,
        "Nz":           Nz,
        "xi_thresh":    xi_thresh,
        "time_limit":   time_limit,
        "merge_mu":     merge_mu,
        "max_lat_bonds": max_lat_bonds,
        "tiling":       tiling_report(active, lib, shape),
        "connectivity": conn,
    }

    print(f"\n  ✓  compliance J = {J_final:.5f}   "
          f"K_merge = {len(active)} tiles   "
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

    if output_dir and original_data and conn:
        colored_path = save_colored_master_file(
            active, lib, shape, original_data, name, output_dir)
        print(f"  → Colored: {colored_path}")

    return result


# ─────────────────────────────────────────────────────────────────────────────
# § 4  CLI / main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Adjoint optimisation + ILP binary recovery + "
                    "post-processing tile merge for 3-D hex-lattice shape filling.")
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
                        help="ξ threshold for variable fixing (default 1e-4).")
    parser.add_argument("--unit-penalty", dest="unit_penalty", type=int,
                        default=5,
                        help="Cost γ_unit of a single-voxel fallback tile "
                             "(default 5).")
    parser.add_argument("--time-limit",   dest="time_limit",  type=float,
                        default=60.0,
                        help="Wall-clock seconds for the ILP solver "
                             "(default 60).  Use 0 for no limit.")
    parser.add_argument("--merge-mu",      dest="merge_mu", type=float,
                        default=0.0,
                        help="μ — sensitivity-imbalance penalty weight in the "
                             "merge gain function (default 0.0 = disabled).  "
                             "Positive values discourage merging tiles with "
                             "very different structural sensitivities.")
    parser.add_argument("--max-lat-bonds", dest="max_lat_bonds", type=int,
                        default=2,
                        help="Maximum undirected lateral bond pairs per Q/R/S "
                             "axis allowed in a merged tile (default 2, "
                             "matching build_shape_library).  Raise to permit "
                             "wider merged tiles; lower to 1 for stricter "
                             "column-only merges.")
    parser.add_argument("--quiet",        action="store_true",
                        help="Suppress per-iteration output.")
    args = parser.parse_args()

    verbose    = not args.quiet
    time_limit = args.time_limit if args.time_limit > 0 else 1e30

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
            lam           = args.lam,
            n_iter        = args.n_iter,
            S             = args.S,
            Nz            = args.Nz,
            xi_thresh     = args.xi_thresh,
            unit_penalty  = args.unit_penalty,
            time_limit    = time_limit,
            merge_mu      = args.merge_mu,
            max_lat_bonds = args.max_lat_bonds,
            output_dir    = input_dir,
            original_data = conn_data,
            verbose       = verbose,
        )
        out_path = "result_custom_merge.json"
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
                    unit_penalty=args.unit_penalty,
                    time_limit=time_limit,
                    merge_mu=args.merge_mu,
                    max_lat_bonds=args.max_lat_bonds,
                    verbose=verbose)
            all_results[name] = r
            out_path = f"result_{name}_merge.json"
            with open(out_path, "w") as fh:
                json.dump(r, fh, indent=2)
            print(f"  → Saved: {out_path}")

        with open("results_all_merge.json", "w") as fh:
            json.dump(all_results, fh, indent=2)
        print("\n  → Combined: results_all_merge.json")
