"""Estimate dense GEMM work and network scratch from dimensions alone.

Models the full-width FP32 schedule in src/core/network.h, not GPU runtime,
the complete process footprint or the number of instructions executed.
"""

import argparse
import json
from typing import NamedTuple


class Shape(NamedTuple):
    degree: int
    layers: int
    basis: int
    channels: int = 128


MODELS = {"uma-s-1p2p1": Shape(2, 4, 32), "uma-m-1p1": Shape(4, 10, 128)}
CHUNKS = (512, 1024, 2048, 4096)


def _aligned(values, quantum):
    return (values + quantum - 1) // quantum * quantum


def _workspace(shape, atoms, width, edges):
    degree, layers, basis, c = shape
    h = (degree + 1) ** 2
    m = 5 * degree - 1
    # Scratch::take aligns each separate allocation to 64 floats.
    def buffer(rows, columns):
        return 4 * _aligned(rows * columns, 64)

    stride = atoms * h * c
    nodes = (buffer(2 * layers + 1, stride) + 5 * buffer(1, stride)
             + 2 * buffer(atoms, degree * c) + 2 * buffer(atoms, c))
    chunk = (
        2 * buffer(width, basis + 2*c)          # features, df
        + 4 * buffer(width, c)                  # a, b, u, v
        + 2 * buffer(width, 6*degree*c)         # radial, dr
        + buffer(width, 2*m*c)                  # gathered
        + buffer(width, (m + degree)*c)         # first
        + 2 * buffer(width, m*c)                # hidden, last
    )
    # Jet contains a scalar plus the three Cartesian derivatives. Edge contains
    # two int32 indices, a unit vector and a distance. No capacity slack here.
    rotation_size = sum((2*d + 1) * (2*min(d, 2) + 1) for d in range(degree + 1))
    return dict(nodes=nodes, chunk=chunk, arena=nodes+chunk,
                rotation_jets=width * rotation_size * 16,
                edge_derivatives=width * 12, active_edges=edges * 24)


def _dense(shape):
    degree, layers, basis, c = shape
    h = (degree + 1)**2
    # One multiplication plus one addition per inner dimension.
    radial = (basis + 2*c)*c + c*c
    initial = radial + (degree + 1)*c*c
    # m=0 real GEMM, four real GEMMs for each complex m=1,2.
    complex_terms = 4 * (degree**2 + (degree-1)**2)
    first = ((degree + 1)*(2*degree + 1) + complex_terms) * 2*c*c
    second = (h + complex_terms) * c*c
    block = radial + 6*degree*c*c + first + second
    spectral = (degree + 2*h)*c*c
    head = 2*c*c + c
    # Reverse replays all edge GEMMs including the initial embedding.
    # For spectral(), only the gate projection and first SO(3) are replayed.
    return dict(
        edge_forward=2*(initial + layers*block),
        node_forward=2*(head + layers*spectral),
        node_recompute=2*layers*(degree + h)*c*c,
        edge_initial=2*initial,
        edge_per_block=2*block,
    )


def estimate(model, atoms, edges, chunk_size=4096, capacity=None, geometry_cache_mib=256, recompute=False):
    """One general network force evaluation. E counts directed, active edges."""
    if model not in MODELS or chunk_size not in CHUNKS:
        raise ValueError("Unsupported model or edge chunk size")
    if type(atoms) is not int or not 1 <= atoms <= 10_000_000:
        raise ValueError("Expected a positive ML atom count up to 10000000")
    if capacity is None:
        capacity = atoms * atoms
    if type(edges) is not int or edges < 0 or type(capacity) is not int or capacity < max(1, edges):
        raise ValueError("Expected 0 <= edges <= capacity. Supply --capacity for multiple periodic images.")
    if capacity > 2**31-1:
        raise ValueError("CUDA physical edge reserve exceeds 32-bit indices")
    if type(geometry_cache_mib) is not int or not 0 <= geometry_cache_mib < 2**31:
        raise ValueError("geometry_cache_mib must be an integer from 0 through 2147483647")
    if type(recompute) is not bool:
        raise ValueError("recompute must be a boolean")
    width = min(chunk_size, _aligned(capacity, 16))
    windows = (edges + width - 1) // width
    padded = windows * width
    shape = MODELS[model]
    sizes = _workspace(shape, atoms, width, edges)
    # Mirror GeometryPlan::needed(P), retained(E) and select(). The rolling
    # tile can retain the last chunk only when no earlier chunk overwrites it.
    slot = _aligned(sizes["rotation_jets"] + 4*(width + 2*(atoms+1)), 64)
    slots = 0 if recompute else min((capacity-1)//width, geometry_cache_mib*2**20//slot)
    used = min(slots, max(0, windows-1))
    retained = 0 if recompute else (windows if windows <= slots+1 else slots)
    passes = 2*(shape.layers+1)  # initial embedding and each layer, forward and reverse
    reuses = retained*(passes-1)
    rates = _dense(shape)
    edge = rates["edge_forward"] * edges
    forward = edge + rates["node_forward"] * atoms
    replay = edge + rates["node_recompute"] * atoms
    force = 2 * forward + replay
    return dict(
        model=model, atoms=atoms, edges=edges, capacity=capacity,
        chunk_size=chunk_size, width=width, active_chunks=windows, padded_edges=padded,
        geometry_cache_mib=geometry_cache_mib,
        geometry_policy="recompute_per_layer" if recompute else "bounded_frame_cache",
        geometry_reserved_slots=slots, geometry_used_slots=used, geometry_cached_chunks=retained,
        geometry_builds=windows*passes-reuses, geometry_reuses=reuses,
        bytes=dict(**sizes, reserved_neighbor_lists=44*capacity, geometry_slot=slot,
                   geometry_cache_reserved=slots*slot, geometry_cache_used=used*slot),
        dense_flops_per_item=rates,
        dense_flops=dict(forward=forward, adjoint=forward, recompute=replay, force_call=force),
        padded_force_flops=force + 3 * (padded-edges) * rates["edge_forward"],
        # Estimate for 32e4199 with active edges only. Its checkpoint option
        # did not replay the edge-degree embedding or the spectral projection.
        previous_dense_flops=dict(
            save=2*forward,
            recompute=2*forward + edge - edges*rates["edge_initial"],
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(MODELS), help="default: both models")
    parser.add_argument("--atoms", type=int, required=True, help="ML atoms including link hydrogens")
    parser.add_argument("--edges", type=int, required=True, help="active directed edges")
    parser.add_argument("--capacity", type=int, help="physical edge capacity, default N squared")
    parser.add_argument("--chunk-size", type=int, choices=CHUNKS, nargs="+", default=[4096])
    parser.add_argument("--geometry-cache-mib", type=int, default=256,
                        help="limit for extra rotation and CSR storage per Force and Context (default 256 MiB)")
    parser.add_argument("--recompute", action="store_true",
                        help="rebuild geometry on every pass, including single-chunk inputs")
    parser.add_argument("--json", action="store_true", help="exact integer counts")
    args = parser.parse_args()
    try:
        rows = [estimate(model, args.atoms, args.edges, chunk, args.capacity,
                         args.geometry_cache_mib, args.recompute)
                for model in ([args.model] if args.model else MODELS)
                for chunk in args.chunk_size]
    except ValueError as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    print(f"ML atoms {args.atoms}, directed edges {args.edges}, capacity {rows[0]['capacity']}")
    print("Static dense GFLOP per force call and scratch MiB (excludes weights and library workspaces)")
    print("model          K  width   forward   adjoint    replay    useful    padded     nodes     chunk     arena    jets     lists")
    for row in rows:
        sizes = row["bytes"]
        work = row["dense_flops"]
        print(f"{row['model']:<11} {row['chunk_size']:4d} {row['width']:6d} "
              + " ".join(f"{work[k]/1e9:9.3f}" for k in ("forward", "adjoint", "recompute", "force_call"))
              + f" {row['padded_force_flops']/1e9:9.3f} "
              + " ".join(f"{sizes[k]/2**20:9.3f}" for k in (
                  "nodes", "chunk", "arena", "rotation_jets", "reserved_neighbor_lists")))
    print(f"Extra geometry storage in MiB, limit {args.geometry_cache_mib}, {rows[0]['geometry_policy']}")
    print("model          K   reserved      used   chunks     kept    builds    reuses")
    for row in rows:
        sizes = row["bytes"]
        print(f"{row['model']:<11} {row['chunk_size']:4d} "
              f"{sizes['geometry_cache_reserved']/2**20:10.3f} {sizes['geometry_cache_used']/2**20:9.3f} "
              f"{row['active_chunks']:8d} {row['geometry_cached_chunks']:8d} "
              f"{row['geometry_builds']:9d} {row['geometry_reuses']:9d}")


if __name__ == "__main__":
    main()
