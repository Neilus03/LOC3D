"""Figure 9. Build one surface-constrained Ward tree per ScanNet object."""

from __future__ import annotations

import argparse
import heapq
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

# Original ScanNet objectId, panel name and camera azimuth in degrees.
OBJECTS = [
    ("scene0378_00", 40, "office_chair", 270),
    ("scene0616_00", 9, "wooden_chair", 270),
    ("scene0231_02", 44, "stool", 0),
    ("scene0578_01", 6, "table", 90),
    ("scene0488_01", 11, "stove", 90),
]


def neighbors(vertices, faces, xyz):
    """Join mesh neighbors. Bridge each smallest island to its nearest other token."""
    u, v, w = vertices[faces].T
    a, b = np.concatenate([u, v, w]), np.concatenate([v, w, u])
    keep = (a >= 0) & (b >= 0) & (a != b)
    a, b = a[keep], b[keep]
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(xyz), len(xyz)))
    adj = [set() for _ in xyz]
    for i, j in zip(a, b, strict=True):
        adj[i].add(j)
        adj[j].add(i)
    n, comp = connected_components(graph, directed=False)
    while n > 1:
        small = np.bincount(comp).argmin()
        inside = np.flatnonzero(comp == small)
        outside = np.flatnonzero(comp != small)
        distance, index = cKDTree(xyz[outside]).query(xyz[inside])
        k = distance.argmin()
        i, j = inside[k], outside[index[k]]
        adj[i].add(j)
        adj[j].add(i)
        comp[inside] = comp[j]
        _, comp = np.unique(comp, return_inverse=True)
        n -= 1
    return adj


def ward(features, weights, adj):
    """Greedily minimize the increase in vertex-weighted within-group variance."""
    sums = list(features * weights[:, None])
    sizes = list(weights)

    def candidate(a, b):
        delta = sums[a] / sizes[a] - sums[b] / sizes[b]
        cost = sizes[a] * sizes[b] / (sizes[a] + sizes[b]) * float(delta @ delta)
        return cost, a, b

    edges = [candidate(a, b) for a, group in enumerate(adj) for b in group if a < b]
    heapq.heapify(edges)
    tree = []
    while edges:
        _, a, b = heapq.heappop(edges)
        if adj[a] is None or adj[b] is None:
            continue
        node = len(sizes)
        sums.append(sums[a] + sums[b])
        sizes.append(sizes[a] + sizes[b])
        adj.append((adj[a] | adj[b]) - {a, b})
        adj[a] = adj[b] = None
        for neighbor in adj[node]:
            adj[neighbor].difference_update((a, b))
            adj[neighbor].add(node)
            heapq.heappush(edges, candidate(node, neighbor))
        tree.append((a, b, node))
    if len(tree) != len(features) - 1:
        raise ValueError("Surface graph did not produce a tree")
    return np.asarray(tree), np.asarray(sizes)


def hierarchy(features, inverse, centers, faces, indices, levels=(2, 3, 4, 6)):
    tokens, local = np.unique(inverse[indices], return_inverse=True)
    if not levels or min(levels) < 1 or max(levels) > len(tokens):
        raise ValueError("Choose cuts between one and the number of object tokens")
    nodes = np.full(len(inverse), -1, np.int64)
    nodes[indices] = local
    adj = neighbors(nodes, faces, centers[tokens])
    weights = np.bincount(local).astype(np.float64)
    values = np.asarray(features[tokens], np.float32)
    values /= np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-8)
    tree, sizes = ward(values, weights, adj)
    # Reversing the last merges gives nested cuts. The larger child keeps its parent's ID.
    cuts = dict(tokens=tokens, merges=tree, vertices=indices, vertex_to_leaf=local)
    for level in levels:
        colors = np.zeros(len(sizes), np.int64)
        for step, (a, b, node) in enumerate(reversed(tree), 1):
            if sizes[a] < sizes[b]:
                a, b = b, a
            colors[a] = colors[node]
            colors[b] = step if step < level else colors[node]
        cuts[f"k{level}"] = colors[: len(tokens)]
    return cuts


def main():
    from loc3d.retrieval.data import _mesh, load_scene
    from loc3d.retrieval.encoder import center_points, encode_scene, load_encoder

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Prepared retrieval root")
    parser.add_argument("--scans", type=Path, required=True, help="Raw ScanNet scans/ directory")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = load_encoder(args.weights, grid_size=0.05)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, obj, key, azimuth in OBJECTS:
        xyz, rgb, normals, targets = load_scene(args.root, "scannet", name)
        mesh_xyz, _, faces = _mesh(args.scans / name / (name + "_vh_clean_2.ply"))
        if not np.array_equal(xyz, mesh_xyz):
            raise ValueError(f"{name}: input vertex order changed")
        values, inverse = encode_scene(model, xyz, rgb, normals, scene_id=name)
        _, first = np.unique(inverse, return_index=True)
        result = hierarchy(values, inverse, center_points(xyz)[first], faces, targets[obj])
        np.savez_compressed(
            args.output / (key + ".npz"),
            scene=name,
            object_id=obj,
            azimuth=azimuth,
            elevation=25,
            **result,
        )
        print(key, name, len(targets[obj]), len(result["tokens"]), flush=True)


if __name__ == "__main__":
    main()
