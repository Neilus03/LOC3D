"""Run with python examples/features.py in a GPU environment."""
import numpy as np
import loc3d


def main():
    scene = loc3d.room()
    point = loc3d.room_clicks()[0]["point_index"]
    tokens, inverse = loc3d.encode(scene, grid_size=.05)
    rgb = loc3d.project(tokens)[inverse]
    similarity = loc3d.cosine(tokens, inverse, point)
    assert tokens.shape[1] == 72 and len(inverse) == len(scene.points)
    assert np.isclose(similarity[point], 1, atol=1e-5)
    print(f"{len(tokens):,} descriptors for {len(inverse):,} points")
    print(f"Cosine at the query point: {similarity[point]:.5f}")
    loc3d.save_result("features.npz", dict(tokens=tokens, inverse=inverse, pca=rgb,
                      similarity=similarity, provenance=dict(model_id=loc3d.for_mode("features").id, grid_m=.05)),
                      scene, loc3d.room_clicks()[:1])


if __name__ == "__main__":
    main()
