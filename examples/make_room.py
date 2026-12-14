"""Generate the LOC3D studio. All dimensions are in metres.

No scan, mesh, downloaded asset, teacher output or semantic label is used.
Each surface has its own segment. This lets the mask demo pool predictions
on contiguous geometry without being told how to group pieces into objects.
"""
import json
from pathlib import Path
import numpy as np


def generate(spacing=0.032):
    surfaces = []
    rng = np.random.default_rng(51)

    def box(center, size, paint, *, faces=(0, 1, 2, 3, 4, 5), angle=0):
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        rgb = np.array(list(bytes.fromhex(paint)))
        for face in faces:
            axis = face // 2
            sign = 1 if face % 2 else -1
            samples = []
            for i, length in enumerate(size):
                n = max(2, int(np.ceil(length / spacing)))
                samples.append([sign * length / 2] if i == axis else
                               (np.arange(n) + .5 - n / 2) * length / n)
            points = np.stack(np.meshgrid(*samples), axis=-1).reshape(-1, 3)
            normal = (np.eye(3)[axis] * sign) @ rotation.T
            shade = .87 + .10 * normal[2] - .04 * normal[1]
            colors = rgb * shade + rng.normal(0, 2, points.shape)
            surfaces.append((points @ rotation.T + center, colors, np.tile(normal, (len(points), 1))))

    box([0, 0, -.05], [4.6, 3.55, .1], 'd0b997', faces=[5])
    box([0, 1.82, 1.25], [4.6, .1, 2.5], 'e6e3de', faces=[2])
    box([-2.35, 0, 1.25], [.1, 3.55, 2.5], 'd3dbd7', faces=[1])
    box([-.15, -.24, .014], [3.14, 1.97, .025], 'c1b59d', faces=[5])
    # Birch table, two adjacent chairs, sofa and framed geometric wall print.
    wood, legs = 'c49366', '574134'
    for x, color in [(-.82, '147e82'), (.12, 'd77043')]:
        for dx in [-.215, .215]:
            for dy in [-.19, .19]:
                box([x + dx, -.82 + dy, .226], [.052, .052, .42], legs)
        box([x, -.82, .475], [.57, .53, .105], color)
        box([x, -1.05, .767], [.55, .085, .51], color)
    box([-.35, -.04, .738], [1.92, .78, .089], wood)
    for x in [-1.20, .50]:
        for y in [-.333, .253]:
            box([x, y, .36], [.085, .085, .67], legs)
    for i, paint in enumerate(['434f62', 'f5e8c4', 'b14539']):
        box([.14, -.03, .805 + i * .044], [.31, .23, .042], paint, angle=i * .14)
    box([-.45, 1.122, .24], [2.15, .93, .31], '465870')
    box([-.45, 1.51, .71], [2.14, .23, .78], '547392')
    for x in [-.932, .032]:
        box([x, 1.024, .465], [.946, .73, .15], '6186a9')
    for x in [-1.51, .61]:
        box([x, 1.132, .52], [.187, .96, .53], '547392')
    box([-.45, 1.728, 1.771], [1.28, .056, .82], wood)
    box([-.45, 1.683, 1.771], [1.18, .034, .72], 'f9efdb')
    box([-.582, 1.658, 1.778], [.58, .014, .47], 'd67244')
    box([-.128, 1.658, 1.697], [.264, .014, .31], '197677')
    for x in [1.16, 2.04]:
        box([x, 1.373, .827], [.066, .54, 1.65], wood)
    for i in range(5):
        box([1.60, 1.373, .066 + i * .392], [.82, .54, .055], wood)
    for i, paint in enumerate(['923e38', 'bda579', '263349', '6c9082', 'cad2d1']):
        box([1.264 + .088 * i, 1.331, .618], [.081, .32, .26], paint)
    xyz, rgb, normals = (np.vstack(col) for col in zip(*surfaces))
    seg = np.repeat(np.arange(len(surfaces)), [len(s[0]) for s in surfaces])
    return dict(points=xyz.astype('f4'), colors=rgb.round().clip(0, 255).astype('u1'),
                normals=normals.astype('f4'), segments=seg.astype('i4'))


if __name__ == '__main__':
    room = generate()
    base = Path(__file__).resolve().parent
    destination = base.parent / 'src/loc3d/resources/room.npz'
    np.savez_compressed(destination, **room)
    clicks = []
    for x, y, z, positive in [(-.82, -1.09, .80, True), (.12, -1.09, .81, False),
                              (-.82, -.77, .53, True)]:
        point = int(np.linalg.norm(room['points'] - [x, y, z], axis=1).argmin())
        clicks.append(dict(point_index=point, positive=positive))
    (base.parent / 'src/loc3d/resources/clicks.json').write_text(json.dumps(clicks, indent=2) + '\n')
    print(len(room['points']), clicks)
