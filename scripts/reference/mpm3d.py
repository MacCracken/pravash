#!/usr/bin/env python3
"""The second implementation of src/mpm3d.cyr, in 60-digit decimal arithmetic (ADR 0005).

    python3 -I -B scripts/reference/mpm3d.py .           # tests/mpm3d_rows.cyr is what this script writes
    python3 -I -B scripts/reference/mpm3d.py . --write   # write it

It is written from the papers' formulas, not from the Cyrius source, and takes other ways where there are any: sums over
all nodes in place of loops over three, the left Cauchy-Green tensor's eigenvectors in place of a singular value
decomposition. Every expected value is rounded once, to the nearest f64. Python's standard library only.
"""
import random
import struct
import sys
from decimal import Decimal as D, getcontext

getcontext().prec = 60
ZERO, ONE, TWO, THREE = D(0), D(1), D(2), D(3)
PI = D("3.14159265358979323846264338327950288419716939937510582097494459")
FLUID, SOLID, SAND = 0, 1, 2


def bits(x):
    return struct.unpack("<q", struct.pack("<d", float(x)))[0]


def matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def transpose(a):
    return [list(r) for r in zip(*a)]


def det(a):
    return (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
            + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))


def eigen(a):
    """eigenvalues and eigenvectors (columns) of a symmetric matrix, by Jacobi's method"""
    a = [r[:] for r in a]
    v = [[ONE if i == j else ZERO for j in range(3)] for i in range(3)]
    for _ in range(60):
        if abs(a[0][1]) + abs(a[0][2]) + abs(a[1][2]) < D("1e-55") * (abs(a[0][0]) + abs(a[1][1]) + abs(a[2][2])): break
        for p, q in ((0, 1), (0, 2), (1, 2)):
            if a[p][q] == 0: continue
            th = (a[q][q] - a[p][p]) / (TWO * a[p][q])
            t = (ONE if th >= 0 else -ONE) / (abs(th) + (th * th + ONE).sqrt())
            c = ONE / (t * t + ONE).sqrt()
            r = [[ONE if i == j else ZERO for j in range(3)] for i in range(3)]
            r[p][p] = r[q][q] = c
            r[p][q], r[q][p] = t * c, -t * c
            a = matmul(transpose(r), matmul(a, r))
            v = matmul(v, r)
    return [a[i][i] for i in range(3)], v


def sine(x):
    term = total = x
    k = 1
    while abs(term) > D("1e-65"):
        term *= -x * x / ((k + 1) * (k + 2))
        total += term
        k += 2
    return total


def lame(law):
    e, nu = law[1], law[2]
    return e / (TWO * (ONE + nu)), e * nu / ((ONE + nu) * (ONE - TWO * nu))


def spread(values, vectors):
    """the sum of values[k] times the k-th eigenvector's dyad"""
    return [[sum(values[k] * vectors[i][k] * vectors[j][k] for k in range(3)) for j in range(3)] for i in range(3)]


def kirchhoff(law, f, c):
    j = det(f)
    unit = lambda i, k: ONE if i == k else ZERO
    if law[0] == FLUID:
        tr = c[0][0] + c[1][1] + c[2][2]
        return [[j * (law[1] * (j - ONE) * unit(i, k) + law[2] * (c[i][k] + c[k][i] - TWO / THREE * tr * unit(i, k)))
                 for k in range(3)] for i in range(3)]
    mu, lam = lame(law)
    b = matmul(f, transpose(f))
    if law[0] == SOLID:
        return [[mu * (b[i][k] - unit(i, k)) + lam * j.ln() * unit(i, k) for k in range(3)] for i in range(3)]
    values, vectors = eigen(b)
    e = [x.ln() / TWO for x in values]
    return spread([TWO * mu * x + lam * sum(e) for x in e], vectors)


def project(law, f):
    """F brought back into the Drucker-Prager cone: (U diag(new/old) U') F"""
    mu, lam = lame(law)
    values, vectors = eigen(matmul(f, transpose(f)))
    e = [x.ln() / TWO for x in values]
    tr = sum(e)
    if tr > 0:
        ratio = [(-x).exp() for x in e]
    else:
        dev = [x - tr / THREE for x in e]
        size = sum(x * x for x in dev).sqrt()
        s = sine(law[3] * PI / 180)
        over = size + (THREE * lam + TWO * mu) / (TWO * mu) * tr * (TWO / THREE).sqrt() * TWO * s / (THREE - s)
        if over <= 0 or size == 0: return f
        ratio = [(-over / size * x).exp() for x in dev]
    return matmul(spread(ratio, vectors), f)


def weight(x):
    x = abs(x)
    if x < D("0.5"): return D("0.75") - x * x
    if x < D("1.5"): return (D("1.5") - x) ** 2 / TWO
    return ZERO


def step(size, dx, friction, particles, gravity, dt):
    """particles: dicts of x, v, c, f, mass, volume, law"""
    grid = {}
    near = {}
    for q, p in enumerate(particles):
        near[q] = []
        tau = kirchhoff(p["law"], p["f"], p["c"])
        ranges = [[i for i in range(size[a]) if abs(i - p["x"][a] / dx) < D("1.5")] for a in range(3)]
        for i in ranges[0]:
            for j in ranges[1]:
                for k in ranges[2]:
                    w = weight(i - p["x"][0] / dx) * weight(j - p["x"][1] / dx) * weight(k - p["x"][2] / dx)
                    if w == 0: continue
                    d = [n * dx - x for n, x in zip((i, j, k), p["x"])]
                    near[q].append(((i, j, k), w, d))
                    node = grid.setdefault((i, j, k), [ZERO] * 4)
                    node[0] += w * p["mass"]
                    for a in range(3):
                        node[1 + a] += w * (p["mass"] * p["v"][a] + sum(
                            (p["mass"] * p["c"][a][b] - dt * p["volume"] * 4 / (dx * dx) * tau[a][b]) * d[b] for b in range(3)))
    for at, node in grid.items():
        v = [node[1 + a] / node[0] + gravity[a] * dt for a in range(3)]
        for a in range(3):
            for low in (True, False):
                wall = at[a] <= 1 if low else at[a] >= size[a] - 2
                out = -v[a] if low else v[a]
                if not wall or out <= 0: continue
                v[a] = ZERO
                along = sum(v[b] ** 2 for b in range(3) if b != a).sqrt()
                keep = ONE if friction == 0 else ZERO if along <= friction * out else ONE - friction * out / along
                v = [x * keep for x in v]
        node[1:] = v
    for q, p in enumerate(particles):
        p["v"] = [sum(w * grid[at][1 + a] for at, w, d in near[q]) for a in range(3)]
        p["c"] = [[4 / (dx * dx) * sum(w * grid[at][1 + a] * d[b] for at, w, d in near[q]) for b in range(3)] for a in range(3)]
        turn = [[(ONE if a == b else ZERO) + dt * p["c"][a][b] for b in range(3)] for a in range(3)]
        f = matmul(turn, p["f"])
        if p["law"][0] == FLUID: f = [[det(f), ZERO, ZERO], [ZERO, ONE, ZERO], [ZERO, ZERO, ONE]]
        if p["law"][0] == SAND: f = project(p["law"], f)
        p["f"] = f
        for a in range(3):
            x = p["x"][a] + dt * p["v"][a]
            lo, hi = dx, (size[a] - 2) * dx
            if x < lo: x, p["v"][a] = lo, max(p["v"][a], ZERO)
            if x > hi: x, p["v"][a] = hi, min(p["v"][a], ZERO)
            p["x"][a] = x


LAWS = [(FLUID, 1000.0, 2.5), (SOLID, 10000.0, 0.3), (SAND, 10000.0, 0.3, 30.0)]


def exact(v):
    return [D(x) for x in v]


def flat(m):
    return [x for r in m for x in r]


def rows():
    rng = random.Random(20261228)
    # Stresses and projections: gradients at rest, near rest, turned, squeezed, sheared, and with equal stretches.
    fs = [[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [0.9, 0.0, 0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 0.9],
          [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.95], [1.0, 0.75, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
          [0.05, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 1.5]]
    for size in (1e-9, 1e-4, 0.03, 0.3, 0.6):
        for _ in range(5):
            f = [(1.0 if k % 4 == 0 else 0.0) + rng.uniform(-size, size) for k in range(9)]
            if det([exact(f[k:k + 3]) for k in (0, 3, 6)]) > D("0.01"): fs.append(f)
    c = [rng.uniform(-3, 3) for _ in range(9)]
    stress, cone = [], []
    cm = [exact(c[k:k + 3]) for k in (0, 3, 6)]
    for f in fs:
        fm = [exact(f[k:k + 3]) for k in (0, 3, 6)]
        for law in LAWS: stress += flat(kirchhoff((law[0], *exact(law[1:])), fm, cm))
        cone += flat(project((SAND, *exact(LAWS[2][1:])), fm))
    # A scene: a block of 2 x 2 x 2 particles of each material falls slantwise on a rough floor beside a wall.
    size, dx, dt, friction = (9, 8, 10), 0.1, 0.0005, 0.4
    start, end = [], []
    for law in LAWS:
        scene = []
        for q in range(8):
            x = [0.1 + 0.04 * (q & 1) + rng.uniform(0, 0.01), 0.1 + 0.04 * (q >> 1 & 1) + rng.uniform(0, 0.01), 0.42 + 0.05 * (q >> 2) + rng.uniform(0, 0.01)]
            v = [-0.5 + rng.uniform(-0.2, 0.2), -1.5 + rng.uniform(-0.2, 0.2), 0.8 + rng.uniform(-0.2, 0.2)]
            a = [rng.uniform(-2, 2) for _ in range(9)]
            f = [(1.0 if k % 4 == 0 else 0.0) + rng.uniform(-0.04, 0.04) for k in range(9)]
            start += x + v + a + f
            scene.append(dict(x=exact(x), v=exact(v), c=[exact(a[k:k + 3]) for k in (0, 3, 6)], f=[exact(f[k:k + 3]) for k in (0, 3, 6)],
                              mass=D(0.1), volume=D(0.0001), law=(law[0], *exact(law[1:]))))
        for _ in range(4): step(size, D(dx), D(friction), scene, [ZERO, D(-9.81), ZERO], D(dt))
        for p in scene: end += p["x"] + p["v"] + flat(p["c"]) + flat(p["f"])
    return [("MPM3D_F", flat(fs), len(fs)), ("MPM3D_C", c, 1), ("MPM3D_STRESS", stress, len(fs)), ("MPM3D_CONE", cone, len(fs)),
            ("MPM3D_START", start, 24), ("MPM3D_END", end, 24)]


def text():
    out = ["# mpm3d_rows.cyr — inputs and expected values for tests/mpm3d.tcyr, written by scripts/reference/mpm3d.py. Do not edit.",
           "# Each word is the bits of an f64. MPM3D_STRESS has nine words for each of the three materials and each gradient of",
           "# MPM3D_F; a particle of MPM3D_START and MPM3D_END has its place, its velocity, C and F.", ""]
    for name, values, count in rows():
        out.append(f"const {name}_COUNT = {count};")
        out.append(f"var {name}: i64[{len(values)}] = {{")
        words = [f"0x{bits(v) & 0xFFFFFFFFFFFFFFFF:016X}" for v in values]
        for k in range(0, len(words), 5): out.append("    " + ", ".join(words[k:k + 5]) + ("," if k + 5 < len(words) else ""))
        out.append("};")
        out.append("")
    return "\n".join(out[:-1]) + "\n"


if __name__ == "__main__":
    path = sys.argv[1] + "/tests/mpm3d_rows.cyr"
    if "--write" in sys.argv:
        open(path, "w").write(text())
        print("written")
    elif open(path).read() == text():
        print("tests/mpm3d_rows.cyr is current")
    else:
        sys.exit("tests/mpm3d_rows.cyr differs from what the reference computes")
