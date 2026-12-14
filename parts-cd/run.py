from time import perf_counter

import mpmath as mp
import numpy as np


REGION = (0, 1, 10, 50)


def zeta(s):
    with mp.workdps(40):
        return complex(mp.zeta(complex(s)))


def log_derivative(s):
    with mp.workdps(40):
        s = mp.mpc(complex(s))
        return complex(mp.zeta(s, derivative=1) / mp.zeta(s))


# C: count and locate roots with rectangular contours.

def contour(box, n):
    left, right, bottom, top = box
    a, b = left + 1j * bottom, right + 1j * bottom
    c, d = right + 1j * top, left + 1j * top
    edges = [(a, b), (b, c), (c, d), (d, a)]
    points = [np.linspace(u, v, n, endpoint=False) for u, v in edges]
    points.append([a])
    return np.concatenate(points)


def trapezoid(points, values):
    return np.sum((values[:-1] + values[1:]) * np.diff(points)) / 2


def count_zeros(box, f=zeta):
    points = contour(box, 256)
    values = np.array([f(s) for s in points])
    if np.min(np.abs(values)) < 1e-5:
        raise ValueError("Contour samples too close to a zero")
    angles = np.angle(values[1:] / values[:-1])
    return round(angles.sum() / (2 * np.pi))


def isolate(box, count, depth=24):
    if count == 0:
        return []
    if count == 1:
        return [box]
    if depth == 0:
        raise ValueError(f"Could not separate roots by height in {box}")

    left, right, bottom, top = box
    for fraction in (0.47, 0.53):
        cut = bottom + fraction * (top - bottom)
        lower = (left, right, bottom, cut)
        upper = (left, right, cut, top)
        try:
            n1 = count_zeros(lower)
            n2 = count_zeros(upper)
        except ValueError:
            continue
        if n1 >= 0 and n2 >= 0 and n1 + n2 == count:
            return isolate(lower, n1, depth - 1) + isolate(upper, n2, depth - 1)
    raise ValueError(f"No valid horizontal cut in {box}")


def moment_root(box, log_f=log_derivative):
    points = contour(box, 512)
    ratio = np.array([log_f(s) for s in points])
    return trapezoid(points, points * ratio) / (2j * np.pi)


def part_c(box=REGION):
    start = perf_counter()
    count = count_zeros(box)
    roots = [moment_root(piece) for piece in isolate(box, count)]
    print(f"  Full strip: {count}, time: {perf_counter() - start:.2f} s")
    return sorted(roots, key=lambda z: z.imag)


# D: use circle samples to find roots of local Taylor polynomials.

def taylor_coefficients(center, radius, k, m, f=zeta):
    angles = 2 * np.pi * np.arange(m) / m
    values = [f(s) for s in center + radius * np.exp(1j * angles)]
    return np.fft.fft(values)[:k + 1] / m


def companion_roots(coefficients):
    matrix = np.eye(len(coefficients) - 1, k=-1, dtype=complex)
    matrix[:, -1] = -coefficients[:-1] / coefficients[-1]
    return np.linalg.eigvals(matrix)


def disk_roots(box, k, m):
    left, right, bottom, top = box
    radius = 2
    roots = []

    for t in np.arange(bottom, top + 2, 2):
        center = (left + right) / 2 + 1j * t
        coefficients = taylor_coefficients(center, radius, k, m)
        for w in companion_roots(coefficients):
            s = center + radius * w
            if left <= s.real <= right and bottom <= s.imag <= top:
                if -1 <= s.imag - t < 1:
                    roots.append(complex(s))

    return sorted(roots, key=lambda z: z.imag)


def part_d(box=REGION):
    for k in (8, 12, 16):
        start = perf_counter()
        roots = disk_roots(box, k, 256)
        elapsed = perf_counter() - start
        residual = max((abs(zeta(s)) for s in roots), default=float("nan"))
        print(f"  K={k}: {len(roots)} roots, max |zeta|={residual:.2e}, {elapsed:.2f} s")
    return roots


def print_roots(roots):
    for i, s in enumerate(roots, start=1):
        print(f"  {i:2}. {s.real:.9f}{s.imag:+.9f}i  "
              f"|zeta|={abs(zeta(s)):.2e}  |Re-1/2|={abs(s.real - 0.5):.2e}")


def plot_zeros(c_roots, d_roots):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    left, right, bottom, top = REGION
    for roots, marker, label in [(c_roots, "o", "C"), (d_roots, "x", "D")]:
        plt.plot([s.real for s in roots], [s.imag for s in roots], linestyle="none",
                 marker=marker, markersize=8 if marker == "o" else 4,
                 markerfacecolor="none", color="black", label=label)
    plt.axvline(0.5, color="black", linestyle="--")
    plt.xlim(left, right)
    plt.ylim(bottom, top)
    plt.xlabel("Re(s)")
    plt.ylabel("Im(s)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("zeros.png", dpi=180)
    plt.close()


if __name__ == "__main__":
    start = perf_counter()
    print("Part C")
    c_roots = part_c()
    print_roots(c_roots)

    print("\nPart D")
    d_roots = part_d()
    print_roots(d_roots)

    plot_zeros(c_roots, d_roots)
    print(f"\nSaved zeros.png. Total time: {perf_counter() - start:.2f} s")
