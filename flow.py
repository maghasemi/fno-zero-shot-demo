"""The "classic solver": 2D swirling flow in a periodic box, using only numpy.

It solves the 2D Navier-Stokes equations for the vorticity w (how fast the fluid spins at each point):

    dw/dt + u . grad(w) = nu * laplacian(w) + f

with the forcing f from the FNO paper (Li et al. 2021) and random smooth starting swirls like theirs.
Derivatives are taken with Fourier transforms; time steps use fourth-order Runge-Kutta.
"""
import numpy as np


def wavenumbers(n):
    k = np.fft.fftfreq(n, d=1.0 / n)
    return np.meshgrid(k, k, indexing="xy")


def random_start(n, seed, alpha=2.5, tau=7.0):
    """A random smooth field, scaled so its largest value is 1."""
    rng = np.random.default_rng(seed)
    kx, ky = wavenumbers(n)
    size = (4 * np.pi**2 * (kx**2 + ky**2) + tau**2) ** (-alpha / 2)
    size[0, 0] = 0
    waves = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) * size
    f = np.real(np.fft.ifft2(waves)) * n * n
    return (f / (np.abs(f).max() + 1e-12)).astype(np.float32)


def simulate(start, T=1.0, nu=1e-3):
    """Run the solver from `start` (an n x n vorticity field) and return the field T seconds later."""
    n = start.shape[-1]
    kx, ky = wavenumbers(n)
    k2 = 4 * np.pi**2 * (kx**2 + ky**2)
    k2_safe = k2.copy()
    k2_safe[0, 0] = 1.0
    # Products of waves create waves too fine for the grid. These two masks remove them.
    dealias = (np.abs(kx) <= n / 3) & (np.abs(ky) <= n / 3)
    smooth = np.exp(-36 * ((np.abs(kx) / (n / 2)) ** 36 + (np.abs(ky) / (n / 2)) ** 36))

    x = np.arange(n) / n
    X, Y = np.meshgrid(x, x, indexing="xy")
    force = np.fft.fft2(0.1 * (np.sin(2 * np.pi * (X + Y)) + np.cos(2 * np.pi * (X + Y))))

    def push(wh):
        """Forcing minus transport, and the top speed (used to pick a safe time step)."""
        psi = wh / k2_safe
        psi[0, 0] = 0
        u = np.real(np.fft.ifft2(2j * np.pi * ky * psi))
        v = np.real(np.fft.ifft2(-2j * np.pi * kx * psi))
        wx = np.real(np.fft.ifft2(2j * np.pi * kx * wh))
        wy = np.real(np.fft.ifft2(2j * np.pi * ky * wh))
        return force - np.fft.fft2(u * wx + v * wy) * dealias, max(np.abs(u).max(), np.abs(v).max())

    wh, t = np.fft.fft2(start.astype(np.float64)), 0.0
    while t < T - 1e-12:
        a, speed = push(wh)
        h = min(1e-2, 0.5 / (n * speed + 1e-9), T - t)
        E = np.exp(-nu * k2 * h / 2)  # viscosity is solved exactly
        a = h * a
        b = h * push(E * (wh + a / 2))[0]
        c = h * push(E * wh + b / 2)[0]
        d = h * push(E * E * wh + E * c)[0]
        wh = (E * E * wh + (E * E * a + 2 * E * (b + c) + d) / 6) * smooth
        t += h
    return np.real(np.fft.ifft2(wh)).astype(np.float32)


def make_pairs(count, n, first_seed, T=1.0, nu=1e-3):
    """`count` examples of (flow now, flow T seconds later) on an n x n grid."""
    now, later = [], []
    for i in range(count):
        start = 2.0 * random_start(n, seed=first_seed + i)
        now.append(start)
        later.append(simulate(start, T, nu))
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{count} flows", flush=True)
    return np.array(now), np.array(later)


def coarsen(f, s):
    """Shrink a field by averaging s x s blocks of points."""
    n = f.shape[-1]
    return f.reshape(*f.shape[:-2], n // s, s, n // s, s).mean(axis=(-1, -3)).astype(np.float32)
