"""The wave around one outline, from its shape alone: (laplacian + k^2) psi = 0 outside, a wall condition on it.

wall "zero": psi = 0. wall "free": the slope of psi across the wall = 0.
Boundary integral equation (outline.py); the two-layer ansatz has no false resonances. What a shape does to any wave is
its matrix T: the incident sum_n a_n J_n(kr) e^{in theta} gives the outgoing sum_m (T a)_m H_m(kr) e^{im theta}. arrangement.py takes T.
"""
import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.special import hankel1, jv, jvp

from .outline import Outline

WALLS = ("zero", "free")


def orders_for(kr):
    """How many angular orders a circle of this k r needs (either sign)."""
    return int(np.ceil(kr + 4.0 * np.cbrt(kr) + 4))


class ShapeWave:
    """The solution for one outline, wall and wavenumber. T, orders, error (how far T is from losing nothing)."""

    def __init__(self, curve, k, wall="zero", nodes=None, orders=None, tolerance=1e-6, most=2048):
        if wall not in WALLS:
            raise ValueError(f"wall: {wall!r} is not one of {WALLS}")
        if not k > 0:
            raise ValueError("k must be above 0")
        self.curve, self.k, self.wall = curve, float(k), wall
        self.radius = curve.radius()
        self.orders = orders or orders_for(self.k * self.radius)
        self.m = np.arange(-self.orders, self.orders + 1)
        _n = nodes or max(64, 2 * int(np.ceil(4 * self.k * curve.perimeter() / (2 * np.pi))))
        while True:
            self._solve(_n)
            if nodes or self.error < tolerance or 2 * _n > most:
                break
            _n *= 2

    def _solve(self, count):
        _k = _eta = self.k
        _outline = Outline(self.curve, count)
        self.t, self.speed, self.normal = _outline.t, _outline.speed, _outline.normal
        _z = self.z = _outline.z
        _single, _double, _slope, _hyper = _outline.operators(_k)
        _one = np.eye(_outline.count)

        _rho, _theta = np.abs(_z), np.angle(_z)
        _wave = jv(self.m[None, :], _k * _rho[:, None]) * np.exp(1j * np.outer(_theta, self.m))
        _radial = np.conj(self.normal) * np.exp(1j * _theta)  # normal . r^ + i normal . theta^ .. as a pair
        _over = jv(self.m[None, :] - 1, _k * _rho[:, None]) + jv(self.m[None, :] + 1, _k * _rho[:, None])  # 2 m J / kr
        _wave_n = _k * np.exp(1j * np.outer(_theta, self.m)) * (
            np.real(_radial)[:, None] * jvp(self.m[None, :], _k * _rho[:, None])
            - 1j * np.imag(_radial)[:, None] * _over / 2)
        if self.wall == "zero":
            _layers = (_double + _one, -1j * _eta * _single)            # psi of the ansatz on the wall, times 2
            _system, _rhs = sum(_layers), -2 * _wave
            self._mix = (1.0, -1j * _eta)                               # double, single
        else:
            _system, _rhs = (_slope - _one) + 1j / _eta * _hyper, -2 * _wave_n
            self._mix = (1j / _eta, 1.0)
        self.density = lu_solve(lu_factor(_system), _rhs)               # a column for each incident order
        _a, _b = self._mix
        if self.wall == "zero":  # what is left on the wall: the slope of psi, or psi
            self.trace = _wave_n + 0.5 * (_a * _hyper + _b * (_slope - _one)) @ self.density
        else:
            self.trace = _wave + 0.5 * (_a * (_double + _one) + _b * _single) @ self.density
        # far away each layer is a sum of H_m e^{im theta}, with coefficients (i/4) of J_m e^{-im theta'} at the source
        self.T = 0.25j * _outline.step * (self.speed[:, None] * (_a * np.conj(_wave_n) + _b * np.conj(_wave))).T @ self.density
        _s = np.eye(len(self.m)) + 2 * self.T
        self.error = float(np.abs(_s.conj().T @ _s - np.eye(len(self.m))).max())
        self.nodes = _outline.count

    def response(self, incident):
        """The wall signal for these incident coefficients: the root mean square of `trace` along the wall."""
        return np.sqrt(((np.abs(self.trace @ incident) ** 2).T @ self.speed) / self.speed.sum())

    def layers(self, incident, detail=8):
        """(place, ds, slope, height) of `detail` times as many nodes: the two layers that scatter this incident wave."""
        _fine, _half = detail * self.nodes, self.nodes // 2
        _spectrum = np.fft.fft(self.density @ incident)
        _padded = np.zeros(_fine, complex)
        _padded[:_half], _padded[-_half:] = _spectrum[:_half], _spectrum[-_half:]
        _density = np.fft.ifft(_padded) * detail * 2 * np.pi / _fine
        _t = 2 * np.pi * np.arange(_fine) / _fine
        _d = self.curve.at(_t, 1)
        return self.curve.at(_t), -1j * _d, _density * self._mix[0], np.abs(_d) * _density * self._mix[1]

    def near(self, z, layers, table=None):
        """psi scattered to a list of points outside the wall, however close to the shape, from its layers."""
        _source, _normal, _double, _single = layers
        _diff = _source[None, :] - z[:, None]
        _r = np.maximum(np.abs(_diff), 1e-9 * self.radius)
        _h0, _h1 = table(self.k * _r) if table else (hankel1(0, self.k * _r), hankel1(1, self.k * _r))
        return 0.25j * (_h0 @ _single - self.k * (_h1 / _r * (_normal.real * _diff.real + _normal.imag * _diff.imag)) @ _double)


def plane_wave(k, m, angle=0.0, at=0.0):
    """Coefficients about the point `at` (complex) of exp(i k . r), going toward `angle`."""
    _phase = np.exp(1j * k * np.real(np.conj(np.exp(1j * angle)) * np.asarray(at)))
    return _phase[..., None] * 1j ** (m % 4) * np.exp(-1j * m * angle)


class HankelTable:
    """H_0 and H_1 for x from low to high by a table, good to about 1e-6: for a picture of very many points."""

    def __init__(self, low, high, count=8192):
        self._log = np.linspace(np.log(low), np.log(high), count)
        _x = np.exp(self._log)
        self._smooth = [hankel1(_i, _x) * np.exp(-1j * _x) for _i in (0, 1)]  # without its oscillation

    def __call__(self, x):
        _at, _turn = np.log(x), np.exp(1j * x)
        return [np.interp(_at, self._log, _s) * _turn for _s in self._smooth]


def outgoing(z, k, m, coefficients, table=None):
    """sum_m coefficients[m] H_m(k|z|) e^{i m arg z}, m from -M to M, by the recurrence of H."""
    _x = k * np.abs(z)
    _turn = z / np.abs(z)
    _most = int(m[-1])
    _low, _high = table(_x) if table else (hankel1(0, _x), hankel1(1, _x))
    _sum = coefficients[_most] * _low
    _spin = np.ones_like(_turn)
    for _m in range(1, _most + 1):
        _spin = _spin * _turn
        _sum = _sum + _high * (coefficients[_most + _m] * _spin + (-1) ** _m * coefficients[_most - _m] * np.conj(_spin))
        _low, _high = _high, 2 * _m / _x * _high - _low
    return _sum
