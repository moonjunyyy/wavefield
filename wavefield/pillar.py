"""One pillar of finite height on the ground: what it does to any wave, in space.

An outline is raised from the ground to a height. The surface over the outline is carried on above the pillar to the top
of space: outside it a wave is a sum of plane waves of the ground's modes, inside it (over the pillar's top) of the top's
own modes, and the two are matched on it, as the finite elements of vertical.py say. The incoming mode p, order m,
    mode_p(z) J_m(gamma_p r) / J_m(gamma_p R) e^{im theta}    gives outgoing    mode_q(z) H_n(gamma_q r) / H_n(gamma_q R) e^{in theta},
R being the radius of the circle around the outline: out = T in, and base is the same for the wave from above.

A round pillar (RoundPillar) is solved order by order, and its top may be hollow or domed. Any outline (RaisedOutline)
is solved by the boundary integrals of outline.py; its top is flat.
"""
import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.special import hankel1e, jv, jve, jvp

from .outline import Outline


REACH = 10.0  # a mode that has died out by exp(-REACH) on its way is left out


def _spill(x):
    return np.abs(np.imag(x))


def radial_j(m, gamma, r, radius):
    """J_m(gamma r) / J_m(gamma R), and its slope along r."""
    _x, _y = gamma * r, gamma * radius
    _scale = np.exp(_spill(_x) - _spill(_y)) / jve(m, _y)
    return jve(m, _x) * _scale, gamma * (jve(m - 1, _x) - jve(m + 1, _x)) / 2 * _scale


def radial_h(m, gamma, r, radius):
    """H_m(gamma r) / H_m(gamma R), and its slope along r."""
    _x, _y = gamma * r, gamma * radius
    _scale = np.exp(1j * (_x - _y)) / hankel1e(m, _y)
    return hankel1e(m, _x) * _scale, gamma * (hankel1e(m - 1, _x) - hankel1e(m + 1, _x)) / 2 * _scale


class Radii:
    """At most `most` radii from low to high whose values say all of J and H between (of J alone when low is 0), for those of
    the modes that so few do for: `enough`, a mask."""

    def __init__(self, low, high, gamma, most=64):
        _half, _middle = (high - low) / 2, (high + low) / 2
        # Terms of the Chebyshev series fall as rho^-n times the most of the wave on the ellipse of rho: any ellipse is a
        # bound, one that does not reach r = 0 where H is not smooth. Down to e^-37, the last of 64 bits.
        _rho = 1 + np.logspace(-3, 3, 200)
        if low > 0:
            _rho = _rho[_rho < (_middle + np.sqrt(low * high)) / _half]
        _long, _short = (_rho + 1 / _rho) / 2, (_rho - 1 / _rho) / 2
        _x = (gamma * _half)[:, None]
        _grows = np.hypot(_x.imag * _long, _x.real * _short) - np.abs(_x.imag)
        _need = np.ceil(((37 + _grows) / np.log(_rho)).min(axis=1)).astype(int) + 1
        self.enough = _need <= most
        self.count = int(_need[self.enough].max(initial=2))
        self._t = np.cos(np.pi * (np.arange(self.count) + 0.5) / self.count)
        self.r, self._half, self._middle = _middle + _half * self._t, _half, _middle

    def to(self, r):
        """[radius, place]: what takes the values at these radii to those at r."""
        _order = np.arange(self.count)
        _series = 2 / self.count * np.cos(np.outer(np.arccos(self._t), _order))
        _series[:, 0] /= 2
        return _series @ np.cos(np.outer(_order, np.arccos(np.clip((r - self._middle) / self._half, -1, 1))))


class Interface:
    """Where two regions meet, one floor lower than the other: which node values are unknown there, what they are to
    either region, and what the wave from above adds. low and high name the regions by floor, wherever they lie."""

    def __init__(self, vertical, one, other, rise):
        self.low, self.high = _low, _high = (one, other) if one.floor <= other.floor else (other, one)
        self.zero = vertical.wall == "zero"
        self.nodes = _high.nodes if self.zero and _low is not _high else _low.nodes
        _z = vertical.z
        _change = lambda z: _low.returned(rise)(z) - _high.returned(rise)(z)  # noqa: E731
        _over = _z.real >= _high.floor - 1e-12
        _all = np.zeros(vertical.count, complex)
        if self.zero:   # unknown: the wave over the high floor without its background; below, the low side ends at 0
            _all[_over] = -_change(_z[_over])
            _all[~_over] = -_low.background(rise)(_z[~_over])
            self.extra_low, self.extra_high = _all[_low.nodes], np.zeros(len(_high.nodes))
        else:           # unknown: the wave on the low side
            _all[_over] = _change(_z[_over])
            self.extra_low, self.extra_high = np.zeros(len(_low.nodes)), _all[_high.nodes]
        _load = vertical.weigh(_change, _high.floor)
        if not self.zero and _high.floor > _low.floor:
            _load = _load + vertical.weigh(_low.background(rise), _low.floor, _high.floor)
        self.load = _load[self.nodes]                       # the difference of the backgrounds' slopes, low - high

    def to(self, region):
        """(matrix from the unknowns to a region's mode coefficients, what is added to them)."""
        _shared, _mine, _theirs = np.intersect1d(region.nodes, self.nodes, return_indices=True)
        _matrix = np.zeros((len(region.gamma), len(self.nodes)), complex)
        _matrix[:, _theirs] = region.weights[:, _mine]
        return _matrix, region.weights @ (self.extra_low if region is self.low else self.extra_high)


class Pillar:
    """What both kinds share. kept: how many of the ground's modes reach a neighbour, `gap` away wall to wall."""

    def __init__(self, vertical, height, radius, rise, along, orders, gap=None):
        self.vertical, self.height, self.radius = vertical, float(height), float(radius)
        self.rise, self.along, self.orders = rise, along, orders  # the wave's vertical and level wavenumbers
        self.m = np.arange(-orders, orders + 1)
        self.outside, self.over = vertical.region(0.0), vertical.region(height)
        self.kept = int((self.outside.gamma.imag * (gap or 0.0) < REACH).sum()) if gap else 0
        # the wave on the outline from the top up by one radius (or to the end of real space): the signal at the tip
        _high = min(self.height + self.radius, vertical.end)
        _x, _w = np.polynomial.legendre.leggauss(12)
        self._tip_z = self.height + (_high - self.height) * (_x + 1) / 2
        self._tip_w = _w / 2
        self._tip_modes = vertical.sample(self._tip_z)[:, self.outside.nodes] @ self.outside.modes
        self._tip_back = self.outside.background(rise)(self._tip_z)


class RoundPillar(Pillar):
    """A round pillar. profile: [(outer radius, floor)] from the axis outward; the last one ends at the wall."""

    def __init__(self, vertical, profile, rise, along, orders, gap=None):
        super().__init__(vertical, max(_f for _, _f in profile), profile[-1][0], rise, along, orders, gap)
        self.profile = profile
        _regions = [vertical.region(_f) for _, _f in profile] + [self.outside]
        _joints = [Interface(vertical, _a, _b, rise) for _a, _b in zip(_regions, _regions[1:])]
        self.regions, self.joints = _regions, _joints
        self.steps = [self._order(_m) for _m in range(orders + 1)]
        # what pictures ask for again and again, by region: _waves and _across
        self._known, self._ends = {}, {}

    def _order(self, m):
        """Everything of one order, inner region by region: its slope is (gain) (its outer value) + (own)."""
        _edges = [_r for _r, _ in self.profile]
        _back, _back_n = jv(m, self.along * np.array(_edges)), self.along * jvp(m, self.along * np.array(_edges))
        _gain = np.diag(radial_j(m, self.regions[0].gamma, _edges[0], _edges[0])[1])
        _own = np.zeros(len(_gain), complex)
        _steps = []
        for _i, _joint in enumerate(self.joints):
            _in, _out, _r = self.regions[_i], self.regions[_i + 1], _edges[_i]
            _a, _da = _joint.to(_in)
            _b, _db = _joint.to(_out)
            _da, _db = _da * _back[_i], _db * _back[_i]
            _load = _joint.load * _back_n[_i] * (1 if _out is _joint.low else -1)
            if _i + 1 < len(self.joints):       # a ring: values at both of its edges give its slopes at both
                _far = _edges[_i + 1]
                (_j1, _dj1), (_j2, _dj2) = (radial_j(m, _out.gamma, _at, _far) for _at in (_r, _far))
                (_h1, _dh1), (_h2, _dh2) = (radial_h(m, _out.gamma, _at, _r) for _at in (_r, _far))
                _det = _j1 * _h2 - _h1 * _j2
                _near_in, _near_out = (_dj1 * _h2 - _dh1 * _j2) / _det, (-_dj1 * _h1 + _dh1 * _j1) / _det
                _far_in, _far_out = (_dj2 * _h2 - _dh2 * _j2) / _det, (-_dj2 * _h1 + _dh2 * _j1) / _det
            else:                               # outside: a wave that comes in, and one that leaves
                _near_in = radial_h(m, _out.gamma, _r, _r)[1]
                _near_out = radial_j(m, _out.gamma, _r, _r)[1] - _near_in
            _system = (_b.T * _near_in) @ _b - _a.T @ _gain @ _a
            _right = np.column_stack([-(_b.T * _near_out),
                                      _a.T @ (_gain @ _da + _own) - _b.T @ (_near_in * _db) - _load])
            _u = lu_solve(lu_factor(_system), _right)
            _in_value = _a @ _u
            _in_value[:, -1] += _da
            _value = _b @ _u
            _value[:, -1] += _db
            _steps.append((_in_value, _value))
            if _i + 1 < len(self.joints):
                _gain = _far_in[:, None] * _value[:, :-1] + np.diag(_far_out)
                _own = _far_in * _value[:, -1]
        return _steps

    def scatter(self):
        """(T, base): out of every mode from the kept ones, and from the wave from above, as [mode, order, mode, order]."""
        _all, _q = len(self.outside.gamma), len(self.m)
        _t, _base = np.zeros((_all, _q, self.kept, _q), complex), np.zeros((_all, _q, _q), complex)
        for _i, _m in enumerate(self.m):
            _value = self.steps[abs(_m)][-1][1]
            _t[:, _i, :, _i] = (_value[:, :-1] - np.eye(_all))[:, :self.kept]
            _base[:, _i, _i] = _value[:, -1] * (1 if _m >= 0 else (-1.0) ** _m)
        return _t, _base

    def by_order(self):
        """The same without what is zero, for orders 0, 1, ..: T as [order, mode, kept mode]; base as [order, mode], for
        every order of either sign."""
        _t = np.stack([_steps[-1][1][:, :-1] for _steps in self.steps]) - np.eye(len(self.outside.gamma))
        _base = np.stack([self.steps[abs(_m)][-1][1][:, -1] * (1 if _m >= 0 else (-1.0) ** _m) for _m in self.m])
        return _t[:, :, :self.kept], _base

    def tip(self, out, met, plane):
        """The root mean square of the whole wave on the wall's outline, from the top up by one radius."""
        _wave = self._tip_modes[:, :self.kept] @ met + self._tip_modes @ out \
            + self._tip_back[:, None] * jv(self.m, self.along * self.radius) * plane
        return float(np.sqrt(self._tip_w @ (np.abs(_wave) ** 2).sum(axis=1)))

    def _radial(self, region, r, modes):
        """[order from 0 on] of (J, H) of some of the region's modes, J 1 at its outer edge and H at its inner: [mode, radius]."""
        _gamma, _edge = self.regions[region].gamma[modes, None], self.profile[region][0]
        _inner = self.profile[region - 1][0] if region else 0.0
        # most modes over a top die out next to the edge they begin at: only where there is something left
        _j_at, _h_at = (np.nonzero(_spill(_gamma) * np.abs(r - _from) < 40) for _from in (_edge, _inner))
        _ret = []
        for _m in range(int(self.m[-1]) + 1):
            _j, _h = np.zeros((2, len(_gamma), len(r)), complex)
            _g, _r = _gamma[_j_at[0], 0], r[_j_at[1]]
            _j[_j_at] = jve(_m, _g * _r) / jve(_m, _g * _edge) * np.exp(_spill(_g) * (_r - _edge))
            if region:
                _g, _r = _gamma[_h_at[0], 0], r[_h_at[1]]
                _h[_h_at] = hankel1e(_m, _g * _r) / hankel1e(_m, _g * _inner) * np.exp(1j * _g * (_r - _inner))
            _ret.append((_j, _h))
        return _ret

    def _waves(self, region, r):
        """_radial of all modes at r. The pillars of this kind are many: the slow modes come from a few radii taken once, and
        the others die out so soon that few places are left to them."""
        if region not in self._known:
            _radii = Radii(self.profile[region - 1][0] if region else 0.0, self.profile[region][0], self.regions[region].gamma)
            self._known[region] = _radii, self._radial(region, _radii.r, _radii.enough)
        _radii, _kept = self._known[region]
        _carry, _ret = _radii.to(r), []
        for _slow, _fast in zip(_kept, self._radial(region, r, ~_radii.enough)):
            _both = np.empty((2, len(_radii.enough), len(r)), complex)
            for _k in (0, 1):
                _both[_k, _radii.enough], _both[_k, ~_radii.enough] = _slow[_k] @ _carry, _fast[_k]
            _ret.append(_both)
        return _ret

    def _across(self, region, m):
        """J of _radial at the ring's inner edge and H at its outer, for each mode."""
        if (region, m) not in self._ends:
            _gamma, _edge, _inner = self.regions[region].gamma, self.profile[region][0], self.profile[region - 1][0]
            self._ends[region, m] = radial_j(m, _gamma, _inner, _edge)[0], radial_h(m, _gamma, _edge, _inner)[0]
        return self._ends[region, m]

    def inside(self, z, met, plane, heights):
        """The whole wave over the pillar's top at places z (complex, from the axis) and heights: NaN in the pillar."""
        _ret = np.full((len(heights), len(z)), np.nan + 0j)
        _r, _inner = np.abs(z), 0.0
        _back = (jv(self.m[None, :], self.along * _r[:, None]) * np.exp(1j * np.outer(np.angle(z), self.m))) @ plane
        for _i, (_edge, _floor) in enumerate(self.profile):
            _region = self.regions[_i]
            _here = np.flatnonzero((_r >= _inner) & ((_r < _edge) | (_i + 1 == len(self.profile)) & (_r <= _edge)))
            _open = np.flatnonzero(heights >= _floor)
            if len(_here) and len(_open):
                _sum = np.zeros((len(_region.gamma), len(_here)), complex)
                _waves = self._waves(_i, _r[_here])
                for _n, _m in enumerate(self.m):
                    _out_value, _in_value = self._values(abs(_m), _i, met[:, _n], plane[_n] * (1 if _m >= 0 else (-1.0) ** _m))
                    _j_edge, _h_edge = _waves[abs(_m)]
                    if _i:
                        _j1, _h2 = self._across(_i, abs(_m))
                        _det = _j1 * _h2 - 1
                        _cj, _ch = (_in_value * _h2 - _out_value) / _det, (_out_value * _j1 - _in_value) / _det
                        _radial = _cj[:, None] * _j_edge + _ch[:, None] * _h_edge
                    else:
                        _radial = _out_value[:, None] * _j_edge
                    _sum += _radial * np.exp(1j * _m * np.angle(z[_here]))
                _modes = self.vertical.sample(heights[_open])[:, _region.nodes] @ _region.modes
                _ret[np.ix_(_open, _here)] = _modes @ _sum + np.outer(_region.background(self.rise)(heights[_open]), _back[_here])
            _inner = _edge
        return _ret

    def _values(self, m, ring, met, plane):
        """The mode coefficients of a ring at its outer and inner edges."""
        _steps = self.steps[m]
        _value = np.zeros(len(self.outside.gamma), complex)
        _value[:self.kept] = met
        for _i in range(len(_steps) - 1, ring - 1, -1):
            _value = _steps[_i][0] @ np.append(_value, plane)   # from the region outside joint i to the one inside it
        return _value, (_steps[ring - 1][1] @ np.append(_value, plane) if ring else None)


def hollow(radius, height, depth, rim=0.08, steps=6):
    """The profile of a top with a round dish in it, `depth` at the axis, in steps, inside a flat rim (a share of radius)."""
    if depth <= 0:
        return [(radius, height)]
    if depth >= height:
        raise ValueError("the hollow is deeper than the pillar is high")
    _edge = radius * (1 - rim) * np.sqrt(np.arange(1, steps + 1) / steps)    # rings of one area: equal steps of a parabola
    return [(_r, height - depth * (1 - (_i + 0.5) / steps)) for _i, _r in enumerate(_edge)] + [(radius, height)]


class RaisedOutline(Pillar):
    """Any smooth outline raised to a height, with a flat top. waves: harmonics along the outline (either sign)."""

    def __init__(self, vertical, curve, height, rise, along, orders, gap=None, nodes=None, waves=None, pool=None):
        super().__init__(vertical, height, curve.radius(), rise, along, orders, gap)
        self.curve = curve
        _need = 4 * vertical.k * curve.perimeter() / (2 * np.pi)
        _count = nodes or int(2 ** np.ceil(np.log2(max(128, 2 * _need))))
        self.line = _line = Outline(curve, _count)
        self.waves = waves or max(12, int(_need / 2) + 8)
        self._s = np.arange(-self.waves, self.waves + 1)
        self._wave = np.exp(1j * np.outer(_line.t, self._s))
        self._test = (np.conj(self._wave) * (_line.speed * _line.step)[:, None]).T / (2 * np.pi)
        # a mode this short feels only how the outline bends where it is
        self._short = max(3 * np.abs(_line.bend).max(), 40 / self.radius)
        _run = lambda region, side: list((pool.map if pool else map)(lambda _g: self._plane(_g, side), region.gamma))  # noqa: E731
        self._outer = _run(self.outside, 1)
        _inner = _run(self.over, -1)
        _joint = Interface(vertical, self.over, self.outside, rise)
        _a, _da = _joint.to(self.over)
        _b, _db = _joint.to(self.outside)
        _outer_slope = np.stack([_o[0] for _o in self._outer])
        _system = np.einsum("pu,pst,pv->usvt", _b, _outer_slope, _b, optimize=True) \
            - np.einsum("pu,pst,pv->usvt", _a, np.stack([_i[0] for _i in _inner]), _a, optimize=True)
        _nu, _ns, _nm = len(_joint.nodes), len(self._s), len(self.m)
        _fit = np.linalg.solve(np.conj(self._wave.T) @ self._wave, np.conj(self._wave.T))
        # what comes in: the kept modes, every order; and the wave from above, every order
        _right = np.zeros((_nu, _ns, self.kept + 1, _nm), complex)
        self._come = _come = np.zeros((self.kept, _ns, _nm), complex)
        for _p in range(self.kept):
            _value, _slope = self._regular(self.outside.gamma[_p], self.radius)
            _come[_p] = _fit @ _value
            _right[:, :, _p] = np.einsum("u,st->ust", _b[_p], _outer_slope[_p] @ _come[_p] - self._test @ _slope)
        _value, _slope = self._regular(along, None)
        self._level = _fit @ _value
        _right[:, :, -1] = (np.einsum("pu,pst,p->ust", _a, np.stack([_i[0] for _i in _inner]), _da)
                            - np.einsum("pu,pst,p->ust", _b, _outer_slope, _db)) @ self._level \
            - _joint.load[:, None, None] * (self._test @ _slope)
        _u = lu_solve(lu_factor(_system.reshape(_nu * _ns, -1)), _right.reshape(_nu * _ns, -1)).reshape(_nu, _ns, -1, _nm)
        self._over_value = np.einsum("pu,uscm->pscm", _a, _u)
        self._over_value[:, :, -1] += _da[:, None, None] * self._level
        self._value = np.einsum("pu,uscm->pscm", _b, _u)        # on the outside of the surface, by its harmonics
        self._value[:, :, -1] += _db[:, None, None] * self._level
        self._inner = _inner

    def _regular(self, gamma, radius):
        """J_m(gamma r) e^{im theta} on the outline (over J_m(gamma R), if given) and its slope across it."""
        _z, _n = self.line.z, self.line.normal
        _r, _turn = np.abs(_z)[:, None], np.exp(1j * np.outer(np.angle(_z), self.m))
        if radius:
            _j, _dj = radial_j(self.m[None, :], gamma, _r, radius)
        else:
            _j, _dj = jv(self.m[None, :], gamma * _r), gamma * jvp(self.m[None, :], gamma * _r)
        _across = np.conj(_n) * np.exp(1j * np.angle(_z))
        return _j * _turn, (_across.real[:, None] * _dj - 1j * _across.imag[:, None] * self.m / _r * _j) * _turn

    def _plane(self, gamma, side):
        """For the plane outside (side 1) or inside (-1): (slope from value, both by harmonics; density from value)."""
        _line, _wave = self.line, self._wave
        if abs(gamma) > self._short:
            _along = 1j * self._s[None, :] * _wave / _line.speed[:, None]
            _bend = _line.bend[:, None]
            _g = side * gamma
            _slope = self._test @ ((1j * _g - _bend / 2 - _bend ** 2 / (8j * _g)) * _wave) \
                + (np.conj(_along) * (_line.speed * _line.step)[:, None]).T @ _along / (2 * np.pi) / (2j * _g)
            return _slope, None
        _single, _double, _across, _hyper = _line.operators(gamma)
        _one, _mix = np.eye(_line.count), -1j * max(abs(gamma), 1 / self.radius)
        _density = lu_solve(lu_factor(_double + side * _one + _mix * _single), 2 * _wave)
        return self._test @ (0.5 * (_hyper + _mix * (_across - side * _one)) @ _density), (_density, _mix)

    def _coefficients(self, p, value):
        """The outgoing orders of a wave with this value on the outside of the outline (columns)."""
        if self._outer[p][1] is None:
            return np.zeros((len(self.m), value.shape[-1]), complex)
        _gamma, (_density, _mix), _line = self.outside.gamma[p], self._outer[p][1], self.line
        _here, _slope = self._regular(_gamma, self.radius)
        # i/4 J(source) H(point), in terms of both over their size at R
        _x = _gamma * self.radius
        _pair = jve(self.m, _x) * hankel1e(self.m, _x) * np.exp(_spill(_x) + 1j * _x)
        # conjugate only the turn: J_{-m} e^{-im theta} / J_{-m}(R) = J_m e^{-im theta} / J_m(R)
        _here, _slope = _here[:, ::-1], _slope[:, ::-1]
        return 0.25j * _line.step * _pair[:, None] * (((_slope + _mix * _here) * _line.speed[:, None]).T @ (_density @ value))

    def scatter(self):
        _all, _q = len(self.outside.gamma), len(self.m)
        _ret = np.zeros((_all, _q, self.kept + 1, _q), complex)
        for _p in range(_all):
            _out = self._value[_p].copy()
            if _p < self.kept:
                _out[:, _p] -= self._come[_p]
            _ret[_p] = self._coefficients(_p, _out.reshape(len(self._s), -1)).reshape(_q, self.kept + 1, _q)
        return _ret[:, :, :-1], _ret[:, :, -1]

    def _drive(self, met, plane):
        return np.concatenate([met, plane[None]])

    def tip(self, out, met, plane):
        _value = np.einsum("pscm,cm->ps", self._value, self._drive(met, plane))
        _wave = self._tip_modes @ _value + np.outer(self._tip_back, self._level @ plane)
        _weight = self.line.speed / self.line.speed.sum()
        return float(np.sqrt(self._tip_w @ (np.abs(_wave @ self._wave.T) ** 2 @ _weight)))

    def _near(self, gamma, layers, value, z):
        """The wave of the layers at places z."""
        _density, _mix = layers
        _line, _detail = self.line, 6
        _fine = _detail * _line.count
        _spectrum = np.fft.fft(_density @ value)
        _padded = np.zeros(_fine, complex)
        _padded[:_line.half], _padded[-_line.half:] = _spectrum[:_line.half], _spectrum[-_line.half:]
        _dense = np.fft.ifft(_padded) * _detail * 2 * np.pi / _fine
        _t = 2 * np.pi * np.arange(_fine) / _fine
        _d = self.curve.at(_t, 1)
        _diff = self.curve.at(_t)[None, :] - z[:, None]
        _r = np.maximum(np.abs(_diff), 1e-9 * self.radius)
        _turn = np.exp(1j * gamma * _r)
        _n = -1j * _d
        return 0.25j * ((hankel1e(0, gamma * _r) * _turn) @ (_mix * np.abs(_d) * _dense) - gamma * (
            hankel1e(1, gamma * _r) * _turn / _r * (_n.real * _diff.real + _n.imag * _diff.imag)) @ _dense)

    def inside(self, z, met, plane, heights):
        """The whole wave within the circle around the outline: over the top, and beside the wall."""
        _drive = self._drive(met, plane)
        _in = self.curve.contains(z)
        _ret = np.full((len(heights), len(z)), np.nan + 0j)
        _back = (jv(self.m[None, :], self.along * np.abs(z)[:, None]) * np.exp(1j * np.outer(np.angle(z), self.m))) @ plane
        for _part, _region, _planes, _value in ((_in, self.over, self._inner, self._over_value),
                                                (~_in, self.outside, self._outer, self._value)):
            _open = np.flatnonzero(heights >= _region.floor)
            if not _part.any() or not len(_open):
                continue
            _sum = np.zeros((len(_region.gamma), _part.sum()), complex)
            for _p, _gamma in enumerate(_region.gamma):
                if _planes[_p][1] is None:
                    continue
                _have = np.einsum("scm,cm->s", _value[_p], _drive)
                if _region is self.outside and _p < self.kept:
                    _have = _have - self._come[_p] @ met[_p]
                    _r = np.abs(z[_part])
                    _sum[_p] += (radial_j(self.m[None, :], _gamma, _r[:, None], self.radius)[0]
                                 * np.exp(1j * np.outer(np.angle(z[_part]), self.m))) @ met[_p]
                _sum[_p] += self._near(_gamma, _planes[_p][1], _have, z[_part])
            _modes = self.vertical.sample(heights[_open])[:, _region.nodes] @ _region.modes
            _ret[np.ix_(_open, np.flatnonzero(_part))] = _modes @ _sum + np.outer(
                _region.background(self.rise)(heights[_open]), _back[_part])
        return _ret
