"""The waves that stand in a structure: -(h^2 / 2m) div grad psi + U psi = E psi in the plane, by finite volumes on the cells of a Box.

A wall may be ideal (psi is 0 on it, and how far it is from the middle of a cell is kept, as in boxes.py) or a step of so many eV. A flux
through a point, in quanta h / e, turns the phase of what goes round it: where nothing goes round, no level moves, whatever the shape. So how
far the levels move with it says whether the wave knows that the structure is closed.

Lengths are in any unit L; energies are then in `scale` = h^2 / 2m per L^2.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

ELECTRON = 0.0380998212                         # eV nm^2: h^2 / 2 m of a free electron
ALIKE = 1e-3                                    # of its energy: levels that are nearer than this are shown as one that goes round


def inside_of(parts, x, y):
    """How deep places are in what the wave may be in: parts are (Region, whether it may), the later over the earlier."""
    _d = np.full(np.broadcast(x, y).shape, -np.inf)
    for _region, _open in parts:
        _r = _region.depth(x, y)
        _d = np.maximum(_d, _r) if _open else np.minimum(_d, -_r)
    return _d


class States:
    """faces: of the cells along x and y; depth(x, y): how deep in the open part; wall: None (ideal) or eV; energy(x, y): U in eV or None;
    scale: h^2 / 2m in eV L^2."""

    def __init__(self, faces, depth, wall=None, energy=None, scale=1.0, mass=None):
        """mass(x, y): against the one that `scale` is of; where it changes, psi' / mass goes on (BenDaniel and Duke). energy and mass may
        want how wide a cell is, to have its share of an edge: they are called with (x, y, widths, heights)."""
        self.faces, self.scale = [np.asarray(_f, float) for _f in faces], scale
        (_fx, _fy) = self.faces
        self.x, self.y = (_fx[1:] + _fx[:-1]) / 2, (_fy[1:] + _fy[:-1]) / 2
        _w, _h = np.diff(_fx), np.diff(_fy)
        _x, _y = self.x[None, :], self.y[:, None]
        _d = np.broadcast_to(depth(_x, _y), (len(_y), _x.size))
        self.depth, self.wall = _d, wall
        self.size = _h[:, None] * _w[None, :]
        self.free = _d > 0 if wall is None else np.ones(_d.shape, bool)
        self._at = np.full(_d.shape, -1)
        self._at[self.free] = np.arange(self.free.sum())
        if not self.free.any():
            raise ValueError("there is no place for a wave")
        _u = np.zeros(_d.shape) if energy is None else np.broadcast_to(energy(_x, _y), _d.shape).astype(float)
        _light = None if mass is None else 1 / np.broadcast_to(mass(_x, _y), _d.shape).astype(float)
        self.mass = None if mass is None else 1 / _light
        if wall is not None:                    # a cell that the edge runs through has its share of the step
            _ry, _rx = np.gradient(np.where(np.isfinite(_d), _d, 0.0), self.y, self.x)
            _across = np.abs(_rx) * _w[None, :] + np.abs(_ry) * _h[:, None]         # of a cell, the way the edge faces
            _u = _u + wall * np.clip(0.5 - _d / np.maximum(_across, 1e-9 * _w.min()), 0, 1)
        self._own, self._links = _u * self.size / scale, []
        for _axis, _gap, _long in ((1, np.diff(self.x)[None, :], _h[:, None]), (0, np.diff(self.y)[:, None], _w[None, :])):
            _a = tuple(slice(None, -1) if _k == _axis else slice(None) for _k in (0, 1))
            _b = tuple(slice(1, None) if _k == _axis else slice(None) for _k in (0, 1))
            _g = np.broadcast_to(_long / _gap, _d[_a].shape)
            if _light is not None:              # through half of a cell and half of the next
                _half = (_w[None, :] if _axis else _h[:, None])
                _wide = np.broadcast_to(_half, _d.shape)
                _g = _g * (_wide[_a] + _wide[_b]) / (_wide[_a] / _light[_a] + _wide[_b] / _light[_b])
            _both = self.free[_a] & self.free[_b]
            self._links.append((_axis, _a, _b, _both, _g))
            self._own[_a] += np.where(_both, _g, 0)
            self._own[_b] += np.where(_both, _g, 0)
            if wall is None:
                for _in, _out in ((_a, _b), (_b, _a)):
                    _cut = self.free[_in] & ~self.free[_out]
                    _t = np.clip(_d[_in] / np.maximum(_d[_in] - _d[_out], 1e-300), 0.02, 1)
                    self._own[_in] += np.where(_cut, _g / _t, 0)
        for _edge, _f, _long in (((slice(None), 0), _w[0], _h), ((slice(None), -1), _w[-1], _h), ((0, slice(None)), _h[0], _w), ((-1, slice(None)), _h[-1], _w)):
            self._own[_edge] += _long / (_f / 2) * (1 if _light is None else _light[_edge])            # psi is 0 at the edge of the box

    def _turn(self, link, flux, about):
        """The phase from a cell to the next one: its share of the way round `about`."""
        _axis, _a, _b, _, _ = link
        _x, _y = np.broadcast_arrays(self.x[None, :] - about[0], self.y[:, None] - about[1])
        _t = np.arctan2(_y, _x)
        _d = _t[_b] - _t[_a]
        return 2 * np.pi * flux * ((_d + np.pi) % (2 * np.pi) - np.pi) / (2 * np.pi)

    def solve(self, count=8, flux=0.0, about=None):
        """(energies in eV, waves [count][y][x] with sum |psi|^2 size = 1)."""
        _n, _root = int(self.free.sum()), np.sqrt(self.size)
        _rows, _columns, _values = [np.arange(_n)], [np.arange(_n)], [(self._own / self.size)[self.free]]
        for _link in self._links:
            _, _a, _b, _both, _g = _link
            _v = -(_g / (_root[_a] * _root[_b]))[_both]
            if flux:
                _v = _v * np.exp(1j * self._turn(_link, flux, about))[_both]
            _i, _j = self._at[_a][_both], self._at[_b][_both]
            _rows += [_i, _j]
            _columns += [_j, _i]
            _values += [np.conj(_v), _v]
        _m = coo_matrix((np.concatenate(_values), (np.concatenate(_rows), np.concatenate(_columns))), shape=(_n, _n)).tocsc()
        _count = min(count, _n - 2)
        _least = float(min(0.0, ((self._own - sum(self._pulled(_l) for _l in self._links)) / self.size)[self.free].min()))
        _e, _v = eigsh(_m, _count, sigma=_least * 1.01 - 1e-9 * abs(_m.diagonal()).max(), which="LM", v0=np.ones(_n, _m.dtype) + 0.3 * np.sin(np.arange(_n)))
        _order = np.argsort(_e)
        _all = np.zeros((_count, *self.free.shape), _v.dtype)
        _all[:, self.free] = _v[:, _order].T
        return _e[_order] * self.scale, _all / _root

    def _pulled(self, link):
        """What links alone put on the diagonal: without it what is left there is U."""
        _, _a, _b, _both, _g = link
        _p = np.zeros(self.free.shape)
        _p[_a] += np.where(_both, _g, 0)
        _p[_b] += np.where(_both, _g, 0)
        return _p

    def moved(self, count=6, about=(0.0, 0.0)):
        """How far each level goes when half a quantum of flux is put through `about`, eV."""
        return self.solve(count, 0.5, about)[0] - self.solve(count)[0]


def going_round(energies, waves, which):
    """The wave of a level; where another is as high, the two as one that goes round."""
    _near = [_i for _i in (which - 1, which + 1) if 0 <= _i < len(energies) and abs(energies[_i] - energies[which]) < ALIKE * abs(energies[which])]
    if not _near or np.iscomplexobj(waves):
        return waves[which]
    _other = _near[0] if len(_near) == 1 else min(_near, key=lambda _i: abs(energies[_i] - energies[which]))
    _a, _b = sorted((which, _other))
    return (waves[_a] + (1j if which == _a else -1j) * waves[_b]) / np.sqrt(2)


def winding(at, about, radius, count=720):
    """How often the phase goes round on a circle about a point; at(x, y): the wave there. None: the wave is 0 somewhere on it."""
    _t = np.linspace(0, 2 * np.pi, count, endpoint=False)
    _v = at(about[0] + radius * np.cos(_t), about[1] + radius * np.sin(_t))
    if not np.iscomplexobj(_v) or np.abs(_v).min() < 1e-3 * np.abs(_v).max():
        return None
    return int(np.rint(np.angle(np.roll(_v, -1) / _v).sum() / (2 * np.pi)))
