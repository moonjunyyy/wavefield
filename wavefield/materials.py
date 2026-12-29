"""What things are made of, all against the vacuum: `band` is minus the electron affinity, so that a tube, a dot, a shell and a polymer meet
at the energies they have. And what sits on their surfaces.

    from wavefield.materials import carboxyl, gold, nanotube, polymer, silica
    d.fill(polymer())
    d.put(silica, circle(3), height=8, surface=carboxyl(per_nm2=2, ionised=0.3))

`source` says where a number is from. "usual" means a value that is commonly used and was not looked up for this program: put in your own,
as replace(silica, band=-1.1). A surface moves the energies of what it covers by tenths of an eV, so none of these is better than that.
"""
import math
from dataclasses import dataclass, replace

from scipy.optimize import brentq
from scipy.special import j0, j1, k0e, k1e

C = 0.0380998212                                # hbar^2 / 2 m_e, eV nm^2
DEBYE = 0.0208194                               # e nm


@dataclass(frozen=True)
class Material:
    """mass: of an electron in it, in its own mass. permittivity: relative. band: eV, the lowest energy an electron can have in it.
    gap: from there down to the highest filled one, where a hole lives; hole: its mass. metal: its work function; no wave is followed in it.
    along: the mass along a thread, where `mass` is the one across it. radius, level: of a thread so thick whose lowest wave has this energy
    where it stands; `band` is then found for what is round it."""
    name: str
    mass: float = 1.0
    permittivity: float = 1.0
    band: float = 0.0
    gap: float | None = None
    hole: float | None = None
    metal: float | None = None
    along: float | None = None
    radius: float | None = None
    level: float | None = None
    source: str = ""

    def of_holes(self):
        """The same for a hole: its energy is counted downward."""
        if self.metal is not None:
            return self
        if self.gap is None or self.hole is None:
            raise ValueError(f"{self.name}: a hole needs a gap and a mass of its own: material(.., gap=.., hole=..)")
        return replace(self, mass=1.0 if self.along else self.hole, along=self.hole if self.along else None, band=self.gap - self.band,
                       level=None if self.level is None else self.gap - self.level)

    def standing_in(self, other):
        """The band of a thread, such that its lowest wave has the energy `level` in the midst of this other material."""
        if self.level is None:
            return self.band
        _wall = other.band
        if self.level >= _wall:
            raise ValueError(f"{self.name}: its level {self.level:.2f} eV is above the band of {other.name}, so nothing holds an electron in it")
        _q = math.sqrt((_wall - self.level) * other.mass / C)
        _out = _q * k1e(_q * self.radius) / k0e(_q * self.radius) / other.mass

        def miss(k):
            return k * j1(k * self.radius) / self.mass - _out * j0(k * self.radius)
        _k = brentq(miss, 1e-9, 2.404825557 / self.radius)
        return self.level - C * _k**2 / self.mass


def nanotube(n, m, work=4.66, permittivity=5.0, across=1.0):
    """A single-walled carbon nanotube of these indices; one with n - m a multiple of 3 is a metal.

    Its waves round the wall are in the gap already (2 hbar v / 3 per radius), so the thread that stands for it is as thick as the tube with its
    electrons, free along it with the mass gap / 2 v^2, and its lowest wave lies where the tube's does. Its two valleys are not counted twice."""
    _d = 0.246 * math.sqrt(n * n + n * m + m * m) / math.pi
    _name, _radius = f"({n},{m})", _d / 2 + 0.17
    if (n - m) % 3 == 0:
        return Material(_name, metal=work, permittivity=permittivity, radius=_radius, source="work function: Shan and Cho 2005, tubes wider than 1 nm; no gap by zone folding")
    _hv = 0.5325                                # hbar v of graphene at 8.1e5 m/s, eV nm
    _gap = 4 * _hv / 3 / _d
    _mass = _gap / 2 / (_hv**2 / (2 * C))       # gap / 2 = m v^2
    return Material(_name, mass=across, permittivity=permittivity, gap=_gap, hole=_mass, along=_mass, radius=_radius, level=_gap / 2 - work,
                    source="gap and mass: zone folding with v = 8.1e5 m/s; middle of the gap: Shan and Cho 2005 (4.66 eV for tubes wider than 1 nm)")


silica = Material("silica", mass=0.5, permittivity=3.9, band=-0.9, gap=9.0, hole=5.0, source="affinity 0.9, gap 9.0, permittivity 3.9: US 6979607; mass 0.5: Weinberg; mass of a hole: usual")
gold = Material("gold", metal=5.1, source="5.1 +- 0.1 eV of films; 4.75 .. 5.25 by how it was kept in air (Turetta and others 2021)")
# Of dots with ligands on them, by photoemission: the surface is in the number. A table for clean bulk says about 1 eV more (4.95 for CdSe).
_DOTS = "affinity and gap: arXiv 2406.17366, photoemission of capped dots of 7 .. 11 nm"
cadmium_selenide = Material("CdSe", mass=0.112, permittivity=9.29, band=-3.82, gap=1.75, hole=0.45, source=_DOTS + "; mass, permittivity: arXiv 2212.02212; mass of a hole: usual")
cadmium_sulfide = Material("CdS", mass=0.20, permittivity=8.28, band=-3.64, gap=2.50, hole=0.70, source=_DOTS + "; masses: US 12211591; permittivity: arXiv 2212.02212")
zinc_sulfide = Material("ZnS", mass=0.28, permittivity=8.9, band=-3.9, gap=3.7, hole=0.6, source="usual")
cesium_lead_bromide = Material("CsPbBr3", mass=0.20, permittivity=7.3, band=-3.4, gap=2.3, hole=0.20, source="masses: calculated, arXiv 2603.22575; the rest: usual")


def polymer(affinity=2.0, gap=6.0, permittivity=3.0, mass=1.0, name="polymer"):
    """What the rest is mixed into. Its numbers depend on which it is and how much water is in it: these are only of the usual size."""
    return Material(name, mass=mass, permittivity=permittivity, band=-affinity, gap=gap, hole=mass, source="of the usual size, not of a polymer in particular")


def cmc(affinity=2.0, permittivity=5.0):
    """Carboxymethyl cellulose, dry, as its sodium salt. Its groups are said with carboxymethyl(), where it lies on something; those in the midst of it
    point every way and are left out, though each pair of COO- and Na+ makes the energy round it uneven."""
    return Material("CMC", mass=1.0, permittivity=permittivity, band=-affinity, gap=6.0, hole=1.0, source="of the usual size, not looked up")


def pvp(affinity=2.0, permittivity=4.0):
    """Polyvinylpyrrolidone, dry."""
    return Material("PVP", mass=1.0, permittivity=permittivity, band=-affinity, gap=6.0, hole=1.0, source="of the usual size, not looked up")


def blend(a, b, share):
    """Two that are mixed more finely than an electron can tell, `share` of b."""
    _of = lambda _x, _y: (1 - share) * _x + share * _y      # noqa: E731
    return Material(f"{a.name}+{b.name}" if 0 < share < 1 else b.name if share else a.name, mass=1 / _of(1 / a.mass, 1 / b.mass), permittivity=_of(a.permittivity, b.permittivity),
                    band=_of(a.band, b.band), gap=_of(a.gap, b.gap), hole=1 / _of(1 / a.hole, 1 / b.hole), source=f"{a.name}: {a.source}; {b.name}: {b.source}")


# ── surfaces ──

@dataclass(frozen=True)
class Surface:
    """A layer on a body: so thick, of this material, with groups on it. dipole: debye of each, straight out, above 0 when its positive end is
    outside. charge: of each, in e; what it lacks is spread evenly in what fills the device."""
    material: Material
    thickness: float
    per_nm2: float = 0.0
    dipole: float = 0.0
    charge: float = 0.0


def ionised(ph, pka=4.76):
    """The share of an acid that has given its proton away in water."""
    return 1 / (1 + 10 ** (pka - ph))


CITRIC = (3.13, 4.76, 6.40)                     # its three carboxyl groups


def carboxyl(per_nm2=2.0, ionised=0.0, thickness=0.7, counter=0.3, dipole=0.0, free=False, permittivity=3.0, affinity=1.0, mass=1.0):
    """Carboxyl groups, as of citric acid or a sugar acid. ionised: the share that is COO- (ionised(pH) says it of water; dried, it is for you
    to say). counter: nm from a COO- out to its Na+ or H3O+, which makes a dipole of the two; free: the counterions are anywhere outside instead.
    dipole: debye of a COOH that is whole, straight out (one group has about 1.7, but they seldom all point one way).
    On gold 0.8 to 4.7 citrates for each nm2 have been found (Nature Communications 2020, 11, 5422 gathers them), with three groups each."""
    if not 0 <= ionised <= 1:
        raise ValueError("ionised is a share, 0 .. 1")
    return Surface(Material("carboxyl", mass=mass, permittivity=permittivity, band=-affinity, gap=7.0, hole=mass, source="of the usual size"), thickness, per_nm2,
                   (0.0 if free else ionised * counter / DEBYE) + (1 - ionised) * dipole, -ionised if free else 0.0)


def carboxymethyl(ds=0.75, ph=7.0, outward=1.0, counter=0.3, thickness=0.6, permittivity=5.0, affinity=2.0):
    """A layer of CMC on something. ds: carboxymethyls for each glucose; a glucose lies on about 0.4 nm2 (0.515 nm of the chain, 0.8 nm wide), so ds / 0.4
    of them for each nm2. How many are COO-: by an apparent pKa of 3.8 (ds 0.75 in little salt), all but 0.1 % at pH 7; washing with
    pure water takes the salt away and not the Na+ that each COO- keeps. outward: how far COO- to Na+ points away from what is covered, all: 1,
    every way alike: 0, all inward: -1. That is not known, and the sign of the step hangs on it."""
    if not -1 <= outward <= 1:
        raise ValueError("outward is from -1 to 1")
    return Surface(cmc(affinity, permittivity), thickness, ds / 0.4, outward * ionised(ph, 3.8) * counter / DEBYE)


# ── what is stirred in ──

@dataclass(frozen=True)
class Ball:
    """Grains of this radius; spread: how much the radii differ, as a share (a standard deviation)."""
    material: Material
    radius: float
    spread: float = 0.0
    surface: Surface | None = None


@dataclass(frozen=True)
class Rod:
    """Threads with round ends. radius None: the material's own, as of a nanotube. upright: 0 every way alike, 1 all along z."""
    material: Material
    length: float
    radius: float | None = None
    upright: float = 0.0
    surface: Surface | None = None


__all__ = ["Ball", "CITRIC", "DEBYE", "Material", "Rod", "Surface", "blend", "cadmium_selenide", "cadmium_sulfide", "carboxyl", "carboxymethyl", "cesium_lead_bromide", "cmc", "gold", "ionised", "nanotube", "polymer", "pvp", "replace", "silica",
           "zinc_sulfide"]
