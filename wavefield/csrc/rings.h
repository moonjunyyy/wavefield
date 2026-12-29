#ifndef WAVEFIELD_RINGS_H
#define WAVEFIELD_RINGS_H

#include <complex>

namespace wavefield {

using Complex = std::complex<double>;
constexpr int MOST_TURNS = 12, MOST_NODES = 24;

/* A surface that goes round the z axis, as panels of `order` Gauss-Legendre nodes along its line; what lies on it is a sum of e^{i m a},
   a being the angle round the axis. Under it is a plane at z = 0 that holds the potential at 0: each ring has its opposite image there. */
struct Surface
{
    int panels = 0, order = 0;
    const double *r = nullptr, *z = nullptr;    // of the nodes
    const double *weight = nullptr;             // a length along the line for each node
    int nodes() const { return panels * order; }
};

/* out [turns + 1][targets][nodes]: the field along the normal at targets (r, z) of the density 1 at each node, for m = 0 .. turns. Also
   where a target lies on the surface: then what comes from the rest of it. eps0 = 1. */
void normal_field(const Surface& s, int turns, long targets, const double* r, const double* z, const double* nr, const double* nz, double* out, int threads);

/* out [targets][nodes][2 turns + 1]: the same of m = -turns .. turns, at places (x, y, z) that are far from the rings against the step between them. */
void normal_far(const Surface& s, int turns, long targets, const double* places, const double* normals, Complex* out, int threads);

/* adds to out [targets][4] the potential and the field (x, y, z) at places [targets][3] of a density [nodes][2 turns + 1], near or far. */
void field(const Surface& s, int turns, const Complex* density, long targets, const double* places, Complex* out, int threads);

} // namespace wavefield
#endif // WAVEFIELD_RINGS_H
