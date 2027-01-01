#ifndef WAVEFIELD_GRID_H
#define WAVEFIELD_GRID_H

#include "device/crew.h"

#include <string>

namespace wavefield {

/* A = - div (c grad) + v on the cells of a box, as a symmetric matrix: `own` is its diagonal, x, y, z the couplings through the
   faces, each with the cell after it. The first face of a row couples it with the last cell: 0 where the box is closed. */
template <typename R>
struct GridOf
{
    int nx, ny, nz;
    const R *x, *y, *z, *own;
    /* more of it, of a few rows: the entries of rows[i] are starts[i] .. starts[i + 1] of columns and values */
    int extra = 0;
    const int *rows = nullptr, *starts = nullptr, *columns = nullptr;
    const R* values = nullptr;
    long cells() const { return static_cast<long>(nx) * ny * nz; }
};
using Grid = GridOf<double>;

/* out = a (A u - shift u) + b out, for rows first .. last of the ny nz rows */
void apply(const Grid& grid, const double* u, double a, double shift, double b, double* out, int first, int last);

/* Each of `count` vectors through a Chebyshev polynomial of A that is small on cut .. top and grows below: 1 at `bottom`.
   single: reckoned in numbers of 32 bits, which go through memory twice as fast; what comes out is as good as it is measured to be. */
void filter(const Grid& grid, double* block, int count, int degree, double bottom, double cut, double top, bool single, int threads);

extern const char* const GRID_KERNELS;
/* filter and solve on a card, "opencl" or "cuda" (grid_card.cpp); solve in 64 bits */
void filter_on_card(const Grid& grid, double* block, int count, int degree, double bottom, double cut, double top, bool single, const std::string& device);
struct Solved { int turns; double left; };
Solved solve_on_card(const Grid& grid, const double* right, double* x, double tolerance, int most, bool floating, const std::string& device);

/* A block -> out */
void apply(const Grid& grid, const double* block, int count, double* out, int threads);

/* A x = right by conjugate gradients from the x given, until what is left is `tolerance` of right. floating: A lets a constant through. */
Solved solve(const Grid& grid, const double* right, double* x, double tolerance, int most, bool floating, int threads);

/* For each of `count` places, how far it is from closed outlines of straight pieces, above 0 inside. The outlines are one after another
   in `points` (x, y), each from starts[i]; even: inside where an odd number of them is round it, else where they go round it at all. */
void depth(const double* x, const double* y, long count, const double* points, int corners, const int* starts, int outlines, bool even, double* out, int threads);

} // namespace wavefield
#endif // WAVEFIELD_GRID_H
