#ifndef WAVEFIELD_LANES_H
#define WAVEFIELD_LANES_H

namespace wavefield {

/* One row along x of a grid and what it touches. A face belongs to the cell after it: x[i] is between i - 1 and i. */
template <typename R>
struct Row
{
    int count;
    const R *x, *y, *y_next, *z, *z_next, *own;                        // the faces, and the diagonal
    const R *u, *u_below, *u_above, *u_under, *u_over;                 // the row itself, its neighbours along y and along z
};

/* The loops, once for each kind of processor (lanes.cpp). */
struct Lanes
{
    /* out = a (A u - shift u) + b out */
    void (*apply)(const Row<double>& row, double a, double shift, double b, double* out);
    void (*apply_single)(const Row<float>& row, float a, float shift, float b, float* out);
    double (*dot)(const double* a, const double* b, long count);
    /* x += a p, r -= a q */
    void (*move)(double a, const double* p, const double* q, double* x, double* r, long count);
};

const Lanes& lanes();                           // the best of them here

} // namespace wavefield
#endif // WAVEFIELD_LANES_H
