#include "lanes.h"

/* Compiled once for each kind of processor, as VARIANT. */
namespace wavefield::VARIANT {

template <typename R>
static void apply(const Row<R>& r, R a, R shift, R b, R* out)
{
    const auto at = [&](int i, int before, int after)
    {
        return a * ((r.own[i] - shift) * r.u[i] - r.x[i] * r.u[before] - r.x[after] * r.u[after] - r.y[i] * r.u_below[i] - r.y_next[i] * r.u_above[i]
                    - r.z[i] * r.u_under[i] - r.z_next[i] * r.u_over[i]) + b * out[i];
    };
    const int last = r.count - 1;
    if (last < 1) return;
    out[0] = at(0, last, 1);                    // round the edge, where the face lets something through
#pragma omp simd
    for (int i = 1; i < last; i++) out[i] = at(i, i - 1, i + 1);
    out[last] = at(last, last - 1, 0);
}

static double dot(const double* a, const double* b, long count)
{
    double sum = 0;
#pragma omp simd reduction(+ : sum)
    for (long i = 0; i < count; i++) sum += a[i] * b[i];
    return sum;
}

static void move(double a, const double* p, const double* q, double* x, double* r, long count)
{
#pragma omp simd
    for (long i = 0; i < count; i++)
    {
        x[i] += a * p[i];
        r[i] -= a * q[i];
    }
}

extern const Lanes all;
const Lanes all{apply<double>, apply<float>, dot, move};

} // namespace wavefield::VARIANT
