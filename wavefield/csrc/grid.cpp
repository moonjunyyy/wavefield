#include "grid.h"
#include "lanes.h"

#include <atomic>
#include <cmath>

namespace wavefield {

using m00nny::device::Aligned;
using m00nny::device::Crew;

namespace plain { extern const Lanes all; }
#ifdef LIBM00NNY_X86
namespace avx2 { extern const Lanes all; }
namespace avx512 { extern const Lanes all; }
#endif

const Lanes& lanes()
{
    static const Lanes& best = []() -> const Lanes&
    {
#ifdef LIBM00NNY_X86
        if (__builtin_cpu_supports("avx512f")) return avx512::all;
        if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return avx2::all;
#endif
        return plain::all;
    }();
    return best;
}

template <typename R>
static void apply(const GridOf<R>& g, const R* u, R a, R shift, R b, R* out, int first, int last)
{
    const Lanes& way = lanes();
    for (int row = first; row < last; row++)
    {
        const int j = row % g.ny, k = row / g.ny;
        const auto at = [&](int jj, int kk) { return (static_cast<long>((kk + g.nz) % g.nz) * g.ny + (jj + g.ny) % g.ny) * g.nx; };
        const long here = at(j, k), above = at(j + 1, k), over = at(j, k + 1);
        if (b == 0) std::memset(out + here, 0, g.nx * sizeof(R));   // 0 times what was there, were it no number, is none
        const Row<R> r{g.nx, g.x + here, g.y + here, g.y + above, g.z + here, g.z + over, g.own + here,
                       u + here, u + at(j - 1, k), u + above, u + at(j, k - 1), u + over};
        if constexpr (sizeof(R) == sizeof(double)) way.apply(r, a, shift, b, out + here);
        else way.apply_single(r, a, shift, b, out + here);
    }
}

void apply(const Grid& g, const double* u, double a, double shift, double b, double* out, int first, int last)
{
    apply<double>(g, u, a, shift, b, out, first, last);
}

namespace {

/* act(i) for i < count, each once, by a crew */
template <typename F>
void each(int count, int threads, F&& act)
{
    Crew crew(std::min(threads, count));
    std::atomic<int> next{0};
    crew.run([&](int) { for (int i; (i = next++) < count;) act(i); });
}

} // namespace

/* what the sparse part adds to out = a (A u ..) + .. */
template <typename R>
static void add_extra(const GridOf<R>& g, const R* u, R a, R* out)
{
    for (int i = 0; i < g.extra; i++)
    {
        R sum = 0;
        for (int k = g.starts[i]; k < g.starts[i + 1]; k++) sum += g.values[k] * u[g.columns[k]];
        out[g.rows[i]] += a * sum;
    }
}

/* u through the polynomial, by way of `next`; which of the two holds the end */
template <typename R>
static R* filtered(const GridOf<R>& g, R* u, R* next, int degree, double bottom, double cut, double top)
{
    const int rows = g.ny * g.nz;
    const double half = (top - cut) / 2, middle = (top + cut) / 2;
    double sigma = half / (bottom - middle);
    const double twice = 2 / sigma;
    apply<R>(g, u, static_cast<R>(sigma / half), static_cast<R>(middle), 0, next, 0, rows);
    add_extra<R>(g, u, static_cast<R>(sigma / half), next);
    for (int m = 2; m <= degree; m++)           // u: the one before; next: the last; the new one goes over the one before
    {
        const double now = 1 / (twice - sigma);
        apply<R>(g, next, static_cast<R>(2 * now / half), static_cast<R>(middle), static_cast<R>(-sigma * now), u, 0, rows);
        add_extra<R>(g, next, static_cast<R>(2 * now / half), u);
        std::swap(u, next);
        sigma = now;
    }
    return next;
}

void filter(const Grid& g, double* block, int count, int degree, double bottom, double cut, double top, bool single, int threads)
{
    const long all = g.cells();
    if (!single)
    {
        each(count, threads, [&](int i)
        {
            Aligned<double> room(all);
            double *const u = block + i * all, *const end = filtered(g, u, room.get(), degree, bottom, cut, top);
            if (end != u) std::memcpy(u, end, all * sizeof(double));
        });
        return;
    }
    const int entries = g.extra ? g.starts[g.extra] : 0;
    Aligned<float> matrix(4 * all), values(entries);
    std::copy(g.values, g.values + entries, values.get());
    const double* const parts[] = {g.x, g.y, g.z, g.own};
    for (int k = 0; k < 4; k++) std::copy(parts[k], parts[k] + all, matrix.get() + k * all);
    const float* const m = matrix.get();
    const GridOf<float> rough{g.nx, g.ny, g.nz, m, m + all, m + 2 * all, m + 3 * all, g.extra, g.rows, g.starts, g.columns, values.get()};
    each(count, threads, [&](int i)
    {
        Aligned<float> one(all), two(all);
        std::copy(block + i * all, block + (i + 1) * all, one.get());
        const float* const end = filtered(rough, one.get(), two.get(), degree, bottom, cut, top);
        std::copy(end, end + all, block + i * all);
    });
}

void apply(const Grid& g, const double* block, int count, double* out, int threads)
{
    each(count, threads, [&](int i)
    {
        apply(g, block + i * g.cells(), 1, 0, 0, out + i * g.cells(), 0, g.ny * g.nz);
        add_extra<double>(g, block + i * g.cells(), 1, out + i * g.cells());
    });
}

Solved solve(const Grid& g, const double* right, double* x, double tolerance, int most, bool floating, int threads)
{
    const Lanes& way = lanes();
    const long all = g.cells();
    const int rows = g.ny * g.nz;
    Crew crew(std::min(threads, rows));
    Aligned<double> residual(all), step(all), moved(all), eased(all);
    double *r = residual.get(), *p = step.get(), *q = moved.get(), *z = eased.get();
    std::vector<double> part(crew.size * 8);

    const auto shared = [&](auto&& act)         // act(first row, last row) -> a number; their sum
    {
        crew.run([&](int me) { part[me * 8] = act(static_cast<int>(static_cast<long>(rows) * me / crew.size), static_cast<int>(static_cast<long>(rows) * (me + 1) / crew.size)); });
        double sum = 0;
        for (int me = 0; me < crew.size; me++) sum += part[me * 8];
        return sum;
    };
    const auto ease = [&]                       // z = r / diagonal, and what of it is constant goes where nothing holds it
    {
        const double sum = shared([&](int a, int b) { double s = 0; for (long i = static_cast<long>(a) * g.nx; i < static_cast<long>(b) * g.nx; i++) s += z[i] = r[i] / g.own[i]; return s; });
        if (floating) shared([&](int a, int b) { for (long i = static_cast<long>(a) * g.nx; i < static_cast<long>(b) * g.nx; i++) z[i] -= sum / all; return 0.0; });
        return shared([&](int a, int b) { return way.dot(r + static_cast<long>(a) * g.nx, z + static_cast<long>(a) * g.nx, static_cast<long>(b - a) * g.nx); });
    };
    double mean = 0;
    if (floating) { for (long i = 0; i < all; i++) mean += right[i]; mean /= all; }
    const double size = std::sqrt(shared([&](int a, int b)
    {
        double s = 0;
        apply(g, x, -1, 0, 0, r, a, b);
        for (long i = static_cast<long>(a) * g.nx; i < static_cast<long>(b) * g.nx; i++) { r[i] += right[i] - mean; s += (right[i] - mean) * (right[i] - mean); }
        return s;
    }));
    double rz = ease(), left = 0;
    std::memcpy(p, z, all * sizeof(double));
    int turn = 0;
    for (; turn < most; turn++)
    {
        left = std::sqrt(shared([&](int a, int b) { return way.dot(r + static_cast<long>(a) * g.nx, r + static_cast<long>(a) * g.nx, static_cast<long>(b - a) * g.nx); }));
        if (left <= tolerance * size || !(rz > 0)) break;
        const double pq = shared([&](int a, int b)
        {
            apply(g, p, 1, 0, 0, q, a, b);
            return way.dot(p + static_cast<long>(a) * g.nx, q + static_cast<long>(a) * g.nx, static_cast<long>(b - a) * g.nx);
        });
        const double far = rz / pq;
        shared([&](int a, int b) { const long i = static_cast<long>(a) * g.nx; way.move(far, p + i, q + i, x + i, r + i, static_cast<long>(b - a) * g.nx); return 0.0; });
        const double now = ease(), turned = now / rz;
        rz = now;
        shared([&](int a, int b) { for (long i = static_cast<long>(a) * g.nx; i < static_cast<long>(b) * g.nx; i++) p[i] = z[i] + turned * p[i]; return 0.0; });
    }
    return {turn, size > 0 ? left / size : 0};
}

} // namespace wavefield
