#include "device/on_card.h"
#include "grid.h"

#include <cmath>

const char* const wavefield::GRID_KERNELS = R"(
// ── a matrix on the cells of a box (grid.h) ──
// out = a (A u - shift u) + b out, of vector after vector
KERNEL sweep(long count, GLOBAL const REAL* u, GLOBAL REAL* out, GLOBAL const REAL* x, GLOBAL const REAL* y, GLOBAL const REAL* z, GLOBAL const REAL* own, int nx, int ny, int nz, REAL a, REAL shift, REAL b)
{
    long t = AT;
    if (t >= count) return;
    long n = (long)nx * ny * nz, c = t % n, from = t - c, slab = (long)nx * ny;
    int i = (int)(c % nx), j = (int)(c / nx % ny), k = (int)(c / slab);
    long before = i ? c - 1 : c + nx - 1, after = i + 1 < nx ? c + 1 : c - nx + 1, below = j ? c - nx : c + (long)(ny - 1) * nx, above = j + 1 < ny ? c + nx : c - (long)(ny - 1) * nx;
    long under = k ? c - slab : c + (nz - 1) * slab, over = k + 1 < nz ? c + slab : c - (nz - 1) * slab;
    REAL sum = (own[c] - shift) * u[t] - x[c] * u[from + before] - x[after] * u[from + after] - y[c] * u[from + below] - y[above] * u[from + above] - z[c] * u[from + under] - z[over] * u[from + over];
    out[t] = a * sum + (b != 0 ? b * out[t] : 0);
}

// what the sparse part adds
KERNEL extras(long count, GLOBAL const REAL* u, GLOBAL REAL* out, GLOBAL const int* rows, GLOBAL const int* starts, GLOBAL const int* columns, GLOBAL const REAL* values, int many, long cells, REAL a)
{
    long t = AT;
    if (t >= count) return;
    int i = (int)(t % many);
    long from = t / many * cells;
    REAL sum = 0;
    for (int k = starts[i]; k < starts[i + 1]; k++) sum += values[k] * u[from + columns[k]];
    out[from + rows[i]] += a * sum;
}

// the sum of a b (alone: of a) over every so many
KERNEL together(long count, GLOBAL const REAL* a, GLOBAL const REAL* b, int alone, long n, GLOBAL REAL* out)
{
    long t = AT;
    if (t >= count) return;
    REAL sum = 0;
    for (long i = t; i < n; i += count) sum += alone ? a[i] : a[i] * b[i];
    out[t] = sum;
}

KERNEL eases(long count, GLOBAL const REAL* r, GLOBAL const REAL* own, GLOBAL REAL* z)
{
    long i = AT;
    if (i < count) z[i] = r[i] / own[i];
}

// out = a out + b in + c
KERNEL blends(long count, GLOBAL REAL* out, GLOBAL const REAL* in, REAL a, REAL b, REAL c)
{
    long i = AT;
    if (i < count) out[i] = (a != 0 ? a * out[i] : 0) + b * in[i] + c;      // 0 times what was there, were it no number, is none
}
)";

namespace wavefield {
namespace {

using m00nny::device::Argument;
using m00nny::device::OnCard;
constexpr std::int64_t SHARES = 1024;

struct Bench : OnCard
{
    const Grid& g;
    const long n;
    Bench(const Grid& g, const std::string& device, bool single) : OnCard(device, single), g(g), n(g.cells())
    {
        put("x", g.x, n), put("y", g.y, n), put("z", g.z, n), put("own", g.own, n);
        if (!g.extra) return;
        const int entries = g.starts[g.extra];
        lay("rows", std::vector<std::int32_t>(g.rows, g.rows + g.extra)), lay("starts", std::vector<std::int32_t>(g.starts, g.starts + g.extra + 1)), lay("columns", std::vector<std::int32_t>(g.columns, g.columns + entries));
        put("values", g.values, entries);
    }
    void sweep(const char* in, const char* out, double a, double shift, double b, int vectors = 1)
    {
        run("sweep", n * vectors, {at(in), at(out), at("x"), at("y"), at("z"), at("own"), whole(g.nx), whole(g.ny), whole(g.nz), real(a), real(shift), real(b)});
    }
    void extras(const char* in, const char* out, double a, int vectors)
    {
        if (g.extra) run("extras", static_cast<long>(g.extra) * vectors, {at(in), at(out), at("rows"), at("starts"), at("columns"), at("values"), whole(g.extra), many(n), real(a)});
    }
    double sum(const char* a, const char* b = nullptr)
    {
        run("together", SHARES, {at(a), at(b ? b : a), whole(!b), many(n), room("shares", SHARES).argument()});
        double part[SHARES], all = 0;
        take("shares", part, SHARES);
        for (const double one : part) all += one;
        return all;
    }
    void blend(const char* out, const char* in, double a, double b, double c = 0) { run("blends", n, {at(out), at(in), real(a), real(b), real(c)}); }
};

} // namespace

void filter_on_card(const Grid& g, double* block, int count, int degree, double bottom, double cut, double top, bool single, const std::string& device)
{
    Bench on(g, device, single);
    const int most = static_cast<int>(std::max(1L, (1L << 29) / (on.n * static_cast<long>(on.each()))));       // so many side by side that they have room
    for (int from = 0; from < count; from += most)
    {
        const int some = std::min(most, count - from);
        const char *u = "u", *next = "next";
        on.put("u", block + from * on.n, some * on.n), on.room("next", some * on.n);
        const double half = (top - cut) / 2, middle = (top + cut) / 2;      // as filtered() of grid.cpp
        double sigma = half / (bottom - middle);
        const double twice = 2 / sigma;
        on.sweep(u, next, sigma / half, middle, 0, some), on.extras(u, next, sigma / half, some);
        for (int m = 2; m <= degree; m++)
        {
            const double now = 1 / (twice - sigma);
            on.sweep(next, u, 2 * now / half, middle, -sigma * now, some), on.extras(next, u, 2 * now / half, some);
            std::swap(u, next);
            sigma = now;
        }
        on.take(next, block + from * on.n, some * on.n);
    }
}

Solved solve_on_card(const Grid& g, const double* right, double* x, double tolerance, int most, bool floating, const std::string& device)
{
    Bench on(g, device, false);
    for (const char* one : {"q", "ease"}) on.room(one, on.n);
    on.put("u", x, on.n), on.put("r", right, on.n);
    const double mean = floating ? on.sum("r") / on.n : 0;
    if (floating) on.blend("r", "r", 1, 0, -mean);
    const double size = std::sqrt(on.sum("r", "r"));
    on.sweep("u", "r", -1, 0, 1);
    const auto ease = [&]                       // r / diagonal, and what of it is constant goes where nothing holds it
    {
        on.run("eases", on.n, {on.at("r"), on.at("own"), on.at("ease")});
        if (floating) on.blend("ease", "ease", 1, 0, -on.sum("ease") / on.n);
        return on.sum("r", "ease");
    };
    double rz = ease(), left = 0;
    on.room("p", on.n), on.blend("p", "ease", 0, 1);
    int turn = 0;
    for (; turn < most; turn++)
    {
        left = std::sqrt(on.sum("r", "r"));
        if (left <= tolerance * size || !(rz > 0)) break;
        on.sweep("p", "q", 1, 0, 0);
        const double far = rz / on.sum("p", "q");
        on.blend("u", "p", 1, far), on.blend("r", "q", 1, -far);
        const double now = ease();
        on.blend("p", "ease", now / rz, 1);
        rz = now;
    }
    on.take("u", x, on.n);
    return {turn, size > 0 ? left / size : 0};
}

} // namespace wavefield
