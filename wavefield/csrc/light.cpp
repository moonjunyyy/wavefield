#include "light.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <vector>

namespace wavefield {

using m00nny::device::Crew;

namespace {

/* one cell more on each side than there is, so that a cell has its neighbours: 0, or those of the other side */
struct Padded
{
    int nx, ny, nz;
    std::vector<float> all;
    Padded(int x, int y, int z) : nx(x + 2), ny(y + 2), nz(z + 2), all(static_cast<std::size_t>(nx) * ny * nz, 0.0f) {}
    float* row(int j, int k) { return all.data() + (static_cast<std::size_t>(k + 1) * ny + j + 1) * nx + 1; }
};

} // namespace

double run(const Light& l, float* sums, int threads, bool (*stop)())
{
    const int nx = l.nx, ny = l.ny, nz = l.nz, size[3] = {nx, ny, nz}, L = l.layer;
    const float c = l.courant;
    std::vector<Padded> e(3, Padded(nx, ny, nz)), h(3, Padded(nx, ny, nz));
    const bool any = l.lose[0] != nullptr;
    std::vector<Padded> j(any ? 3 : 0, Padded(nx, ny, nz));
    // what the layers remember: of each field, along each of the two ways it is curled over
    struct Memory { int field, other, along; float sign; std::vector<float> held; };
    std::vector<Memory> of_e, of_h;
    for (int f = 0; f < 3; f++)
        for (int s = 0; s < 2; s++)
        {
            const int along = (f + 1 + s) % 3, other = (f + 2 - s) % 3;       // curl: d_(f+1) of the (f+2)th less d_(f+2) of the (f+1)th
            if (l.around[along] || !L) continue;
            const std::size_t count = static_cast<std::size_t>(nx) * ny * nz / size[along] * (2 * L);
            of_e.push_back({f, other, along, s ? -1.0f : 1.0f, std::vector<float>(count, 0.0f)});
            of_h.push_back({f, other, along, s ? 1.0f : -1.0f, std::vector<float>(count, 0.0f)});
        }
    // a crew over the planes along z
    const int hands = std::max(1, std::min(threads, nz));
    Crew crew(hands);
    const auto planes = [&](auto&& act)
    {
        crew.run([&](int who) { for (int k = nz * who / hands; k < nz * (who + 1) / hands; k++) act(k); });
    };
    const auto wrap = [&](std::vector<Padded>& all, bool low)       // low: what is before the first cell; else what is after the last
    {
        for (Padded& a : all)
        {
            if (l.around[0]) planes([&](int k) { for (int y = 0; y < ny; y++) { float* r = a.row(y, k); if (low) r[-1] = r[nx - 1]; else r[nx] = r[0]; } });
            if (l.around[2])
            {
                if (low) std::copy(a.row(-1, nz - 1) - 1, a.row(-1, nz - 1) - 1 + static_cast<long>(a.nx) * a.ny, a.row(-1, -1) - 1);
                else std::copy(a.row(-1, 0) - 1, a.row(-1, 0) - 1 + static_cast<long>(a.nx) * a.ny, a.row(-1, nz) - 1);
            }
        }
    };
    // the layers: the slope across them counts less and less
    const auto swallow = [&](std::vector<Memory>& memories, std::vector<Padded>& field, std::vector<Padded>& source, bool electric)
    {
        const float *decay = l.decay + (electric ? 0 : 2 * L), *push = l.push + (electric ? 0 : 2 * L);
        for (Memory& m : memories)
        {
            const int n = size[m.along], back = electric ? -1 : 0, ahead = electric ? 0 : 1;
            planes([&](int k)
            {
                const float* give = electric ? l.give[m.field] : nullptr;
                const auto one = [&](float* to, const float* a, const float* b, float* held, const float* g, float d, float p, int count)
                {
                    for (int x = 0; x < count; x++)
                    {
                        held[x] = d * held[x] + p * (b[x] - a[x]);
                        to[x] += m.sign * held[x] * (g ? g[x] : c);
                    }
                };
                for (int y = 0; y < ny; y++)
                {
                    float* const to = field[m.field].row(y, k);
                    const std::size_t at = (static_cast<std::size_t>(k) * ny + y) * nx;
                    if (m.along == 0)
                    {
                        const float* const from = source[m.other].row(y, k);
                        float* const held = m.held.data() + (static_cast<std::size_t>(k) * ny + y) * (2 * L);
                        for (int q = 0; q < 2 * L; q++)
                        {
                            const int x = q < L ? q : n - 2 * L + q;
                            held[q] = decay[q] * held[q] + push[q] * (from[x + ahead] - from[x + back]);
                            to[x] += m.sign * held[q] * (give ? give[at + x] : c);
                        }
                        continue;
                    }
                    const int here = m.along == 1 ? y : k;
                    if (here >= L && here < n - L) continue;
                    const int q = here < L ? here : here - n + 2 * L;
                    const float* const a = m.along == 1 ? source[m.other].row(y + back, k) : source[m.other].row(y, k + back);
                    const float* const b = m.along == 1 ? source[m.other].row(y + ahead, k) : source[m.other].row(y, k + ahead);
                    float* const held = m.held.data() + (m.along == 1 ? (static_cast<std::size_t>(k) * 2 * L + q) : (static_cast<std::size_t>(q) * ny + y)) * nx;
                    one(to, a, b, held, give ? give + at : nullptr, decay[q], push[q], nx);
                }
            });
        }
    };
    const int i0 = l.around[0] ? 0 : l.from[0], i1 = l.around[0] ? nx - 1 : l.to[0], j0 = l.from[1], j1 = l.to[1], k0 = l.around[2] ? 0 : l.from[2], k1 = l.around[2] ? nz - 1 : l.to[2];
    const int half = l.around[0] ? i1 : i1 - 1;       // the last Ex, Hz of the box along x
    double largest = 0, last = 0;
    long sum = 0;
    for (long n = 0; n < l.steps; n++)
    {
        const float *in_e = l.wave_e + n * ny, *in_h = l.wave_h + n * ny;
        // H, half a step on
        wrap(e, false);
        planes([&](int k)
        {
            for (int y = 0; y < ny; y++)
            {
                const float *ex = e[0].row(y, k), *ey = e[1].row(y, k), *ez = e[2].row(y, k), *ex_y = e[0].row(y + 1, k), *ez_y = e[2].row(y + 1, k), *ex_z = e[0].row(y, k + 1), *ey_z = e[1].row(y, k + 1);
                float *hx = h[0].row(y, k), *hy = h[1].row(y, k), *hz = h[2].row(y, k);
                for (int x = 0; x < nx; x++) hx[x] -= c * ((ez_y[x] - ez[x]) - (ey_z[x] - ey[x]));
                for (int x = 0; x < nx; x++) hy[x] -= c * ((ex_z[x] - ex[x]) - (ez[x + 1] - ez[x]));
                for (int x = 0; x < nx; x++) hz[x] -= c * ((ey[x + 1] - ey[x]) - (ex_y[x] - ex[x]));
            }
        });
        swallow(of_h, h, e, false);
        for (int k = k0; k <= k1; k++)
        {
            float *low = h[2].row(j0 - 1, k), *high = h[2].row(j1, k);
            for (int x = i0; x <= half; x++) low[x] -= c * in_e[j0], high[x] += c * in_e[j1];
        }
        if (!l.around[2])
            for (int y = j0; y <= j1; y++)
            {
                float *low = h[1].row(y, k0 - 1), *high = h[1].row(y, k1);
                for (int x = i0; x <= half; x++) low[x] += c * in_e[y], high[x] -= c * in_e[y];
            }
        // E, a step on
        wrap(h, true);
        planes([&](int k)
        {
            for (int y = 0; y < ny; y++)
            {
                const std::size_t at = (static_cast<std::size_t>(k) * ny + y) * nx;
                const float *hx = h[0].row(y, k), *hy = h[1].row(y, k), *hz = h[2].row(y, k), *hz_y = h[2].row(y - 1, k), *hx_y = h[0].row(y - 1, k), *hy_z = h[1].row(y, k - 1), *hx_z = h[0].row(y, k - 1);
                float* const to[3] = {e[0].row(y, k), e[1].row(y, k), e[2].row(y, k)};
                if (any)
                    for (int f = 0; f < 3; f++)
                    {
                        float* const current = j[f].row(y, k);
                        const float *lose = l.lose[f] + at, *drive = l.drive[f] + at;
                        for (int x = 0; x < nx; x++) current[x] = lose[x] * current[x] + drive[x] * to[f][x];
                    }
                const float *k_x = l.keep[0] + at, *k_y = l.keep[1] + at, *k_z = l.keep[2] + at, *g_x = l.give[0] + at, *g_y = l.give[1] + at, *g_z = l.give[2] + at;
                for (int x = 0; x < nx; x++) to[0][x] = k_x[x] * to[0][x] + g_x[x] * ((hz[x] - hz_y[x]) - (hy[x] - hy_z[x]));
                for (int x = 0; x < nx; x++) to[1][x] = k_y[x] * to[1][x] + g_y[x] * ((hx[x] - hx_z[x]) - (hz[x] - hz[x - 1]));
                for (int x = 0; x < nx; x++) to[2][x] = k_z[x] * to[2][x] + g_z[x] * ((hy[x] - hy[x - 1]) - (hx[x] - hx_y[x]));
                if (any)
                    for (int f = 0; f < 3; f++)
                    {
                        const float *current = j[f].row(y, k), *give = l.give[f] + at;
                        for (int x = 0; x < nx; x++) to[f][x] -= give[x] * current[x];
                    }
            }
        });
        swallow(of_e, e, h, true);
        for (int k = k0; k <= k1; k++)
        {
            const std::size_t low_at = (static_cast<std::size_t>(k) * ny + j0) * nx, high_at = (static_cast<std::size_t>(k) * ny + j1) * nx;
            float *low = e[0].row(j0, k), *high = e[0].row(j1, k);
            for (int x = i0; x <= half; x++) low[x] -= l.give[0][low_at + x] * in_h[j0 - 1], high[x] += l.give[0][high_at + x] * in_h[j1];
        }
        if (!l.around[0])
            for (int k = k0; k <= k1; k++)
                for (int y = j0; y < j1; y++)
                {
                    const std::size_t at = (static_cast<std::size_t>(k) * ny + y) * nx;
                    float* const r = e[1].row(y, k);
                    r[i0] += l.give[1][at + i0] * in_h[y];
                    r[i1] -= l.give[1][at + i1] * in_h[y];
                }
        if (n % l.each == 0 && sum < l.steps / l.each)
        {
            const double* const t = l.turn + 4 * sum++;
            std::vector<double> most(static_cast<std::size_t>(nz), 0.0);
            planes([&](int k)
            {
                double here = 0;
                for (int f = 0; f < 6; f++)
                {
                    const float a = static_cast<float>(t[f < 3 ? 0 : 2]), b = static_cast<float>(t[f < 3 ? 1 : 3]);
                    for (int y = 0; y < ny; y++)
                    {
                        const float* const r = (f < 3 ? e[static_cast<std::size_t>(f)] : h[static_cast<std::size_t>(f - 3)]).row(y, k);
                        float* const to = sums + 2 * (((static_cast<std::size_t>(f) * nz + k) * ny + y) * nx);
                        for (int x = 0; x < nx; x++) to[2 * x] += a * r[x], to[2 * x + 1] += b * r[x];
                        if (f < 3) for (int x = 0; x < nx; x++) here = std::max(here, static_cast<double>(std::fabs(r[x])));
                    }
                }
                most[static_cast<std::size_t>(k)] = here;
            });
            last = *std::max_element(most.begin(), most.end());
            largest = std::max(largest, last);
            if (stop && stop()) break;
        }
    }
    return largest > 0 ? last / largest : 0;
}

} // namespace wavefield
