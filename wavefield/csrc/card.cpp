#include "device/device.h"
#include "light.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

/* light.cpp on a card: the same steps, each field all at once. */
const char* const wavefield::LIGHT_KERNELS = R"(
// P: nx ny nz, whether x and z go round, L, from 3, to 3, half, whether there is a J; then where the memory of each slope begins, [2][3][2], below 0: none
#define NX P[0]
#define NY P[1]
#define NZ P[2]
#define HALF P[12]

// the field at a place that may be one beyond the end: 0, or that of the other side
FUNCTION REAL there(GLOBAL const REAL* a, GLOBAL const int* P, long n, int f, int x, int y, int z)
{
    if (x < 0) { if (!P[3]) return 0; x = NX - 1; }
    if (x == NX) { if (!P[3]) return 0; x = 0; }
    if (z < 0) { if (!P[4]) return 0; z = NZ - 1; }
    if (z == NZ) { if (!P[4]) return 0; z = 0; }
    if (y < 0 || y == NY) return 0;
    return a[f * n + ((long)z * NY + y) * NX + x];
}

// one field of H, or with `electric` of E, a step on from the other
KERNEL advance(long count, GLOBAL REAL* to, GLOBAL const REAL* of, GLOBAL REAL* j, GLOBAL const REAL* keep, GLOBAL const REAL* give, GLOBAL const REAL* lose, GLOBAL const REAL* drive,
            GLOBAL REAL* held, GLOBAL const REAL* layer, GLOBAL const REAL* wave, GLOBAL const int* P, REAL c, long row, int electric)
{
    long t = AT;
    if (t >= count) return;
    long n = (long)NX * NY * NZ, at = t % n;
    int f = (int)(t / n), x = (int)(at % NX), y = (int)(at / NX % NY), z = (int)(at / NX / NY), L = P[5];
    int place[3], size[3];
    place[0] = x, place[1] = y, place[2] = z;
    size[0] = NX, size[1] = NY, size[2] = NZ;
    REAL g = electric ? give[t] : c, now = to[t], curl = 0, more = 0;
    for (int s = 0; s < 2; s++)
    {
        int along = (f + 1 + s) % 3, other = (f + 2 - s) % 3, by = electric ? -1 : 1;
        REAL here = of[other * n + at], next = there(of, P, n, other, x + by * (along == 0), y + by * (along == 1), z + by * (along == 2));
        REAL slope = electric ? here - next : next - here, sign = (s == 0) == (electric != 0) ? 1 : -1;
        if (!electric) sign = s ? 1 : -1;
        curl += sign * slope;
        int begin = P[14 + 6 * (electric ? 0 : 1) + 2 * f + s], i = place[along];
        if (begin < 0 || (i >= L && i < size[along] - L)) continue;
        int q = i < L ? i : i - size[along] + 2 * L;
        long m = along == 0 ? ((long)z * NY + y) * (2 * L) + q : along == 1 ? ((long)z * (2 * L) + q) * NX + x : ((long)q * NY + y) * NX + x;
        GLOBAL const REAL* decay = layer + (electric ? 0 : 2 * L);
        REAL old = decay[q] * held[begin + m] + decay[4 * L + q] * slope;
        held[begin + m] = old;
        more += sign * old;
    }
    if (electric)
    {
        REAL current = 0;
        if (P[13]) { current = lose[t] * j[t] + drive[t] * now; j[t] = current; }
        now = keep[t] * now + g * (curl + more - current);
    }
    else now += g * (curl + more);
    // what the wave that comes puts on the faces of its box
    GLOBAL const REAL* in = wave + row;
    int i0 = P[6], j0 = P[7], k0 = P[8], i1 = P[9], j1 = P[10], k1 = P[11];
    if (!electric)
    {
        if (f == 2 && z >= k0 && z <= k1 && x >= i0 && x <= HALF)
        {
            if (y == j0 - 1) now -= c * in[j0];
            if (y == j1) now += c * in[j1];
        }
        if (f == 1 && !P[4] && y >= j0 && y <= j1 && x >= i0 && x <= HALF)
        {
            if (z == k0 - 1) now += c * in[y];
            if (z == k1) now -= c * in[y];
        }
    }
    else
    {
        if (f == 0 && z >= k0 && z <= k1 && x >= i0 && x <= HALF)
        {
            if (y == j0) now -= g * in[j0 - 1];
            if (y == j1) now += g * in[j1];
        }
        if (f == 1 && !P[3] && z >= k0 && z <= k1 && y >= j0 && y < j1)
        {
            if (x == i0) now += g * in[y];
            if (x == i1) now -= g * in[y];
        }
    }
    to[t] = now;
}

KERNEL none(long count, GLOBAL REAL* a)
{
    long t = AT;
    if (t < count) a[t] = 0;
}

KERNEL add(long count, GLOBAL const REAL* field, GLOBAL REAL* sums, long begin, REAL a, REAL b)
{
    long t = AT;
    if (t >= count) return;
    sums[2 * (begin + t)] += a * field[t];
    sums[2 * (begin + t) + 1] += b * field[t];
}

KERNEL most(long count, GLOBAL const REAL* field, long n, GLOBAL REAL* out)
{
    long t = AT;
    if (t >= count) return;
    REAL all = 0;
    for (long i = t; i < n; i += count) { REAL one = fabs(field[i]); if (!(one <= all) && all == all) all = one; }
    out[t] = all;
}
)";

namespace wavefield {

double run_on_card(const Light& l, float* sums, const std::string& name, bool (*stop)())
{
    using namespace m00nny::device;
    const auto card = open(name, true);
    const long n = static_cast<long>(l.nx) * l.ny * l.nz, size[3] = {l.nx, l.ny, l.nz};
    const int L = l.layer;
    const bool any = l.lose[0] != nullptr;
    const int i1 = l.around[0] ? l.nx - 1 : l.to[0];
    std::vector<std::int32_t> P = {l.nx, l.ny, l.nz, l.around[0], l.around[2], L, l.around[0] ? 0 : l.from[0], l.from[1], l.around[2] ? 0 : l.from[2], i1, l.to[1], l.around[2] ? l.nz - 1 : l.to[2],
                                   l.around[0] ? i1 : i1 - 1, any};
    long memory = 0;
    for (int of = 0; of < 2; of++)
        for (int f = 0; f < 3; f++)
            for (int s = 0; s < 2; s++)
            {
                const int along = (f + 1 + s) % 3;
                if (l.around[along] || !L) { P.push_back(-1); continue; }
                P.push_back(static_cast<std::int32_t>(memory));
                memory += n / size[along] * (2 * L);
                if (memory > INT32_MAX) throw std::invalid_argument("the box is too large for a card");
            }
    const auto made = [&](long count, const float* const* from) -> std::unique_ptr<Buffer>
    {
        auto b = card->buffer(static_cast<std::size_t>(std::max(count, 1L)) * sizeof(float));
        if (from) for (int f = 0; f < 3; f++) card->write(*b, static_cast<std::size_t>(f) * n * sizeof(float), from[f], static_cast<std::size_t>(n) * sizeof(float));
        else card->run("none", count, {Argument::of(static_cast<std::int64_t>(count)), b->argument()});
        return b;
    };
    const auto e = made(3 * n, nullptr), h = made(3 * n, nullptr), j = made(any ? 3 * n : 0, nullptr), held = made(memory, nullptr), total = made(12 * n, nullptr);
    const auto keep = made(3 * n, l.keep), give = made(3 * n, l.give), lose = any ? made(3 * n, l.lose) : made(0, nullptr), drive = any ? made(3 * n, l.drive) : made(0, nullptr);
    const auto plain = [&](const void* from, std::size_t bytes) { auto b = card->buffer(std::max<std::size_t>(bytes, 8)); if (bytes) card->write(*b, 0, from, bytes); return b; };
    std::vector<float> layers(l.decay, l.decay + 4 * L);
    layers.insert(layers.end(), l.push, l.push + 4 * L);
    const auto layer = plain(layers.data(), layers.size() * sizeof(float)), places = plain(P.data(), P.size() * sizeof(std::int32_t));
    const std::size_t rows = static_cast<std::size_t>(l.steps) * l.ny * sizeof(float);
    const auto wave_e = plain(l.wave_e, rows), wave_h = plain(l.wave_h, rows);
    constexpr std::int64_t PARTS = 4096;
    const auto parts = card->buffer(PARTS * sizeof(float));
    std::vector<float> each(PARTS);
    double largest = 0, last = 0;
    long sum = 0;
    const auto whole = Argument::of(static_cast<std::int64_t>(3 * n));
    for (long t = 0; t < l.steps; t++)
    {
        const auto row = Argument::of(static_cast<std::int64_t>(t * l.ny));
        for (const int electric : {0, 1})
            card->run("advance", 3 * n, {whole, (electric ? e : h)->argument(), (electric ? h : e)->argument(), j->argument(), keep->argument(), give->argument(), lose->argument(), drive->argument(),
                                      held->argument(), layer->argument(), (electric ? wave_h : wave_e)->argument(), places->argument(), Argument::of(l.courant), row, Argument::of(static_cast<std::int32_t>(electric))});
        if (t % l.each == 0 && sum < l.steps / l.each)
        {
            const double* const turn = l.turn + 4 * sum++;
            for (const int f : {0, 1})
                card->run("add", 3 * n, {whole, (f ? h : e)->argument(), total->argument(), Argument::of(static_cast<std::int64_t>(f * 3 * n)), Argument::of(static_cast<float>(turn[2 * f])), Argument::of(static_cast<float>(turn[2 * f + 1]))});
            card->run("most", PARTS, {Argument::of(PARTS), e->argument(), whole, parts->argument()});
            card->read(*parts, each.data(), PARTS * sizeof(float));
            last = *std::max_element(each.begin(), each.end());
            largest = std::max(largest, last);
            if (stop && stop()) break;
        }
    }
    card->read(*total, sums, static_cast<std::size_t>(12 * n) * sizeof(float));
    return largest > 0 ? last / largest : 0;
}

} // namespace wavefield
