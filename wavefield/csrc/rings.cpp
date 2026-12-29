#include "rings.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <functional>
#include <thread>
#include <vector>

namespace wavefield {

namespace {

constexpr double PI = 3.14159265358979323846, SOURCE = 1 / (4 * PI);
constexpr int DEEPEST = 24;             // halvings toward a target; the 2^-24 of a panel about it is left out: it counts for less than its rounding

/* cos(m a_i) at the middles of `count` equal steps from 0 to pi */
struct Turned
{
    int count;
    std::vector<double> cosine;         // [count][MOST_TURNS + 2]
    explicit Turned(int n) : count(n), cosine(static_cast<std::size_t>(n) * (MOST_TURNS + 2))
    {
        for (int i = 0; i < n; i++)
            for (int m = 0; m < MOST_TURNS + 2; m++) cosine[i * (MOST_TURNS + 2) + m] = std::cos(m * PI * (i + 0.5) / n);
    }
};

/* p[m] = integral over a turn of cos(m a) / d, f[m] the same of 1 / d^3 (m to turns + 1), d being the distance from (r, z) to a ring (s, z - down). */
void around(double r, double s, double down, int turns, double* p, double* f)
{
    const double b = 2 * r * s, near = (r - s) * (r - s) + down * down, a = near + b;     // d^2 = a - b cos
    const double x = b > 0 ? a / b : 1e300;
    if (x > 1.1)                        // smooth: equal steps, whose error falls as exp(-2 count acosh(x))
    {
        static const Turned some[] = {Turned(12), Turned(20), Turned(44)};
        const Turned& t = some[x > 6 ? 0 : x > 2 ? 1 : 2];
        std::fill(p, p + turns + 1, 0.0), std::fill(f, f + turns + 2, 0.0);
        for (int i = 0; i < t.count; i++)
        {
            const double* c = &t.cosine[i * (MOST_TURNS + 2)];
            const double q = 1 / (a - b * c[1]), one = std::sqrt(q), three = one * q;
            for (int m = 0; m <= turns; m++) p[m] += one * c[m], f[m] += three * c[m];
            f[turns + 1] += three * c[turns + 1];
        }
        const double step = 2 * PI / t.count;
        for (int m = 0; m <= turns; m++) p[m] *= step;
        for (int m = 0; m <= turns + 1; m++) f[m] *= step;
        return;
    }
    // near the ring: complete elliptic integrals by the arithmetic-geometric mean, then up from m to m + 1
    const double far = a + b, root = std::sqrt(far);
    double u = 1, v = std::sqrt(near / far), sum = 0.5 * (1 - near / far), power = 1;
    for (int i = 0; i < 40 && std::abs(u - v) > 1e-15 * u; i++)
    {
        const double w = 0.5 * (u - v), middle = 0.5 * (u + v);
        v = std::sqrt(u * v);
        u = middle;
        sum += power * w * w;
        power *= 2;
    }
    const double K = PI / (2 * u), E = K * (1 - sum);
    p[0] = 4 * K / root;
    f[0] = 4 * E / (near * root);
    f[1] = (a * f[0] - p[0]) / b;
    if (turns >= 1) p[1] = (a * p[0] - 4 * root * E) / b;
    for (int m = 1; m < turns; m++) p[m + 1] = (2 * m * x * p[m] - (m - 0.5) * p[m - 1]) / (m + 0.5);
    for (int m = 1; m <= turns; m++) f[m + 1] = f[m - 1] - 4 * m * p[m] / b;
}

/* The nodes of a panel, and how what is known there is read between them. */
struct Between
{
    int order;
    double x[MOST_NODES], w[MOST_NODES], bary[MOST_NODES];
    explicit Between(int n) : order(n)
    {
        for (int i = 0; i < n; i++)
        {
            double t = -std::cos(PI * (i + 0.75) / (n + 0.5)), slope = 1;
            for (int k = 0; k < 60; k++)
            {
                double low = 1, high = t;
                for (int j = 2; j <= n; j++) { const double next = ((2 * j - 1) * t * high - (j - 1) * low) / j; low = high; high = next; }
                slope = n * (t * high - low) / (t * t - 1);
                const double step = high / slope;
                t -= step;
                if (std::abs(step) < 1e-16) break;
            }
            x[i] = t;
            w[i] = 2 / ((1 - t * t) * slope * slope);
        }
        for (int i = 0; i < n; i++)
        {
            bary[i] = 1;
            for (int j = 0; j < n; j++) if (j != i) bary[i] /= x[i] - x[j];
        }
    }
    void at(double t, double* l) const
    {
        double all = 0;
        for (int i = 0; i < order; i++)
        {
            if (t == x[i]) { std::fill(l, l + order, 0.0); l[i] = 1; return; }
            all += l[i] = bary[i] / (t - x[i]);
        }
        for (int i = 0; i < order; i++) l[i] /= all;
    }
};

const Between& between(int order)
{
    static const std::vector<Between> all = []
    {
        std::vector<Between> made;
        for (int n = 0; n <= MOST_NODES; n++) made.emplace_back(std::max(n, 2));
        return made;
    }();
    return all[order];
}

/* take(share of each node [order], ring r, z, length, sign) over a panel (or its image, sign -1), finer toward the target */
template <typename Take>
void over_panel(const Surface& s, int panel, double sign, double r, double z, const Take& take)
{
    const Between& b = between(s.order);
    const double *pr = s.r + panel * s.order, *pz = s.z + panel * s.order, *pw = s.weight + panel * s.order;
    double near = 1e300, length = 0;
    for (int i = 0; i < s.order; i++)
    {
        const double x = pr[i] - r, y = sign * pz[i] - z;
        near = std::min(near, x * x + y * y);
        length += pw[i];
    }
    if (length * length <= 0.7 * near) { take(nullptr, pr, pz, pw, sign); return; }
    struct Part { double low, high; int deep; };
    Part parts[2 * DEEPEST + 4];
    int count = 0;
    parts[count++] = {-1, 1, 0};
    while (count)
    {
        const Part q = parts[--count];
        const double half = 0.5 * (q.high - q.low), middle = 0.5 * (q.high + q.low);
        double share[MOST_NODES * MOST_NODES], rs[MOST_NODES], zs[MOST_NODES], ws[MOST_NODES];
        near = 1e300, length = 0;
        for (int k = 0; k < s.order; k++)
        {
            double* l = share + k * s.order;
            b.at(middle + half * b.x[k], l);
            double x = 0, y = 0, speed = 0;
            for (int i = 0; i < s.order; i++) x += l[i] * pr[i], y += l[i] * pz[i], speed += l[i] * pw[i] / b.w[i];
            rs[k] = x, zs[k] = y, ws[k] = speed * half * b.w[k];
            near = std::min(near, (x - r) * (x - r) + (sign * y - z) * (sign * y - z));
            length += ws[k];
        }
        if (length * length <= 1.4 * near) { take(share, rs, zs, ws, sign); continue; }
        if (q.deep >= DEEPEST) continue;
        parts[count++] = {q.low, middle, q.deep + 1};
        parts[count++] = {middle, q.high, q.deep + 1};
    }
}

template <typename Work>
void many(long count, long block, int threads, const Work& work)
{
    std::atomic<long> next{0};
    const auto go = [&] { for (long i; (i = next.fetch_add(block)) < count;) work(i, std::min(count, i + block)); };
    std::vector<std::thread> others;
    for (int i = 1; i < std::min<long>(threads, (count + block - 1) / block); i++) others.emplace_back(go);
    go();
    for (std::thread& t : others) t.join();
}

} // namespace

void normal_field(const Surface& s, int turns, long targets, const double* r, const double* z, const double* nr, const double* nz, double* out, int threads)
{
    const long nodes = s.nodes();
    many(targets, 4, threads, [&](long from, long to)
    {
        std::vector<double> row(static_cast<std::size_t>(nodes) * (turns + 1));
        for (long t = from; t < to; t++)
        {
            std::fill(row.begin(), row.end(), 0.0);
            for (int panel = 0; panel < s.panels; panel++)
                for (const double sign : {1.0, -1.0})
                    over_panel(s, panel, sign, r[t], z[t], [&](const double* share, const double* rs, const double* zs, const double* ws, double image)
                    {
                        double p[MOST_TURNS + 2], f[MOST_TURNS + 2];
                        for (int k = 0; k < s.order; k++)
                        {
                            const double down = z[t] - image * zs[k], w = image * SOURCE * rs[k] * ws[k];
                            around(r[t], rs[k], down, turns, p, f);
                            for (int m = 0; m <= turns; m++)
                            {
                                const double beside = 0.5 * (f[m ? m - 1 : 1] + f[m + 1]);
                                const double e = w * (nr[t] * ((r[t] - rs[k]) * f[m] + rs[k] * (f[m] - beside)) + nz[t] * down * f[m]);
                                double* to_node = &row[(panel * s.order) * (turns + 1) + m];
                                if (!share) to_node[k * (turns + 1)] += e;
                                else for (int i = 0; i < s.order; i++) to_node[i * (turns + 1)] += e * share[k * s.order + i];
                            }
                        }
                    });
            for (int m = 0; m <= turns; m++)
                for (long j = 0; j < nodes; j++) out[(m * targets + t) * nodes + j] = row[j * (turns + 1) + m];
        }
    });
}

void normal_far(const Surface& s, int turns, long targets, const double* places, const double* normals, Complex* out, int threads)
{
    const long nodes = s.nodes(), wide = 2 * turns + 1;
    many(targets, 16, threads, [&](long from, long to)
    {
        for (long t = from; t < to; t++)
        {
            const double x = places[3 * t], y = places[3 * t + 1], z = places[3 * t + 2], r = std::hypot(x, y);
            const double c = r > 0 ? x / r : 1, q = r > 0 ? y / r : 0;
            const double *n = normals + 3 * t, out_r = c * n[0] + q * n[1], round = -q * n[0] + c * n[1];
            Complex turn[MOST_TURNS + 1];
            turn[0] = 1;
            for (int m = 1; m <= turns; m++) turn[m] = turn[m - 1] * Complex(c, q);
            for (long j = 0; j < nodes; j++)
            {
                Complex* const to_node = out + (t * nodes + j) * wide;
                std::fill(to_node, to_node + wide, Complex());
                for (const double image : {1.0, -1.0})
                {
                    double p[MOST_TURNS + 2], f[MOST_TURNS + 2];
                    const double down = z - image * s.z[j], w = image * SOURCE * s.r[j] * s.weight[j];
                    around(r, s.r[j], down, turns, p, f);
                    for (int m = 0; m <= turns; m++)
                    {
                        const double before = f[m ? m - 1 : 1];
                        const double e = w * (out_r * (r * f[m] - s.r[j] * 0.5 * (before + f[m + 1])) + n[2] * down * f[m]);
                        const double a = -w * round * s.r[j] * 0.5 * (before - f[m + 1]);       // times i, and the sign of m
                        to_node[turns + m] += turn[m] * Complex(e, m ? a : 0.0);
                        if (m) to_node[turns - m] += std::conj(turn[m]) * Complex(e, -a);
                    }
                }
            }
        }
    });
}

void field(const Surface& s, int turns, const Complex* density, long targets, const double* places, Complex* out, int threads)
{
    const int wide = 2 * turns + 1;
    many(targets, 64, threads, [&](long from, long to)
    {
        for (long t = from; t < to; t++)
        {
            const double x = places[3 * t], y = places[3 * t + 1], z = places[3 * t + 2], r = std::hypot(x, y);
            const double c = r > 0 ? x / r : 1, q = r > 0 ? y / r : 0;
            // the densities turned to where the target is: of m and of -m together (potential, along r, along z), and apart (round the axis)
            Complex turn[MOST_TURNS + 1], potential, along_r, along_z, round;
            turn[0] = 1;
            for (int m = 1; m <= turns; m++) turn[m] = turn[m - 1] * Complex(c, q);
            for (int panel = 0; panel < s.panels; panel++)
            {
                const Complex* const own = density + static_cast<long>(panel) * s.order * wide;
                for (const double sign : {1.0, -1.0})
                    over_panel(s, panel, sign, r, z, [&](const double* share, const double* rs, const double* zs, const double* ws, double image)
                    {
                        double p[MOST_TURNS + 2], f[MOST_TURNS + 2];
                        for (int k = 0; k < s.order; k++)
                        {
                            const double down = z - image * zs[k], w = image * SOURCE * rs[k] * ws[k];
                            around(r, rs[k], down, turns, p, f);
                            for (int m = 0; m <= turns; m++)
                            {
                                Complex plus, minus;
                                if (!share) plus = own[k * wide + turns + m], minus = own[k * wide + turns - m];
                                else for (int i = 0; i < s.order; i++)
                                    plus += share[k * s.order + i] * own[i * wide + turns + m], minus += share[k * s.order + i] * own[i * wide + turns - m];
                                plus *= turn[m], minus *= std::conj(turn[m]);
                                const Complex both = m ? plus + minus : plus;
                                const double before = f[m ? m - 1 : 1];
                                potential += w * p[m] * both;
                                along_r += w * ((r - rs[k]) * f[m] + rs[k] * (f[m] - 0.5 * (before + f[m + 1]))) * both;
                                along_z += w * down * f[m] * both;
                                if (m) round += Complex(0, -w * rs[k] * 0.5 * (before - f[m + 1])) * (plus - minus);
                            }
                        }
                    });
            }
            out[4 * t] += potential;
            out[4 * t + 1] += c * along_r - q * round;
            out[4 * t + 2] += q * along_r + c * round;
            out[4 * t + 3] += along_z;
        }
    });
}

} // namespace wavefield
