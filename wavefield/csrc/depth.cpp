#include "grid.h"

#include <atomic>
#include <cmath>

namespace wavefield {

void depth(const double* x, const double* y, long count, const double* points, int corners, const int* starts, int outlines, bool even, double* out, int threads)
{
    struct Side { double x, y, dx, dy, by; };
    std::vector<Side> sides;
    for (int o = 0; o < outlines; o++)
    {
        const int from = starts[o], to = o + 1 < outlines ? starts[o + 1] : corners;
        for (int i = from; i < to; i++)
        {
            const int j = i + 1 < to ? i + 1 : from;
            const double dx = points[2 * j] - points[2 * i], dy = points[2 * j + 1] - points[2 * i + 1], far = dx * dx + dy * dy;
            sides.push_back({points[2 * i], points[2 * i + 1], dx, dy, far > 0 ? 1 / far : 0});
        }
    }
    constexpr long PART = 1024;
    m00nny::device::Crew crew(static_cast<int>(std::min<long>(threads, (count + PART - 1) / PART)));
    std::atomic<long> next{0};
    crew.run([&](int)
    {
        for (long from; (from = next.fetch_add(PART)) < count;)
            for (long n = from; n < std::min(from + PART, count); n++)
            {
                double near = INFINITY;
                int round = 0;
                for (const Side& s : sides)
                {
                    const double px = x[n] - s.x, py = y[n] - s.y;
                    const double t = std::min(1.0, std::max(0.0, (px * s.dx + py * s.dy) * s.by));
                    const double ax = px - t * s.dx, ay = py - t * s.dy;
                    near = std::min(near, ax * ax + ay * ay);
                    const bool under = py < 0, over = py < s.dy;       // the side crosses the line along x through the place
                    if (under != over && (px * s.dy < py * s.dx) == (s.dy > 0)) round += s.dy > 0 ? 1 : -1;
                }
                out[n] = (even ? round & 1 : round != 0) ? std::sqrt(near) : -std::sqrt(near);
            }
    });
}

} // namespace wavefield
