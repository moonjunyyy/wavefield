#ifndef WAVEFIELD_LIGHT_H
#define WAVEFIELD_LIGHT_H

#include "device/crew.h"

#include <string>

namespace wavefield {

/* Light on a box of equal cells, step by step in time (Yee 1966). E and H stand between each other: Ex is half a cell on along x, Hx half a
   cell on along y and z, and so on. Arrays are [nz][ny][nx], x the fastest. The speed of light is 1, H is in the measure of E.
   A wave comes down along y with E along x: what it would be without the bodies is given for each step, and is put on the faces of a box
   (from .. to), inside of which the whole field is followed and outside of which only what the bodies add. */
struct Light
{
    int nx = 0, ny = 0, nz = 0;
    float courant = 0;                          // step in time / size of a cell
    const float* keep[3] = {};                  // E of the next step: keep E + give (curl H - J)
    const float* give[3] = {};
    const float *lose[3] = {}, *drive[3] = {};  // J of the next half step: lose J + drive E; null where nothing has a J
    bool around[3] = {};                        // what leaves on one side along x, (y,) z comes in on the other
    int from[3] = {}, to[3] = {};               // the first and the last E of the box
    int layer = 0;                              // cells at each open end that swallow what comes
    const float *decay = nullptr, *push = nullptr;      // of them, [2][2 layer]: at the places of E, then of H; first the low end, then the high one
    long steps = 0;
    const float *wave_e = nullptr, *wave_h = nullptr;   // [steps][ny]
    int each = 1;                               // of so many steps one is added to the sum over time
    const double* turn = nullptr;               // [steps / each][4]: cos, sin for E, for H
};

/* sums [6][nz][ny][nx][2] over time of Ex .. Hz, turned back at one frequency; left: the size of the last E against the largest there was */
double run(const Light& light, float* sums, int threads, bool (*stop)());
extern const char* const LIGHT_KERNELS;
/* the same on a card: "opencl", "cuda" */
double run_on_card(const Light& light, float* sums, const std::string& name, bool (*stop)());

} // namespace wavefield
#endif // WAVEFIELD_LIGHT_H
