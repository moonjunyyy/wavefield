#include "device/device.h"
#include "grid.h"
#include "light.h"

/* The text that both compilers are given: what each solver of this extension wrote. */
static const std::string& text()
{
    static const std::string all = std::string(KERNEL_WORDS) + wavefield::LIGHT_KERNELS + wavefield::GRID_KERNELS;
    return all;
}
const char* const m00nny::device::KERNELS = text().c_str();
