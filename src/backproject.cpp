// Pixel-driven parallel-beam backprojection, authored for this project.
// Each output pixel owns its accumulator; no atomic operations are needed.
// The serial and OpenMP functions use the same arithmetic and float64 data.
#include <chrono>
#include <cmath>
#include <vector>
#include <omp.h>

namespace {
using Clock = std::chrono::steady_clock;
constexpr double pi = 3.141592653589793238462643383279502884;

double pixel_value(const double* projection, const std::vector<double>& cosine,
                   const std::vector<double>& sine, int detectors, int views,
                   int size, double dx, double ds, int row, int col) {
    const double x = (col - (size - 1) * 0.5) * dx;
    const double y = ((size - 1) * 0.5 - row) * dx;
    const double center = (detectors - 1) * 0.5;
    double sum = 0.0;
    for (int angle = 0; angle < views; ++angle) {
        const double position = (x*cosine[angle] + y*sine[angle]) / ds + center;
        if (position < 0.0 || position > detectors - 1) continue;
        int index = static_cast<int>(std::floor(position));
        if (index == detectors - 1) {
            sum += projection[static_cast<std::size_t>(angle)*detectors + index];
        } else {
            const double fraction = position - index;
            const double* sample = projection + static_cast<std::size_t>(angle)*detectors + index;
            sum += sample[0]*(1.0 - fraction) + sample[1]*fraction;
        }
    }
    return sum * pi / views;
}

double run(const double* projection, const double* angles, int detectors, int views,
           int size, double dx, double ds, double* output, int threads, bool parallel) {
    if (!projection || !angles || !output || detectors < 2 || views < 2
        || size < 8 || dx <= 0 || ds <= 0 || threads < 1) return -1.0;
    const auto start = Clock::now();
    std::vector<double> cosine(views), sine(views);
    for (int angle = 0; angle < views; ++angle) {
        cosine[angle] = std::cos(angles[angle]);
        sine[angle] = std::sin(angles[angle]);
    }
    if (parallel) {
        #pragma omp parallel for schedule(static) num_threads(threads)
        for (int row = 0; row < size; ++row) {
            for (int col = 0; col < size; ++col) {
                output[static_cast<std::size_t>(row)*size+col] = pixel_value(
                    projection, cosine, sine, detectors, views, size, dx, ds, row, col);
            }
        }
    } else {
        for (int row = 0; row < size; ++row) {
            for (int col = 0; col < size; ++col) {
                output[static_cast<std::size_t>(row)*size+col] = pixel_value(
                    projection, cosine, sine, detectors, views, size, dx, ds, row, col);
            }
        }
    }
    return std::chrono::duration<double>(Clock::now()-start).count();
}
}

extern "C" double bp_serial(const double* projection, const double* angles,
    int detectors, int views, int size, double dx, double ds, double* output) {
    return run(projection, angles, detectors, views, size, dx, ds, output, 1, false);
}

extern "C" double bp_openmp(const double* projection, const double* angles,
    int detectors, int views, int size, double dx, double ds, double* output, int threads) {
    return run(projection, angles, detectors, views, size, dx, ds, output, threads, true);
}

extern "C" int bp_max_threads() { return omp_get_max_threads(); }
