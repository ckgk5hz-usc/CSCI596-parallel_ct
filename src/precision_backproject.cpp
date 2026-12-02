// CPU proof of concept for selective precision, not a validated error bound.
// Historical baseline using the same filtered input for FP32/FP64.
// The current CUDA implementation is in ct_cuda.cu.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <vector>
#include <omp.h>

namespace {
using Clock = std::chrono::steady_clock;
constexpr double pi = 3.141592653589793238462643383279502884;
constexpr double unit_roundoff = std::numeric_limits<float>::epsilon() * 0.5;
double seconds(Clock::time_point from) {
    return std::chrono::duration<double>(Clock::now() - from).count();
}

template<typename T>
T pixel(const T* projection, const std::vector<T>& cosine, const std::vector<T>& sine,
        int detectors, int views, int size, T dx, T ds, int row, int col) {
    const T x = (T(col) - T(size-1)*T(0.5))*dx;
    const T y = (T(size-1)*T(0.5) - T(row))*dx;
    const T center = T(detectors-1)*T(0.5);
    T sum = 0;
    for (int a = 0; a < views; ++a) {
        const T position = (x*cosine[a] + y*sine[a])/ds + center;
        if (position < 0 || position > T(detectors-1)) continue;
        const int j = static_cast<int>(std::floor(position));
        const T* p = projection + static_cast<std::size_t>(a)*detectors + j;
        if (j == detectors-1) sum += p[0];
        else {
            const T fraction = position-T(j);
            sum += p[0]*(T(1)-fraction) + p[1]*fraction;
        }
    }
    return sum * T(pi) / T(views);
}

float tracked_pixel(const float* projection, const std::vector<float>& slopes,
                    const std::vector<float>& cosine, const std::vector<float>& sine,
                    int detectors, int views, int size, float dx, float ds,
                    int row, int col, double& indicator) {
    const float x = (float(col)-float(size-1)*0.5f)*dx;
    const float y = (float(size-1)*0.5f-float(row))*dx;
    const float center = float(detectors-1)*0.5f;
    float sum = 0;
    double sum_abs = 0, interpolation_budget = 0;
    for (int a = 0; a < views; ++a) {
        const float position = (x*cosine[a]+y*sine[a])/ds + center;
        if (position < 0 || position > float(detectors-1)) continue;
        const int j = static_cast<int>(std::floor(position));
        const std::size_t offset = static_cast<std::size_t>(a)*detectors+j;
        const float low = projection[offset];
        const float high = projection[offset+(j < detectors-1 ? 1 : 0)];
        const float fraction = position-float(j);
        const float value = (j == detectors-1 ? low : low*(1.0f-fraction)+high*fraction);
        sum += value;
        sum_abs += std::abs(double(value));
        // Heuristic coordinate uncertainty in detector-index units. The
        // constant 12 has not been calibrated or proved for general inputs.
        // The local slope window is not a global Lipschitz bound.
        const double coordinate_error = 12.0*unit_roundoff*(
            std::abs(double(x)*cosine[a]/ds) +
            std::abs(double(y)*sine[a]/ds) + center + 1.0);
        interpolation_budget += coordinate_error*slopes[offset] +
            4.0*unit_roundoff*(std::abs(double(low))+std::abs(double(high)));
    }
    const double nu = views*unit_roundoff;
    const double gamma = (nu < 1.0 ? nu/(1.0-nu) : std::numeric_limits<double>::infinity());
    const float result = sum*float(pi)/float(views);
    indicator = (interpolation_budget+gamma*sum_abs)*pi/views +
        2.0*unit_roundoff*std::abs(double(result));
    return result;
}
}

// mode: 0=FP64; 1=FP32; 2=tracked FP32 plus selective full FP64 recomputation.
// timings: setup, first pass, tile selection, recomputation, complete native call.
extern "C" int bp_precision(const double* projection, const double* angles,
    int detectors, int views, int size, double dx, double ds, int mode,
    int tile, int threads, double tolerance, double* output, double* indicator,
    unsigned char* selected, double* timings, int* actual_team) {
    if (!projection || !angles || !output || !indicator || !selected || !timings ||
        !actual_team || detectors < 2 || views < 2 || size < 8 || dx <= 0 || ds <= 0 ||
        mode < 0 || mode > 2 || tile < 1 || threads < 1 || tolerance < 0) return -1;
    const auto begin = Clock::now();
    std::vector<double> c64(views), s64(views);
    for (int a=0; a<views; ++a) {
        c64[a] = std::cos(angles[a]); s64[a] = std::sin(angles[a]);
    }
    std::vector<float> p32, c32, s32, slopes;
    if (mode != 0) {
        p32.assign(projection, projection+static_cast<std::size_t>(views)*detectors);
        c32.assign(c64.begin(), c64.end()); s32.assign(s64.begin(), s64.end());
    }
    if (mode == 2) {
        slopes.resize(p32.size());
        for (int a=0; a<views; ++a) for (int j=0; j<detectors; ++j) {
            float slope = 0;
            for (int k=std::max(0,j-2); k<=std::min(detectors-2,j+2); ++k) {
                const std::size_t q = static_cast<std::size_t>(a)*detectors+k;
                slope = std::max(slope, std::abs(p32[q+1]-p32[q]));
            }
            slopes[static_cast<std::size_t>(a)*detectors+j] = slope;
        }
    }
    timings[0] = seconds(begin);
    auto stage = Clock::now();
    #pragma omp parallel num_threads(threads)
    {
        #pragma omp single
        *actual_team = omp_get_num_threads();
        #pragma omp for schedule(static)
        for (int row=0; row<size; ++row) for (int col=0; col<size; ++col) {
            const std::size_t k = static_cast<std::size_t>(row)*size+col;
            if (mode == 0) output[k] = pixel(projection,c64,s64,detectors,views,size,dx,ds,row,col);
            else if (mode == 1) output[k] = pixel(p32.data(),c32,s32,detectors,views,size,float(dx),float(ds),row,col);
            else output[k] = tracked_pixel(p32.data(),slopes,c32,s32,detectors,views,size,float(dx),float(ds),row,col,indicator[k]);
        }
    }
    timings[1] = seconds(stage);
    timings[2] = timings[3] = 0;
    const int across = (size+tile-1)/tile;
    int count = 0;
    if (mode == 2) {
        stage = Clock::now();
        for (int ty=0; ty<across; ++ty) for (int tx=0; tx<across; ++tx) {
            bool flag = false;
            for (int row=ty*tile; row<std::min(size,(ty+1)*tile); ++row)
                for (int col=tx*tile; col<std::min(size,(tx+1)*tile); ++col)
                    flag = flag || indicator[static_cast<std::size_t>(row)*size+col] > tolerance;
            selected[ty*across+tx] = flag;
            count += flag;
        }
        timings[2] = seconds(stage);
        stage = Clock::now();
        #pragma omp parallel for schedule(static) num_threads(threads)
        for (int t=0; t<across*across; ++t) {
            if (!selected[t]) continue;
            const int ty=t/across, tx=t%across;
            for (int row=ty*tile; row<std::min(size,(ty+1)*tile); ++row)
                for (int col=tx*tile; col<std::min(size,(tx+1)*tile); ++col)
                    output[static_cast<std::size_t>(row)*size+col] =
                        pixel(projection,c64,s64,detectors,views,size,dx,ds,row,col);
        }
        timings[3] = seconds(stage);
    }
    timings[4] = seconds(begin);
    return count;
}
