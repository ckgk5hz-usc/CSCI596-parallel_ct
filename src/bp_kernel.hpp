#pragma once

// This pixel calculation is shared by the CPU, MPI and CUDA implementations.
#ifdef __CUDACC__
#define CT_INLINE __host__ __device__ __forceinline__
#else
#define CT_INLINE inline
#endif

namespace ct {
constexpr double pi = 3.141592653589793238462643383279502884;

template<class T, class Acc = T, bool Compensated = false>
CT_INLINE Acc pixel(const T* projection, const T* cosine, const T* sine,
                    int detectors, int views, int size, T dx, T ds, int row, int col) {
    const T x = (T(col)-T(size-1)*T(0.5))*dx;
    const T y = (T(size-1)*T(0.5)-T(row))*dx;
    const T center = T(detectors-1)*T(0.5);
    Acc sum = 0, correction = 0;
    for (int angle=0; angle<views; ++angle) {
        const T position = (x*cosine[angle]+y*sine[angle])/ds+center;
        if (!(position >= T(0) && position <= T(detectors-1))) continue;
        const int j = static_cast<int>(position); // nonnegative: truncation is floor
        const T* sample = projection+static_cast<long long>(angle)*detectors+j;
        T value = sample[0];
        if (j < detectors-1) {
            const T fraction = position-T(j);
            value = sample[0]*(T(1)-fraction)+sample[1]*fraction;
        }
        if constexpr (Compensated) {
            const Acc adjusted = Acc(value)-correction;
            const Acc next = sum+adjusted;
            correction = (next-sum)-adjusted;
            sum = next;
        } else sum += Acc(value);
    }
    return sum*Acc(pi)/Acc(views);
}
}
