#include "bp_kernel.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>
#include <omp.h>

namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now()-start).count();
}
template<class T>
void angles(const double* theta, int views, std::vector<T>& cosine, std::vector<T>& sine) {
    cosine.resize(views); sine.resize(views);
    for (int a=0; a<views; ++a) {
        cosine[a] = std::cos(T(theta[a]));
        sine[a] = std::sin(T(theta[a]));
    }
}
template<class T, class Acc=T, bool Kahan=false>
void run(const T* input, const double* theta, int d, int m, int n, double dx, double ds,
         int threads, Acc* out, double* timing, int* team) {
    const auto start = Clock::now();
    std::vector<T> c,s;
    angles(theta,m,c,s);
    timing[0] = elapsed(start);
    const auto compute = Clock::now();
    if (threads == 0) {
        *team = 1;
        for (int row=0; row<n; ++row) for (int col=0; col<n; ++col)
            out[static_cast<long long>(row)*n+col] =
                ct::pixel<T,Acc,Kahan>(input,c.data(),s.data(),d,m,n,T(dx),T(ds),row,col);
    } else {
        #pragma omp parallel num_threads(threads)
        {
            #pragma omp single
            *team = omp_get_num_threads();
            #pragma omp for schedule(static)
            for (int row=0; row<n; ++row) for (int col=0; col<n; ++col)
                out[static_cast<long long>(row)*n+col] =
                    ct::pixel<T,Acc,Kahan>(input,c.data(),s.data(),d,m,n,T(dx),T(ds),row,col);
        }
    }
    timing[1] = elapsed(compute);
    timing[2] = elapsed(start);
}
}

// precision: 0=FP64, 1=FP32; accumulation: 0=plain, 1=Kahan, 2=FP64 sum.
extern "C" int ct_backproject(const void* input, const double* theta, int d, int m,
    int n, double dx, double ds, int precision, int accumulation, int threads,
    void* output, double* timing, int* team) {
    if (!input || !theta || !output || !timing || !team || d<2 || m<2 || n<8 ||
        !std::isfinite(dx) || !std::isfinite(ds) || dx<=0 || ds<=0 || threads<0 ||
        precision<0 || precision>1 || accumulation<0 || accumulation>2) return -1;
    if (precision==0) {
        if (accumulation==1)
            run<double,double,true>(static_cast<const double*>(input),theta,d,m,n,dx,ds,threads,static_cast<double*>(output),timing,team);
        else run<double>(static_cast<const double*>(input),theta,d,m,n,dx,ds,threads,static_cast<double*>(output),timing,team);
    } else if (accumulation==2)
        run<float,double>(static_cast<const float*>(input),theta,d,m,n,dx,ds,threads,static_cast<double*>(output),timing,team);
    else if (accumulation==1)
        run<float,float,true>(static_cast<const float*>(input),theta,d,m,n,dx,ds,threads,static_cast<float*>(output),timing,team);
    else run<float>(static_cast<const float*>(input),theta,d,m,n,dx,ds,threads,static_cast<float*>(output),timing,team);
    return 0;
}

// Nine sentinel pixels per tile, not a full FP64 reference image. These probes
// provide an empirical risk estimate; unsampled pixels can exceed the estimate.
extern "C" int ct_probe(const double* high, const float* low, const double* theta,
    int d,int m,int n,double dx,double ds,int tile,int threads,double* errors,
    double* timing,int* team) {
    if (!high || !low || !theta || !errors || !timing || !team || d<2 || m<2 || n<8 ||
        tile<1 || threads<1 || dx<=0 || ds<=0) return -1;
    std::vector<double> ch,sh; std::vector<float> cl,sl;
    angles(theta,m,ch,sh); angles(theta,m,cl,sl);
    const int across=(n+tile-1)/tile, count=across*across;
    std::vector<double> values(static_cast<long long>(count)*9);
    const auto start = Clock::now();
    #pragma omp parallel num_threads(threads)
    {
        #pragma omp single
        *team=omp_get_num_threads();
        #pragma omp for schedule(static)
        for (int t=0; t<count; ++t) {
            int first_r=t/across*tile, last_r=std::min(n,first_r+tile)-1;
            int first_c=t%across*tile, last_c=std::min(n,first_c+tile)-1;
            int rows[3]={first_r,(first_r+last_r)/2,last_r};
            int cols[3]={first_c,(first_c+last_c)/2,last_c};
            int k=0;
            for(int row:rows) for(int col:cols)
                values[t*9+k++]=ct::pixel<double>(high,ch.data(),sh.data(),d,m,n,dx,ds,row,col);
        }
    }
    timing[0]=elapsed(start);
    const auto second=Clock::now();
    #pragma omp parallel for schedule(static) num_threads(threads)
    for(int t=0;t<count;++t) {
        int first_r=t/across*tile,last_r=std::min(n,first_r+tile)-1;
        int first_c=t%across*tile,last_c=std::min(n,first_c+tile)-1;
        int rows[3]={first_r,(first_r+last_r)/2,last_r};
        int cols[3]={first_c,(first_c+last_c)/2,last_c};
        int k=0; double error=0;
        for(int row:rows) for(int col:cols) {
            const float value=ct::pixel<float>(low,cl.data(),sl.data(),d,m,n,float(dx),float(ds),row,col);
            error=std::max(error,std::abs(values[t*9+k++]-double(value)));
        }
        errors[t]=error;
    }
    timing[1]=elapsed(second);
    return count*9;
}

extern "C" int ct_refine(const double* input,const double* theta,int d,int m,int n,
    double dx,double ds,int tile,const int* ids,int count,int threads,double* output,
    double* timing,int* team) {
    if (!input || !theta || !output || !timing || !team || (count && !ids) ||
        d<2 || m<2 || n<8 || tile<1 || count<0 || threads<1 || dx<=0 || ds<=0) return -1;
    const int across=(n+tile-1)/tile;
    for(int i=0;i<count;++i) if(ids[i]<0 || ids[i]>=across*across) return -1;
    const auto start=Clock::now();
    std::vector<double> c,s; angles(theta,m,c,s);
    #pragma omp parallel num_threads(threads)
    {
        #pragma omp single
        *team=omp_get_num_threads();
        #pragma omp for schedule(dynamic,1)
        for(int i=0;i<count;++i) {
            const int first_r=ids[i]/across*tile,first_c=ids[i]%across*tile;
            for(int row=first_r;row<std::min(n,first_r+tile);++row)
                for(int col=first_c;col<std::min(n,first_c+tile);++col)
                    output[static_cast<long long>(row)*n+col]=ct::pixel<double>(
                        input,c.data(),s.data(),d,m,n,dx,ds,row,col);
        }
    }
    *timing=elapsed(start);
    return 0;
}
