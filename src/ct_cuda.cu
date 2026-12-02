#include "bp_kernel.hpp"

template<class T,class Acc=T,bool Kahan=false>
__device__ void run_pixel(const T* p,const T* c,const T* s,int d,int m,int n,T dx,T ds,Acc* out) {
    int k=blockDim.x*blockIdx.x+threadIdx.x;
    if(k<n*n) out[k]=ct::pixel<T,Acc,Kahan>(p,c,s,d,m,n,dx,ds,k/n,k%n);
}
extern "C" __global__ void bp64(const double* p,const double* c,const double* s,int d,int m,int n,double dx,double ds,double* out) {
    run_pixel(p,c,s,d,m,n,dx,ds,out);
}
extern "C" __global__ void bp32(const float* p,const float* c,const float* s,int d,int m,int n,float dx,float ds,float* out) {
    run_pixel(p,c,s,d,m,n,dx,ds,out);
}
extern "C" __global__ void bp_kahan32(const float* p,const float* c,const float* s,int d,int m,int n,float dx,float ds,float* out) {
    run_pixel<float,float,true>(p,c,s,d,m,n,dx,ds,out);
}
extern "C" __global__ void bp_mixed(const float* p,const float* c,const float* s,int d,int m,int n,float dx,float ds,double* out) {
    run_pixel<float,double>(p,c,s,d,m,n,dx,ds,out);
}

template<class T>
__device__ void probe_pixel(const T* p,const T* c,const T* s,int d,int m,int n,T dx,T ds,int tile,T* out) {
    int k=blockDim.x*blockIdx.x+threadIdx.x;
    int across=(n+tile-1)/tile;
    if(k>=across*across*9) return;
    int t=k/9,j=k%9,r0=t/across*tile,c0=t%across*tile;
    int r1=(r0+tile<n?r0+tile:n)-1,c1=(c0+tile<n?c0+tile:n)-1;
    int rows[3]={r0,(r0+r1)/2,r1},cols[3]={c0,(c0+c1)/2,c1};
    out[k]=ct::pixel<T>(p,c,s,d,m,n,dx,ds,rows[j/3],cols[j%3]);
}
extern "C" __global__ void probe64(const double* p,const double* c,const double* s,int d,int m,int n,double dx,double ds,int tile,double* out) {
    probe_pixel(p,c,s,d,m,n,dx,ds,tile,out);
}
extern "C" __global__ void probe32(const float* p,const float* c,const float* s,int d,int m,int n,float dx,float ds,int tile,float* out) {
    probe_pixel(p,c,s,d,m,n,dx,ds,tile,out);
}
extern "C" __global__ void refine64(const double* p,const double* c,const double* s,int d,int m,int n,double dx,double ds,int tile,const int* ids,double* out) {
    int across=(n+tile-1)/tile,t=ids[blockIdx.x];
    for(int k=threadIdx.x;k<tile*tile;k+=blockDim.x) {
        int row=t/across*tile+k/tile,col=t%across*tile+k%tile;
        if(row<n && col<n) out[row*n+col]=ct::pixel<double>(p,c,s,d,m,n,dx,ds,row,col);
    }
}
