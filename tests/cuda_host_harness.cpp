// Exercise CUDA index mapping as ordinary C++. This does not compile PTX or
// validate CUDA runtime behavior; GPU tests remain separate and may be skipped.
#define __CUDACC__
#define __host__
#define __device__
#define __global__
#define __forceinline__ inline
struct Dimension {int x;};
Dimension blockDim{256},blockIdx{0},threadIdx{0};
#include "../src/ct_cuda.cu"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

template<class Function> void launch(int count,Function function) {
    for(int k=0;k<count;++k) {
        blockIdx.x=k/256;threadIdx.x=k%256;function();
    }
}
int main() {
    constexpr int n=35,m=30,d=51,tile=8;
    std::vector<double> high(m*d),ch(m),sh(m),out(n*n);
    std::vector<float> low(m*d),cl(m),sl(m),single(n*n);
    for(int a=0;a<m;++a) {
        ch[a]=std::cos(a*ct::pi/m);sh[a]=std::sin(a*ct::pi/m);
        cl[a]=float(ch[a]);sl[a]=float(sh[a]);
        for(int j=0;j<d;++j) low[a*d+j]=float(high[a*d+j]=std::sin(.1*j+.3*a));
    }
    const double dx=2./n,ds=dx;
    launch(n*n,[&]{bp64(high.data(),ch.data(),sh.data(),d,m,n,dx,ds,out.data());});
    for(int k=0;k<n*n;++k) if(out[k]!=ct::pixel<double>(high.data(),ch.data(),sh.data(),d,m,n,dx,ds,k/n,k%n))return 1;
    launch(n*n,[&]{bp32(low.data(),cl.data(),sl.data(),d,m,n,float(dx),float(ds),single.data());});
    for(int k=0;k<n*n;++k) if(single[k]!=ct::pixel<float>(low.data(),cl.data(),sl.data(),d,m,n,float(dx),float(ds),k/n,k%n))return 2;
    launch(n*n,[&]{bp_kahan32(low.data(),cl.data(),sl.data(),d,m,n,float(dx),float(ds),single.data());});
    for(int k=0;k<n*n;++k) if(single[k]!=ct::pixel<float,float,true>(low.data(),cl.data(),sl.data(),d,m,n,float(dx),float(ds),k/n,k%n))return 3;
    launch(n*n,[&]{bp_mixed(low.data(),cl.data(),sl.data(),d,m,n,float(dx),float(ds),out.data());});
    for(int k=0;k<n*n;++k) if(out[k]!=ct::pixel<float,double>(low.data(),cl.data(),sl.data(),d,m,n,float(dx),float(ds),k/n,k%n))return 4;
    std::vector<double> probes(25*9);
    launch(25*9,[&]{probe64(high.data(),ch.data(),sh.data(),d,m,n,dx,ds,tile,probes.data());});
    for(int t=0;t<25;++t)for(int j=0;j<9;++j) {
        int r0=t/5*tile,c0=t%5*tile,r1=std::min(n,r0+tile)-1,c1=std::min(n,c0+tile)-1;
        int rows[3]={r0,(r0+r1)/2,r1},cols[3]={c0,(c0+c1)/2,c1};
        if(probes[t*9+j]!=ct::pixel<double>(high.data(),ch.data(),sh.data(),d,m,n,dx,ds,rows[j/3],cols[j%3]))return 5;
    }
    std::fill(out.begin(),out.end(),0.0);
    int ids[3]={0,4,24};
    for(int t=0;t<3;++t)for(int thread=0;thread<256;++thread) {
        blockIdx.x=t;threadIdx.x=thread;
        refine64(high.data(),ch.data(),sh.data(),d,m,n,dx,ds,tile,ids,out.data());
    }
    for(int k=0;k<n*n;++k) {
        int t=(k/n)/tile*5+(k%n)/tile;
        double expected=(t==0 || t==4 || t==24)?ct::pixel<double>(high.data(),ch.data(),sh.data(),d,m,n,dx,ds,k/n,k%n):0;
        if(out[k]!=expected)return 6;
    }
    std::cout<<"CUDA host mapping checks passed (not a GPU execution test).\n";
    return 0;
}
