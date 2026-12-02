#include "bp_kernel.hpp"
#ifdef CT_OPENMPI_RUNTIME_ONLY
#include "openmpi_runtime_api.hpp"
#else
#include <mpi.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr std::uint64_t magic=0x4354464250303031ULL;
template<class T>
void read_array(std::ifstream& stream,T* out,std::size_t count) {
    if (!stream.read(reinterpret_cast<char*>(out),count*sizeof(T)))
        throw std::runtime_error("Truncated MPI input");
}
template<class T>
void calculate(std::vector<T>& input,const std::vector<double>& theta,
    int n,int m,int d,double dx,double ds,int rank,int ranks,const std::string& output,
    double distribution_start) {
    MPI_Datatype type=sizeof(T)==4?MPI_FLOAT:MPI_DOUBLE;
    if(rank) input.resize(static_cast<std::size_t>(m)*d);
    MPI_Bcast(input.data(),m*d,type,0,MPI_COMM_WORLD);
    const double distribution=MPI_Wtime()-distribution_start;
    const int begin=rank*n/ranks,end=(rank+1)*n/ranks;
    std::vector<T> c(m),s(m),local(static_cast<std::size_t>(end-begin)*n);
    const double compute_start=MPI_Wtime();
    for(int a=0;a<m;++a) { c[a]=std::cos(T(theta[a]));s[a]=std::sin(T(theta[a])); }
    for(int row=begin;row<end;++row) for(int col=0;col<n;++col)
        local[static_cast<std::size_t>(row-begin)*n+col]=ct::pixel<T>(
            input.data(),c.data(),s.data(),d,m,n,T(dx),T(ds),row,col);
    double compute=MPI_Wtime()-compute_start,max_compute=0;
    MPI_Reduce(&compute,&max_compute,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
    std::vector<int> counts(ranks),offsets(ranks);
    for(int r=0;r<ranks;++r) {
        counts[r]=((r+1)*n/ranks-r*n/ranks)*n;
        offsets[r]=(r*n/ranks)*n;
    }
    std::vector<T> image(rank==0?static_cast<std::size_t>(n)*n:0);
    const double gather_start=MPI_Wtime();
    MPI_Gatherv(local.data(),counts[rank],type,image.data(),counts.data(),offsets.data(),
                type,0,MPI_COMM_WORLD);
    const double gather=MPI_Wtime()-gather_start,total=MPI_Wtime()-distribution_start;
    if(rank==0) {
        std::ofstream file(output,std::ios::binary);
        file.write(reinterpret_cast<const char*>(image.data()),image.size()*sizeof(T));
        if(!file) throw std::runtime_error("Could not write MPI output");
        std::ofstream metrics(output+".json");
        metrics.precision(17);
        metrics << "{\"ranks\":"<<ranks<<",\"actual_threads_per_rank\":1,\"precision\":\""
            <<(sizeof(T)==4?"fp32":"fp64")<<"\",\"distribution_seconds\":"<<distribution
            <<",\"compute_max_seconds\":"<<max_compute<<",\"gather_seconds\":"<<gather
            <<",\"native_total_seconds\":"<<total<<"}\n";
        if(!metrics) throw std::runtime_error("Could not write MPI metadata");
    }
}
}

int main(int argc,char** argv) {
    MPI_Init(&argc,&argv);
    int rank=0,ranks=0;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);MPI_Comm_size(MPI_COMM_WORLD,&ranks);
    try {
        if(argc!=3) throw std::runtime_error("Usage: ct_mpi input.bin output.bin");
        std::uint64_t h[5]={};double spacing[2]={};
        std::vector<double> theta,p64;std::vector<float> p32;
        if(rank==0) {
            std::ifstream file(argv[1],std::ios::binary);
            read_array(file,h,5);read_array(file,spacing,2);
            if(h[0]!=magic || h[1]<8 || h[1]>16384 || h[2]<2 || h[3]<2 || h[4]>1 ||
               h[1]*h[1]>std::uint64_t(std::numeric_limits<int>::max()) ||
               h[2]>1000000 || h[3]>1000000 || h[2]*h[3]>std::uint64_t(std::numeric_limits<int>::max()) ||
               !std::isfinite(spacing[0]) || !std::isfinite(spacing[1]) || spacing[0]<=0 || spacing[1]<=0)
                throw std::runtime_error("Invalid MPI dataset header");
            theta.resize(h[2]);read_array(file,theta.data(),theta.size());
            if(h[4]) {p32.resize(h[2]*h[3]);read_array(file,p32.data(),p32.size());}
            else {p64.resize(h[2]*h[3]);read_array(file,p64.data(),p64.size());}
        }
        MPI_Barrier(MPI_COMM_WORLD);
        const double start=MPI_Wtime();
        MPI_Bcast(h,5,MPI_UINT64_T,0,MPI_COMM_WORLD);
        MPI_Bcast(spacing,2,MPI_DOUBLE,0,MPI_COMM_WORLD);
        if(rank) theta.resize(h[2]);
        MPI_Bcast(theta.data(),int(h[2]),MPI_DOUBLE,0,MPI_COMM_WORLD);
        if(h[4]) calculate(p32,theta,h[1],h[2],h[3],spacing[0],spacing[1],rank,ranks,argv[2],start);
        else calculate(p64,theta,h[1],h[2],h[3],spacing[0],spacing[1],rank,ranks,argv[2],start);
        MPI_Finalize();return 0;
    } catch(const std::exception& error) {
        if(rank==0) std::cerr<<error.what()<<'\n';
        MPI_Abort(MPI_COMM_WORLD,1);return 1;
    }
}
