#pragma once
// Minimal C declarations for the explicitly selected Open MPI runtime-only
// build. Prefer the vendor mpi.h for portable builds. Tested with Open MPI 5.0.7.
// Open MPI represents these handles as pointers to exported opaque objects.
extern "C" {
extern char ompi_mpi_comm_world,ompi_mpi_double,ompi_mpi_float,ompi_mpi_uint64_t,ompi_mpi_op_max;
int MPI_Init(int*,char***);
int MPI_Finalize();
int MPI_Comm_rank(void*,int*);
int MPI_Comm_size(void*,int*);
int MPI_Bcast(void*,int,void*,int,void*);
int MPI_Barrier(void*);
int MPI_Reduce(const void*,void*,int,void*,void*,int,void*);
int MPI_Gatherv(const void*,int,void*,void*,const int*,const int*,void*,int,void*);
int MPI_Abort(void*,int);
double MPI_Wtime();
}
using MPI_Datatype=void*;
#define MPI_COMM_WORLD static_cast<void*>(&ompi_mpi_comm_world)
#define MPI_DOUBLE static_cast<void*>(&ompi_mpi_double)
#define MPI_FLOAT static_cast<void*>(&ompi_mpi_float)
#define MPI_UINT64_T static_cast<void*>(&ompi_mpi_uint64_t)
#define MPI_MAX static_cast<void*>(&ompi_mpi_op_max)
