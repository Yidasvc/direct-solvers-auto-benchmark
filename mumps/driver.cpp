#include "input.hpp"
#include <mpi.h>
#include "dmumps_c.h"
#include "zmumps_c.h"
#include <cstdlib>
#include <sched.h>

using namespace bench;

template<class T> struct Api;
template<> struct Api<double> {
    using Id = DMUMPS_STRUC_C;
    using Value = double;
    static double pack(double x) { return x; }
    static double unpack(double x) { return x; }
    static void call(Id& d) { dmumps_c(&d); }
};
template<> struct Api<Complex> {
    using Id = ZMUMPS_STRUC_C;
    using Value = mumps_double_complex;
    static Value pack(Complex x) { return {x.real(),x.imag()}; }
    static Complex unpack(Value x) { return {x.r,x.i}; }
    static void call(Id& d) { zmumps_c(&d); }
};

void place_rank(int rank, int size) {
    const char* list = std::getenv("BENCH_CPU_IDS");
    require(list, "missing benchmark CPU placement");
    std::vector<int> ids;
    std::istringstream entries(list);
    for (std::string cpu; std::getline(entries,cpu,',');) ids.push_back(std::stoi(cpu));
    require(static_cast<int>(ids.size()) == size, "CPU placement does not match MPI rank count");
    require(ids[rank] >= 0 && ids[rank] < CPU_SETSIZE, "CPU ID outside affinity mask");
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(ids[rank],&set);
    require(sched_setaffinity(0,sizeof(set),&set) == 0, "could not pin MPI rank");
}

template<class T> int solve(const Arguments& args, bool market, int rank, int size) {
    using M = Api<T>;
    using Value = typename M::Value;
    std::unique_ptr<Input<T>> input;
    std::vector<MUMPS_INT> rows, columns;
    std::vector<Value> coeff, rhs;
    int admission = 0;
    const int sym = args.factorization == Method::lu ? 0 : args.factorization == Method::cholesky ? 1 : 2;
    if (!rank) {
        try {
            input = std::make_unique<Input<T>>(args,market);
            if (sym && (!inspect_structure(input->matrix).symmetric || (sym == 1 && std::is_same_v<T,Complex>)))
                throw Unsupported("MUMPS symmetric modes require transpose symmetry; Cholesky here requires real input");
            const auto& a = input->matrix;
            for (int r = 0; r < a.n; ++r) {
                for (auto k = a.offsets[r]; k < a.offsets[r+1]; ++k) {
                    if (sym && a.columns[k] > r) continue;
                    rows.push_back(r+1);
                    columns.push_back(a.columns[k]+1);
                    coeff.push_back(M::pack(a.values[k]));
                }
            }
            rhs.reserve(a.n);
            for (auto value : input->rhs) rhs.push_back(M::pack(value));
        } catch (const Unsupported& ex) {
            event("failure", "\"status\":\"not_applicable\",\"message\":" + json(ex.what()));
            admission = 3;
        } catch (const std::bad_alloc& ex) {
            event("failure", "\"status\":\"allocation_failed\",\"message\":" + json(ex.what()));
            admission = 2;
        } catch (const std::exception& ex) {
            event("failure", "\"status\":\"failed\",\"message\":" + json(ex.what()));
            admission = 2;
        }
    }
    MPI_Bcast(&admission,1,MPI_INT,0,MPI_COMM_WORLD);
    if (admission) return admission;

    typename M::Id id{};
    id.par = 1;
    id.sym = sym;
    id.comm_fortran = MPI_Comm_c2f(MPI_COMM_WORLD);
    id.job = -1;
    M::call(id);
    require(std::string(id.version_number) == "5.9.2", "expected MUMPS 5.9.2");
    id.icntl[0] = id.icntl[1] = id.icntl[2] = -1;
    id.icntl[3] = 0;
    id.icntl[6] = 5;             // METIS; sequential analysis, parallel factorization/solve.
    id.icntl[9] = 0;
    id.icntl[13] = 30;
    id.icntl[15] = 1;
    id.icntl[27] = 1;            // Sequential analysis.
    if (!rank) {
        id.n = input->matrix.n;
        id.nnz = static_cast<MUMPS_INT8>(coeff.size());
        id.irn = rows.data();
        id.jcn = columns.data();
        id.a = coeff.data();
        id.nrhs = 1;
        id.lrhs = id.n;
        id.rhs = rhs.data();
        event("runtime", "\"version\":" + json(id.version_number));
        event("config", "\"mpi_ranks\":" + std::to_string(size) +
              ",\"threads_per_rank\":1,\"blas_threads\":1,\"ordering\":\"metis\","
              "\"analysis_parallel\":false,\"iterative_refinement_steps\":0,\"workspace_relaxation_percent\":30");
    }
    const char* names[] = {"analysis","factorization","solve"};
    int status = 0;
    for (int i = 0; i < 3; ++i) {
        if (!rank) event("phase_begin", "\"phase\":" + json(names[i]));
        MPI_Barrier(MPI_COMM_WORLD);
        const double start = MPI_Wtime();
        id.job = i+1;
        M::call(id);
        const double elapsed = MPI_Wtime() - start;
        double maximum;
        MPI_Reduce(&elapsed,&maximum,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
        status = id.infog[0];
        if (!rank) phase(names[i],maximum,status);
        if (status < 0) break;
    }
    id.job = -2;
    M::call(id);
    if (!rank) {
        if (status < 0) {
            const bool alloc = status == -8 || status == -9 || status == -13 || status == -17 || status == -20;
            event("failure", "\"status\":" + json(alloc ? "allocation_failed" : "failed") +
                  ",\"message\":" + json("MUMPS INFOG(1): " + std::to_string(status)));
        } else {
            std::vector<T> x;
            x.reserve(rhs.size());
            for (auto value : rhs) x.push_back(M::unpack(value));
            emit_residual(*input,x);
        }
    }
    return status < 0 ? 2 : 0;
}

int main(int argc,char** argv) {
    MPI_Init(&argc,&argv);
    int rank,size;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&size);
    try {
        place_rank(rank,size);
        const Arguments args(argc,argv);
        int kind = -1, market = 0;
        if (!rank) {
            try {
                market = matrix_market(args.matrix);
                kind = complex_input(args.matrix,market);
            } catch (const std::exception& ex) {
                event("failure", "\"status\":\"failed\",\"message\":" + json(ex.what()));
            }
        }
        MPI_Bcast(&kind,1,MPI_INT,0,MPI_COMM_WORLD);
        MPI_Bcast(&market,1,MPI_INT,0,MPI_COMM_WORLD);
        const int rc = kind < 0 ? 2 : kind ? solve<Complex>(args,market,rank,size) : solve<double>(args,market,rank,size);
        MPI_Finalize();
        return rc;
    } catch (const std::exception& ex) {
        event("failure", "\"status\":\"failed\",\"message\":" + json(ex.what()));
        MPI_Abort(MPI_COMM_WORLD,2);
        return 2;
    }
}
