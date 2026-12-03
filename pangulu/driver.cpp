#include "cuda_io.hpp"
#include <dlfcn.h>
#include <pangulu.h>

using namespace bench;

void check(pangulu_status_t code, const std::string& operation) {
    if (code == PANGULU_STATUS_SUCCESS) return;
    const auto message = operation + " returned PanguLU status " + std::to_string(code);
    if (code == PANGULU_STATUS_LICENSE_ERROR) throw AuthorizationError(message);
    if (code == PANGULU_STATUS_ALLOC_FAILED) throw AllocationError(message);
    throw SolverError(message);
}

struct Session {
    pangulu_handle_t handle{};
    pangulu_matrix_t a{};
    pangulu_vector_t x{}, b{};
    ~Session() {
        if (a) pangulu_matrix_destroy(a);
        if (x) pangulu_vector_destroy(x);
        if (b) pangulu_vector_destroy(b);
        if (handle) pangulu_destroy(handle);
    }
};

template<class T> void solve(Input<T> input, const Arguments& args) {
    static_assert(sizeof(Complex) == 2*sizeof(double));
    constexpr bool complex = std::is_same_v<T,Complex>;
    constexpr auto scalar = complex ? PANGULU_C_64F : PANGULU_R_64F;
    const bool general = args.factorization == Method::lu;
    const bool positive = args.factorization == Method::cholesky;
    const auto symmetry = general ? Structure<T>{} : inspect_structure(input.matrix);
    if (!general && (positive ? !symmetry.hermitian : !(symmetry.symmetric || symmetry.hermitian)))
        throw Unsupported("selected factorization requires a symmetric or supported Hermitian matrix");
    const auto type = general ? PANGULU_MATRIX_GENERAL :
                      positive ? (complex ? PANGULU_MATRIX_HPD : PANGULU_MATRIX_SPD) :
                      complex && symmetry.hermitian ? PANGULU_MATRIX_HERMITIAN : PANGULU_MATRIX_SYMMETRIC;
    int visible = 0;
    cuda_check(cudaGetDeviceCount(&visible));
    require(visible == 1, "expose a single licensed GPU using CUDA_VISIBLE_DEVICES");
    cuda_check(cudaSetDevice(0));
    Dl_info library{};
    require(dladdr(reinterpret_cast<const void*>(&pangulu_create),&library) && library.dli_fname,
            "unable to identify the loaded PanguLU library");
    event("runtime", "\"version\":\"26.48\",\"device\":" + gpu_description() +
          ",\"library_path\":" + json(library.dli_fname));
    auto& a = input.matrix;
    DeviceBuffer<T> b(input.rhs), x(a.n);
    cuda_check(cudaMemset(x.get(),0,a.n*sizeof(T)));

    Session s;
    check(pangulu_create(0,&s.handle),"pangulu_create");
    check(pangulu_config_set(s.handle,PANGULU_REORDERING_METHOD,L1),"L1 reordering");
    check(pangulu_reordering_algo_set(s.handle,PANGULU_REORDERING_ALGO_ND),"ND ordering");
    check(pangulu_config_set(s.handle,PANGULU_REUSE_LEVEL,L0),"L0 reuse");
    event("config", "\"reordering_level\":\"L1\",\"ordering\":\"nested_dissection\",\"reuse_level\":\"L0\"");
    check(pangulu_matrix_create_sym(&s.a,PANGULU_MATRIX_LAYOUT_CSR,a.n,a.n,a.values.size(),1,a.offsets.data(),
          a.columns.data(),a.values.data(),PANGULU_R_64I,PANGULU_R_32I,scalar,type,
          PANGULU_MATRIX_VIEW_FULL,PANGULU_MEMORY_HOST),"pangulu_matrix_create_sym");
    check(pangulu_vector_create(&s.x,a.n,x.get(),scalar,PANGULU_MEMORY_DEVICE),"pangulu_vector_create x");
    check(pangulu_vector_create(&s.b,a.n,b.get(),scalar,PANGULU_MEMORY_DEVICE),"pangulu_vector_create b");
    const pangulu_phase_t ops[] = {PANGULU_PHASE_ANALYSIS,PANGULU_PHASE_NUMERIC_FACTORISATION,PANGULU_PHASE_SOLVE};
    const char* names[] = {"analysis","factorization","solve"};
    for (int i = 0; i < 3; ++i) {
        cuda_check(cudaDeviceSynchronize());
        event("phase_begin", "\"phase\":" + json(names[i]));
        const auto start = Clock::now();
        const auto rc = pangulu_execute(s.handle,ops[i],s.a,i == 2 ? s.x : nullptr,i == 2 ? s.b : nullptr);
        const auto sync = cudaDeviceSynchronize();
        phase(names[i],seconds(start),rc ? static_cast<int>(rc) : static_cast<int>(sync));
        check(rc,names[i]);
        cuda_check(sync);
    }
    emit_residual(input,x.download());
}

int main(int argc,char** argv) {
    return single_process(argc,argv,[](auto input,const auto& args,const char*) { solve(std::move(input),args); });
}
