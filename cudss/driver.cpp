#include "cuda_io.hpp"
#include <cudss.h>
#include <cstdlib>

using namespace bench;

void check(cudssStatus_t rc, const std::string& operation) {
    if (rc == CUDSS_STATUS_SUCCESS) return;
    const auto error = operation + " returned cuDSS status " + std::to_string(rc);
    if (rc == CUDSS_STATUS_ALLOC_FAILED) throw AllocationError(error);
    throw SolverError(error);
}

struct Session {
    cudssHandle_t handle{};
    cudssConfig_t config{};
    cudssData_t data{};
    cudssMatrix_t a{}, x{}, b{};
    ~Session() {
        if (a) cudssMatrixDestroy(a);
        if (x) cudssMatrixDestroy(x);
        if (b) cudssMatrixDestroy(b);
        if (data) cudssDataDestroy(handle,data);
        if (config) cudssConfigDestroy(config);
        if (handle) cudssDestroy(handle);
    }
    void set(cudssConfigParam_t knob, int value) {
        check(cudssConfigSet(config,knob,&value,sizeof(value)),"cudssConfigSet");
        int actual = -1;
        size_t written = 0;
        check(cudssConfigGet(config,knob,&actual,sizeof(actual),&written),"cudssConfigGet");
        require(actual == value && written == sizeof(value), "cuDSS configuration readback differs");
    }
};

template<class T> void solve(const Input<T>& input, const Arguments& args, const char*) {
    static_assert(sizeof(Complex) == 2*sizeof(double));
    constexpr cudaDataType_t type = std::is_same_v<T,Complex> ? CUDA_C_64F : CUDA_R_64F;
    const bool general = args.factorization == Method::lu;
    const bool positive = args.factorization == Method::cholesky;
    const auto symmetry = general ? Structure<T>{} : inspect_structure(input.matrix);
    if (!general && (positive ? !symmetry.hermitian : !(symmetry.symmetric || symmetry.hermitian)))
        throw Unsupported("selected factorization requires a symmetric or supported Hermitian matrix");
    const auto mt = general ? CUDSS_MTYPE_GENERAL :
                    positive ? (std::is_same_v<T,Complex> ? CUDSS_MTYPE_HPD : CUDSS_MTYPE_SPD) :
                    std::is_same_v<T,Complex> && symmetry.hermitian ? CUDSS_MTYPE_HERMITIAN : CUDSS_MTYPE_SYMMETRIC;
    int major = 0, minor = 0, patch = 0;
    check(cudssGetProperty(MAJOR_VERSION,&major),"cudssGetProperty");
    check(cudssGetProperty(MINOR_VERSION,&minor),"cudssGetProperty");
    check(cudssGetProperty(PATCH_LEVEL,&patch),"cudssGetProperty");
    require(major == 1 && minor == 0 && patch == 0, "expected cuDSS 1.0.0");
    const auto* threading = std::getenv("CUDSS_THREADING_LIBRARY");
    require(threading && *threading, "provide the vendor lib cudss_mtlayer_gomp using CUDSS_THREADING_LIBRARY");
    cuda_check(cudaSetDevice(0));
    event("runtime", "\"version\":\"1.0.0\",\"device\":" + gpu_description());

    Matrix<T> triangle;
    if (!general) triangle = upper_triangle(input.matrix);
    const auto& a = general ? input.matrix : triangle;
    DeviceBuffer<std::int64_t> offsets(a.offsets);
    DeviceBuffer<std::int32_t> columns(a.columns);
    DeviceBuffer<T> values(a.values), b(input.rhs), x(a.n);
    cuda_check(cudaMemset(x.get(),0,a.n*sizeof(T)));

    Session s;
    check(cudssCreate(&s.handle),"cudssCreate");
    check(cudssSetThreadingLayer(s.handle,threading),"cudssSetThreadingLayer");
    check(cudssConfigCreate(&s.config),"cudssConfigCreate");
    check(cudssDataCreate(s.handle,&s.data),"cudssDataCreate");
    s.set(CUDSS_CONFIG_HOST_NTHREADS,8);
    s.set(CUDSS_CONFIG_REORDERING_ALG,CUDSS_REORDERING_ALG_NESTED_DISSECTION);
    // Matching is defined for general matrices. Symmetric methods use shared row/column permutations.
    s.set(CUDSS_CONFIG_MATCHING_ALG,general ? CUDSS_MATCHING_ALG_MAX_DIAG_PRODUCT : CUDSS_MATCHING_ALG_NONE);
    s.set(CUDSS_CONFIG_IR_N_STEPS,0);
    event("config", std::string("\"reordering_threads\":8,\"ordering\":\"nested_dissection\","
                                "\"threading_layer\":\"gomp\",\"iterative_refinement_steps\":0,\"matching\":") +
                    (general ? "true" : "false"));
    check(cudssMatrixCreateCsr(&s.a,a.n,a.n,a.values.size(),offsets.get(),nullptr,columns.get(),values.get(),
          CUDA_R_64I,CUDA_R_32I,type,mt,general ? CUDSS_MVIEW_FULL : CUDSS_MVIEW_UPPER,CUDSS_BASE_ZERO),
          "cudssMatrixCreateCsr");
    check(cudssMatrixCreateDn(&s.x,a.n,1,a.n,x.get(),type,CUDSS_LAYOUT_COL_MAJOR),"cudssMatrixCreateDn x");
    check(cudssMatrixCreateDn(&s.b,a.n,1,a.n,b.get(),type,CUDSS_LAYOUT_COL_MAJOR),"cudssMatrixCreateDn b");
    const int operations[] = {CUDSS_PHASE_ANALYSIS,CUDSS_PHASE_FACTORIZATION,CUDSS_PHASE_SOLVE};
    const char* names[] = {"analysis","factorization","solve"};
    for (int i = 0; i < 3; ++i) {
        cuda_check(cudaDeviceSynchronize());
        event("phase_begin", "\"phase\":" + json(names[i]));
        const auto start = Clock::now();
        const auto rc = cudssExecute(s.handle,operations[i],s.config,s.data,s.a,s.x,s.b);
        const auto sync = cudaDeviceSynchronize();
        const double elapsed = seconds(start);
        int info = 0;
        size_t written = 0;
        if (rc == CUDSS_STATUS_SUCCESS && sync == cudaSuccess)
            check(cudssDataGet(s.handle,s.data,CUDSS_DATA_INFO,&info,sizeof(info),&written),"cudssDataGet");
        phase(names[i],elapsed,rc ? static_cast<int>(rc) : sync ? static_cast<int>(sync) : info);
        check(rc,names[i]);
        cuda_check(sync);
        if (info != 0) throw SolverError(std::string(names[i]) + " returned CUDSS_DATA_INFO " + std::to_string(info));
    }
    emit_residual(input,x.download());
}

int main(int argc,char** argv) {
    return single_process(argc,argv,[](const auto& input,const auto& args,const char* library) { solve(input,args,library); });
}
