#include "input.hpp"
#include <dlfcn.h>
#include <sys/resource.h>

using namespace bench;

class Library {
    void* handle_;
public:
    explicit Library(const char* file) : handle_(dlopen(file, RTLD_NOW | RTLD_LOCAL)) {
        if (!handle_) throw std::runtime_error(dlerror());
    }
    ~Library() { dlclose(handle_); }
    template<class Function> Function symbol(const char* name) {
        auto pointer = dlsym(handle_, name);
        require(pointer, std::string("missing oneMKL symbol: ") + name);
        return reinterpret_cast<Function>(pointer);
    }
};

template<class T> void solve(const Input<T>& input, const Arguments& args, const char* library_path) {
    constexpr bool complex = std::is_same_v<T,Complex>;
    const bool general = args.factorization == Method::lu;
    const bool positive = args.factorization == Method::cholesky;
    const auto structure = general ? Structure<T>{} : inspect_structure(input.matrix);
    if (!general && (positive ? !structure.hermitian : !(structure.symmetric || structure.hermitian)))
        throw Unsupported("selected factorization requires a symmetric or supported Hermitian matrix");

    Matrix<T> triangle;
    if (!general) triangle = upper_triangle(input.matrix);
    const auto& a = general ? input.matrix : triangle;
    if (a.values.size() > INT_MAX) throw Unsupported("PARDISO LP64 index range exceeded");
    std::vector<int> offsets(a.offsets.begin(), a.offsets.end());
    std::vector<int> permutation(a.n);
    std::vector<T> b = input.rhs, x(a.n);

    Library lib(library_path);
    using Pardiso = void(*)(void**, const int*,const int*,const int*,const int*,const int*,const void*,
                            const int*,const int*,int*,const int*,int*,const int*,void*,void*,int*);
    auto call = lib.symbol<Pardiso>("pardiso");
    auto init = lib.symbol<void(*)(void**,const int*,int*)>("pardisoinit");
    auto version_query = lib.symbol<void(*)(char*,int)>("mkl_get_version_string");
    char version[256]{};
    version_query(version, sizeof(version));
    version[sizeof(version)-1] = '\0';
    require(std::string(version).find("Version 2026.2") != std::string::npos,
            std::string("expected oneMKL 2026.2 runtime family, found ") + version);
    lib.symbol<void(*)(int)>("MKL_Set_Num_Threads")(args.threads);
    lib.symbol<void(*)(int)>("MKL_Set_Dynamic")(0);
    require(lib.symbol<int(*)()>("MKL_Get_Max_Threads")() == args.threads, "oneMKL thread count mismatch");
    Dl_info library{};
    require(dladdr(reinterpret_cast<const void*>(version_query),&library) && library.dli_fname,
            "unable to identify the loaded oneMKL runtime");
    std::string runtime_version(version);
    runtime_version.erase(runtime_version.find_last_not_of(" \t\r\n") + 1);
    event("runtime", "\"version\":" + json("2026.2.2") + ",\"version_string\":" + json(runtime_version) +
          ",\"library_path\":" + json(library.dli_fname));

    const int mtype = general ? (complex ? 13 : 11) :
                      positive ? (complex ? 4 : 2) : (complex ? (structure.hermitian ? -4 : 6) : -2);
    void* state[64]{};
    int config[64]{};
    init(state,&mtype,config);
    config[0] = 1;
    config[1] = 2;               // METIS nested dissection.
    config[7] = 0;
    config[9] = 13;
    config[10] = !positive;
    config[12] = !positive;
    config[26] = 1;
    config[34] = 1;              // Zero-based CSR.
    event("config", "\"threads\":" + std::to_string(args.threads) +
          ",\"ordering\":\"metis\",\"dynamic_threads\":false,\"matching\":" + (positive ? "false" : "true") +
          ",\"scaling\":" + (positive ? "false" : "true") +
          ",\"iterative_refinement_steps_requested\":0,\"pivot_perturbation_exponent\":13,"
          "\"matrix_check\":true,\"index_base\":0");
    const int one = 1, quiet = 0;
    auto execute = [&](int op) {
        int status = 0;
        call(state,&one,&one,&mtype,&op,&a.n,a.values.data(),offsets.data(),a.columns.data(),
             permutation.data(),&one,config,&quiet,b.data(),x.data(),&status);
        return status;
    };
    const char* names[] = {"analysis","factorization","solve"};
    const int operations[] = {11,22,33};
    for (int i = 0; i < 3; ++i) {
        event("phase_begin", "\"phase\":" + json(names[i]));
        const auto start = Clock::now();
        const int status = execute(operations[i]);
        phase(names[i], seconds(start), status);
        if (status) {
            execute(-1);
            if (status == -2) throw AllocationError("PARDISO memory allocation failed");
            throw SolverError(std::string("PARDISO ") + names[i] + " returned " + std::to_string(status));
        }
    }
    execute(-1);
    emit_residual(input,x);
}

int main(int argc,char** argv) {
    const int rc = single_process(argc,argv,[](const auto& input,const auto& args,const char* library) {
        solve(input,args,library);
    });
    rusage usage{};
    if (getrusage(RUSAGE_SELF,&usage) == 0 && usage.ru_maxrss > 0)
        event("memory", "\"peak_bytes\":" + std::to_string(static_cast<std::uint64_t>(usage.ru_maxrss)*1024));
    return rc;
}
