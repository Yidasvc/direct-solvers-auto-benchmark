#pragma once

#include "input.hpp"
#include <cuda_runtime_api.h>

namespace bench {
inline void cuda_check(cudaError_t status) {
    if (status == cudaSuccess) return;
    if (status == cudaErrorMemoryAllocation) throw AllocationError(cudaGetErrorString(status));
    throw SolverError(cudaGetErrorString(status));
}

template<class T> class DeviceBuffer {
    T* pointer_ = nullptr;
    std::size_t count_;
public:
    explicit DeviceBuffer(std::size_t count) : count_(count) {
        cuda_check(cudaMalloc(reinterpret_cast<void**>(&pointer_),std::max<std::size_t>(count,1)*sizeof(T)));
    }
    explicit DeviceBuffer(const std::vector<T>& data) : DeviceBuffer(data.size()) {
        if (count_) cuda_check(cudaMemcpy(pointer_,data.data(),count_*sizeof(T),cudaMemcpyHostToDevice));
    }
    ~DeviceBuffer() { cudaFree(pointer_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* get() const { return pointer_; }
    std::vector<T> download() const {
        std::vector<T> data(count_);
        if (count_) cuda_check(cudaMemcpy(data.data(),pointer_,count_*sizeof(T),cudaMemcpyDeviceToHost));
        return data;
    }
};

inline std::string gpu_description() {
    cudaDeviceProp props{};
    cuda_check(cudaGetDeviceProperties(&props,0));
    return json(props.name);
}
}
