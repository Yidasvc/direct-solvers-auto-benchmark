CXX       ?= g++
MPICXX    ?= mpicxx
BUILD_DIR ?= build
CXXFLAGS  ?= -O3 -std=c++17 -fopenmp
CPPFLAGS  += -Icommon
CUDA_ROOT ?= /usr/local/cuda
CUDA_LIB  ?= $(CUDA_ROOT)/lib64
CUDSS_LIB ?= $(CUDSS_ROOT)/lib
PANGULU_LIB ?= $(PANGULU_ROOT)/lib

COMMON = common/input.hpp common/petsc8_io.hpp

.PHONY: all pardiso mumps cudss pangulu clean
all: pardiso mumps cudss pangulu
pardiso: $(BUILD_DIR)/bench-pardiso
mumps: $(BUILD_DIR)/bench-mumps
cudss: $(BUILD_DIR)/bench-cudss
pangulu: $(BUILD_DIR)/bench-pangulu

$(BUILD_DIR):
	mkdir -p "$@"

$(BUILD_DIR)/bench-pardiso: pardiso/driver.cpp $(COMMON) | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) "$<" -ldl -o "$@"

$(BUILD_DIR)/bench-mumps: mumps/driver.cpp $(COMMON) | $(BUILD_DIR)
	test -f "$(MUMPS_ROOT)/include/dmumps_c.h" && test -n "$(METIS_LIB)" && test -n "$(MKL_LIB)"
	$(MPICXX) $(CPPFLAGS) $(CXXFLAGS) -DOMPI_SKIP_MPICXX -I"$(MUMPS_ROOT)/include" "$<" \
	  -Wl,--start-group "$(MUMPS_ROOT)/lib/libdmumps.a" "$(MUMPS_ROOT)/lib/libzmumps.a" \
	  "$(MUMPS_ROOT)/lib/libmumps_common.a" "$(MUMPS_ROOT)/lib/libpord.a" -Wl,--end-group \
	  "$(METIS_LIB)" -lmpi_mpifh -L"$(MKL_LIB)" -Wl,-rpath,"$(MKL_LIB):$(dir $(METIS_LIB))" \
	  -l:libmkl_scalapack_lp64.so.2 -l:libmkl_blacs_openmpi_lp64.so.2 \
	  -Wl,--start-group -l:libmkl_intel_lp64.so.3 -l:libmkl_core.so.3 -l:libmkl_sequential.so.3 \
	  -Wl,--end-group -lgfortran -lquadmath -lpthread -ldl -lm -o "$@"

$(BUILD_DIR)/bench-cudss: cudss/driver.cpp common/cuda_io.hpp $(COMMON) | $(BUILD_DIR)
	test -f "$(CUDSS_ROOT)/include/cudss.h"
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -I"$(CUDA_ROOT)/include" -I"$(CUDSS_ROOT)/include" "$<" \
	  -L"$(CUDA_LIB)" -L"$(CUDSS_LIB)" -Wl,-rpath,"$(CUDA_LIB):$(CUDSS_LIB)" \
	  -l:libcudart.so.12 -l:libcudss.so.1 -o "$@"

$(BUILD_DIR)/bench-pangulu: pangulu/driver.cpp common/cuda_io.hpp $(COMMON) | $(BUILD_DIR)
	test -f "$(PANGULU_ROOT)/include/pangulu.h"
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -I"$(CUDA_ROOT)/include" -I"$(PANGULU_ROOT)/include" "$<" \
	  -L"$(CUDA_LIB)" -L"$(PANGULU_LIB)" -Wl,-rpath,"$(CUDA_LIB):$(PANGULU_LIB)" \
	  -l:libcudart.so.12 -lpangulu -ldl -o "$@"

clean:
	rm -f "$(BUILD_DIR)"/bench-pardiso "$(BUILD_DIR)"/bench-mumps "$(BUILD_DIR)"/bench-cudss "$(BUILD_DIR)"/bench-pangulu
