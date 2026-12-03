# Direct Solvers Auto Benchmark

Four independent sparse direct-solver drivers for Linux x86-64. CPU runs use a
single node, and GPU runs use a single NVIDIA GPU. Each driver links against
the corresponding installed solver SDK.

| Driver | Benchmark configuration |
| --- | --- |
| [MUMPS](mumps/) | MUMPS 5.9.2. One Open MPI process per physical core available to the job, one thread per process, sequential BLAS, and METIS ordering. |
| [PARDISO](pardiso/) | Intel oneMKL 2026.2.2 PARDISO. One multithreaded process using all available physical cores, with METIS ordering (`iparm[1]=2`). |
| [cuDSS](cudss/) | cuDSS 1.0.0. Nested-dissection ordering with eight threads and the GNU threading layer. LU enables matching. Symmetric and Hermitian modes use a common row and column permutation. |
| [PanguLU](pangulu/) | PanguLU 26.48 CUDA 12.9 Store release. Nested-dissection ordering, L1 reordering, and L0 reuse. The driver uses the public C API. |

FP64 LU is the default. Use `--method` to select Cholesky or LDLT. The driver
checks the symmetry required by the selected method, and the solver determines
positive definiteness. Complex MUMPS symmetric mode uses transpose symmetry.
The MUMPS Cholesky strategy supports real inputs. PARDISO uses its LP64
integer interface.

## Build

Install GNU Make, GCC/G++, Python 3.9 or newer, and Linux `taskset`. MUMPS
also needs Open MPI, GFortran, and METIS. The GPU drivers need the CUDA 12.x
Toolkit (12.9 recommended) and a compatible NVIDIA driver. Install the
official packages or extract the Linux wheels into a deployment directory.

- [MUMPS source releases](https://www.mumps-solver.org/index.php?page=dwnld)
- [Intel oneMKL release notes](https://www.intel.com/content/www/us/en/developer/articles/release-notes/onemkl/2026.html) and [Intel oneMKL 2026.2.2 Linux wheel](https://pypi.org/project/mkl/2026.2.2/)
- [NVIDIA cuDSS release archive](https://developer.nvidia.com/cudss-archive) and [cuDSS 1.0 Linux wheel for CUDA 12](https://pypi.org/project/nvidia-cudss-cu12/1.0.0.35/)
- [PanguLU Store](https://store.solved-tech.com/#product-pangulu)

Set `MKL_LIB` to the library directory from Intel's 2026.2.2 Linux wheel,
such as `mkl-2026.2.2.data/data/lib`. PARDISO verifies the SHA-256 digests
of these binaries. The oneMKL runtime version string identifies the 2026.2
release family.

```bash
export MPI_ROOT=/opt/openmpi
export METIS_ROOT=/opt/metis
export MKL_LIB=/opt/mkl/lib
export PATH="$MPI_ROOT/bin:$PATH"
export LD_LIBRARY_PATH="$MKL_LIB:$METIS_ROOT/lib:$MPI_ROOT/lib:${LD_LIBRARY_PATH:-}"

make pardiso
mumps/build-upstream.sh /path/to/MUMPS_5.9.2.tar.gz /path/to/vendor-build
make mumps MUMPS_ROOT=/path/to/vendor-build/MUMPS_5.9.2 \
  METIS_LIB="$METIS_ROOT/lib/libmetis.so" MKL_LIB="$MKL_LIB"
```

Build the GPU drivers independently. For cuDSS installed from a wheel, set
`CUDSS_ROOT` to the extracted `nvidia/cu12` directory. Its library directory
must contain `libcudss.so.1` and the threading layer. cuDSS also requires
the CUDA 12 versions of cuBLAS, NVRTC, and NVRTC builtins.

```bash
export CUDA_ROOT=/usr/local/cuda-12.9
export CUDSS_ROOT=/opt/cudss
export PANGULU_ROOT=/opt/pangulu-26.48-CUDA-12.9-x86_64-glibc2.27
make cudss CUDA_ROOT="$CUDA_ROOT" CUDSS_ROOT="$CUDSS_ROOT"
make pangulu CUDA_ROOT="$CUDA_ROOT" PANGULU_ROOT="$PANGULU_ROOT"
export LD_LIBRARY_PATH="$PANGULU_ROOT/lib:$CUDSS_ROOT/lib:$CUDA_ROOT/lib64:${LD_LIBRARY_PATH:-}"
export CUDSS_THREADING_LIBRARY="$CUDSS_ROOT/lib/libcudss_mtlayer_gomp.so.1"
```

PanguLU needs a valid license for the target GPU. Use `CUDA_VISIBLE_DEVICES`
to expose that GPU alone. The driver verifies the Store release Core against
a pinned digest and reports the loaded Core's digest in `runtime.core_sha256`.

## Run

```bash
./benchmark.py pardiso --matrix A.mtx --output pardiso.json
./benchmark.py mumps --matrix A.petsc --rhs b.mtx --method ldlt --output mumps.json
./benchmark.py cudss --matrix A.mtx --rhs b.petsc --output cudss.json
CUDA_VISIBLE_DEVICES=0 ./benchmark.py pangulu --matrix A.petsc --method cholesky --output pangulu.json
```

- `--matrix` accepts Matrix Market coordinate matrices and standard PETSc
  binary AIJ matrices with 32- or 64-bit indices and FP64 or complex128 values.
- `--rhs` accepts a one-column Matrix Market coordinate or array file, or a
  single PETSc Vec. The matrix and RHS may use different file formats. Omit
  `--rhs` to compute `b = A * ones` with the original matrix. The all-ones
  vector applies to both real and complex matrices. A complex matrix also
  accepts a real RHS.
- Each invocation runs one strategy and writes one JSON file. Use a separate
  invocation and output path for each method. The solver process has a
  300-second time limit by default. Set `--timeout` to change it.
- CPU drivers use one visible hardware thread per physical core in the
  current Linux affinity mask or cpuset. The scheduler can control the test
  size through CPU affinity. MUMPS runs on one node and pins each MPI process
  to one core.

## JSON output

- `strategy` gives the factorization method and precision. `configuration`
  lists the parameters explicitly set by the driver.
- `phases_seconds` reports analysis, numeric factorization, and solve time.
  GPU timings synchronize the device. MUMPS reports each phase's maximum
  wall-clock time across ranks. The timings exclude file I/O, input
  adaptation, explicit device uploads, and the independent residual check.
  `total_seconds` sums the three phases when the solve completes.
- `memory` reports bytes. PARDISO uses the Linux process RSS high-water mark.
  MUMPS samples aggregate MPI process RSS every 20 ms, which can count shared
  pages more than once. GPU runs sample the process's framebuffer usage
  through NVML every 20 ms. Missing peak measurements appear as `null`.
- `residual.relative_l2` is the independently computed ratio
  `||A*x - b||_2 / ||b||_2` for the original equation. The acceptance threshold
  is `1e-8`. A zero RHS gives status `zero_rhs` and relative residual `null`.
  The output records SHA-256 digests for the original matrix file, the
  supplied RHS file when present, and the canonical PETSc Vec used by the solver.
- `status` is one of `ok`, `zero_rhs`, `residual_failed`, `not_applicable`,
  `timeout`, `allocation_failed`, `license_error`, or `failed`. The driver
  writes the JSON atomically even on failure, retaining available phase data
  and the failure location. Exit code `0` means accepted or zero RHS,
  `3` means inapplicable, and `2` means another failure.

The benchmark drivers use the MIT License. MUMPS, oneMKL, cuDSS, CUDA, and
PanguLU are subject to their respective licenses.
