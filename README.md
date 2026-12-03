# Direct Solvers Auto Benchmark

四个独立的稀疏直接解法器调用程序。Linux x86-64，CPU 测试在单节点运行，GPU 测试在单张 NVIDIA 卡上运行。仓库按解法器组织，构建时分别链接用户安装的 SDK。

| 目录 | 固定测试配置 |
| --- | --- |
| [mumps](mumps/) | MUMPS 5.9.2，使用 CPU 亲和性范围内的所有物理核，每核一个 Open MPI 进程，每进程一个线程，链接顺序 BLAS，METIS 重排 |
| [pardiso](pardiso/) | Intel oneMKL 2026.2.2 PARDISO，一个多线程进程，使用所有可用物理核，METIS 重排（`iparm[1]=2`） |
| [cudss](cudss/) | cuDSS 1.0.0，ND 重排，GNU 线程层使用 8 线程。LU 使用 matching，对称或 Hermitian 模式使用共同的行列置换 |
| [pangulu](pangulu/) | PanguLU 26.48 CUDA 12.9 Store 正式包，ND 重排，L1 重排级别，L0 重用级别。链接和运行均使用正式公开 C API |

默认采用 FP64 LU。可显式选择 Cholesky 或 LDLT。对称策略先检查原矩阵的数值对称性或 Hermitian 性质，正定性由求解器判定。MUMPS 的复杂对称模式使用转置，MUMPS Cholesky 策略用于实数矩阵。PARDISO 此构建使用 LP64 整数接口。

## 构建

需要 GNU Make、GCC/G++、Python 3.9+、Linux 的 `taskset`，MUMPS 还需要 Open MPI、GFortran 和 METIS。GPU 两项需要 CUDA 12.x Toolkit（推荐 12.9）及 NVIDIA 驱动。使用官方安装包，Linux wheel 的库文件也可用 `unzip` 解包至部署目录。

- [MUMPS 源码](https://www.mumps-solver.org/index.php?page=dwnld)
- [Intel oneMKL 发行说明](https://www.intel.com/content/www/us/en/developer/articles/release-notes/onemkl/2026.html) · [Intel 发布的 2026.2.2 Linux wheel](https://pypi.org/project/mkl/2026.2.2/)
- [NVIDIA cuDSS 历史版本](https://developer.nvidia.com/cudss-archive) · [NVIDIA cuDSS 1.0 Linux CUDA 12 wheel](https://pypi.org/project/nvidia-cudss-cu12/1.0.0.35/)
- [PanguLU Store](https://store.solved-tech.com/#product-pangulu)

令 `MKL_LIB` 指向 Intel 2026.2.2 Linux wheel 的库目录，类似 `mkl-2026.2.2.data/data/lib`。PARDISO 核对这一发行包的二进制 SHA-256，oneMKL 自报的运行时系列为 2026.2。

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

GPU 两项可以独立构建。cuDSS wheel 的 `CUDSS_ROOT` 指向 wheel 中的 `nvidia/cu12`，其库目录应包含 `libcudss.so.1` 和线程层。cuDSS 还需要 CUDA 12 的 cuBLAS、NVRTC 与 NVRTC builtins。

```bash
export CUDA_ROOT=/usr/local/cuda-12.9
export CUDSS_ROOT=/opt/cudss
export PANGULU_ROOT=/opt/pangulu-26.48-CUDA-12.9-x86_64-glibc2.27
make cudss CUDA_ROOT="$CUDA_ROOT" CUDSS_ROOT="$CUDSS_ROOT"
make pangulu CUDA_ROOT="$CUDA_ROOT" PANGULU_ROOT="$PANGULU_ROOT"
export LD_LIBRARY_PATH="$PANGULU_ROOT/lib:$CUDSS_ROOT/lib:$CUDA_ROOT/lib64:${LD_LIBRARY_PATH:-}"
export CUDSS_THREADING_LIBRARY="$CUDSS_ROOT/lib/libcudss_mtlayer_gomp.so.1"
```

PanguLU 运行环境需要对当前 GPU 生效的正式授权，并通过 `CUDA_VISIBLE_DEVICES` 仅暴露该卡。默认读取该正式构建的完整 SHA-256；可用实际加载的 Core 摘要对照结果中的 `runtime.core_sha256`。

## 使用

```bash
./benchmark.py pardiso --matrix A.mtx --output pardiso.json
./benchmark.py mumps --matrix A.petsc --rhs b.mtx --method ldlt --output mumps.json
./benchmark.py cudss --matrix A.mtx --rhs b.petsc --output cudss.json
CUDA_VISIBLE_DEVICES=0 ./benchmark.py pangulu --matrix A.petsc --method cholesky --output pangulu.json
```

- `--matrix` 接受 Matrix Market coordinate 或标准 PETSc binary AIJ（32/64 位磁盘索引，FP64 或 complex128）。
- `--rhs` 接受 Matrix Market coordinate/array 单列或标准 PETSc 单个 Vec，格式可以与矩阵不同。省略时由原矩阵计算 (b=A\mathbf{1})，实数和复数矩阵均用全 1 向量。对复数矩阵也可提供实数 RHS。
- 每次调用只测一个分解策略并输出一个 JSON 文件。若后台要测多个策略，分别给出 `--method` 和 `--output`。默认单次求解进程限时 300 秒，可用 `--timeout` 修改。
- CPU 使用当前 Linux affinity/cpuset 内所有可用物理核，对每核使用一个可见硬件线程。调度器可通过分配 CPU 亲和性选择测试规模。MUMPS 的 MPI 进程均运行在本机，并各自绑定一个核。

## JSON 合同

- `strategy` 是分解方法和精度，`configuration` 记录调用器显式设置的参数。
- `phases_seconds` 的 `analysis`、`factorization`、`solve` 为三阶段秒数。GPU 同步计时，MUMPS 取各 MPI rank 的阶段墙钟时间最大值。文件 I/O、输入适配、显式设备上传和独立残差检查在计时区间之外。若求解完成，`total_seconds` 为三阶段之和。
- `memory` 为字节。PARDISO 使用 Linux 进程 RSS 高水位。MUMPS 以 20 ms 间隔采样同一时刻所有 MPI 进程的 RSS 之和（共享页可能重复计入）。GPU 以 20 ms 间隔采样 NVML 中本进程的 framebuffer 使用量。无采样时峰值为 `null`。
- `residual.relative_l2` 为原方程独立计算的 (\lVert Ax-b\rVert_2/\lVert b\rVert_2)，阈值为 `1e-8`。零 RHS 时相对残差为 `null`，状态为 `zero_rhs`。输出保留原矩阵文件 SHA-256、原 RHS 文件 SHA-256（提供时）和求解实际采用的规范 PETSc Vec SHA-256。
- `status` 为 `ok`、`zero_rhs`、`residual_failed`、`not_applicable`、`timeout`、`allocation_failed`、`license_error` 或 `failed`。失败仍原子写入 JSON，并保留已有阶段与错误位置。退出码 `0` 表示通过或零 RHS，`3` 表示不适用，`2` 表示其他失败。

本仓库的调用代码采用 MIT 许可证。MUMPS、oneMKL、cuDSS、CUDA 和 PanguLU 分别使用各自的许可证。
