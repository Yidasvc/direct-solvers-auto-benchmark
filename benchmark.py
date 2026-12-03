#!/usr/bin/env python3
"""Run one direct-solver strategy and atomically write a benchmark JSON record."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parent
PHASES = ("analysis", "factorization", "solve")
CPU = {"mumps", "pardiso"}
GPU = {"pangulu", "cudss"}
VERSIONS = dict(mumps="5.9.2", pardiso="2026.2.2", cudss="1.0.0", pangulu="26.48")
PANGULU_CORES = {"df8bcd1008626c7ef4a1b57654d2c4da23ca9b17ecb6f4ad6ea67f09610494ff"}
MKL_RUNTIME = {
    "libmkl_rt.so.3": "d64d2da6303fb79f3332903ad37148c13f1c64b1f118010cdbaac06e8e680151",
    "libmkl_core.so.3": "2b7ed4833447281eec1edee574115f663169dec03d38c7cd2ed8fe2db8c0861e",
    "libmkl_gnu_thread.so.3": "233d85e7a8fd2b780929e9b6e97fc5cc6df754e854428cb5308a1aae10ae3091",
    "libmkl_intel_lp64.so.3": "eb5a6748ec4e85dc07bd4dbf860af21e86f26647dbba837a94338a8289bf1faa",
}


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 2**20), b""):
            value.update(block)
    return value.hexdigest()


def fingerprint(path):
    if path is None:
        return None
    def identity(st):
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns
    before = identity(path.stat())
    sha = digest(path)
    if identity(path.stat()) != before:
        raise ValueError("input changed while computing SHA-256")
    return sha, before


def check_identity(path, observed):
    if path is not None:
        st = path.stat()
        check = st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns
        if check != observed[1]:
            raise ValueError("input changed during measurement")


def cpu_set():
    """One visible logical CPU per distinct physical core, including multi-die hosts."""
    cpus = sorted(os.sched_getaffinity(0))
    physical = {}
    for cpu in cpus:
        paths = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            key = (paths / "thread_siblings_list").read_text().strip()
        except OSError:
            key = f"cpu{cpu}"
        physical.setdefault(key, cpu)
    return list(physical.values())


def process_rss(pid):
    total, pending, visited = 0, [pid], set()
    while pending:
        ident = pending.pop()
        if ident in visited:
            continue
        visited.add(ident)
        proc = Path(f"/proc/{ident}")
        try:
            for line in (proc / "status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    total += int(line.split()[1]) * 1024
                    break
            for childfile in (proc / "task").glob("*/children"):
                try:
                    pending.extend(map(int, childfile.read_text().split()))
                except FileNotFoundError:
                    pass
        except (OSError, ValueError):
            pass
    return total


class Sampler:
    def __init__(self, gpu):
        self.gpu = gpu
        self.peak = None
        self.count = 0
        self.pid = None
        self.process = None
        self.thread = None

    def update(self, value):
        self.peak = value if self.peak is None else max(self.peak, value)
        self.count += 1

    def __enter__(self):
        if self.gpu and shutil.which("nvidia-smi"):
            self.process = subprocess.Popen(
                ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits", "--loop-ms=20"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            )
            self.thread = threading.Thread(target=self.read_gpu,daemon=True)
            self.thread.start()
        return self

    def read_gpu(self):
        for line in self.process.stdout:
            fields = line.strip().split(",")
            if len(fields) == 2:
                pid, memory = (s.strip() for s in fields)
                if pid.isdecimal() and memory.isdecimal() and int(pid) == self.pid:
                    self.update(int(memory) * 2**20)

    def __exit__(self, *args):
        if self.process is not None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.thread.join(timeout=2)
            self.process.stdout.close()


def terminate_group(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=4)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def invoke(cmd, env, gpu, timeout, directory):
    with (directory/"stdout").open("w+b") as stdout, (directory/"stderr").open("w+b") as stderr, Sampler(gpu) as sampler:
        deadline = time.monotonic() + timeout
        process = subprocess.Popen(cmd, stdout=stdout, stderr=stderr, env=env, start_new_session=True)
        sampler.pid = process.pid
        timed_out = False
        try:
            while process.poll() is None:
                if not gpu:
                    n = process_rss(process.pid)
                    if n:
                        sampler.update(n)
                if time.monotonic() >= deadline:
                    timed_out = True
                    terminate_group(process)
                    break
                time.sleep(.02)
        finally:
            if process.poll() is None:
                terminate_group(process)
        stdout.seek(0)
        events = []
        for line in stdout:
            if line.startswith(b"@bench "):
                events.append(json.loads(line[7:].decode("utf-8", errors="replace")))
        stderr.seek(0, os.SEEK_END)
        stderr.seek(max(0, stderr.tell()-2048))
        diagnostic = stderr.read().decode(errors="replace").strip()
    return events, process.returncode, timed_out, sampler, diagnostic


def stage_configuration(args, rhs_receipt):
    env = os.environ.copy()
    cpus = cpu_set() if args.solver in CPU else []
    env.update(OMP_NUM_THREADS=str(1 if args.solver == "mumps" else len(cpus) or 8), OMP_DYNAMIC="FALSE")
    binary = args.build_dir / ("bench-" + args.solver)
    command = [str(binary), str(args.matrix), str(args.rhs) if args.rhs else "-", args.method,
               str(len(cpus) or 8), str(rhs_receipt), "-"]
    if args.solver in CPU:
        command = ["taskset","-c",",".join(map(str,cpus)),*command]
    if args.solver == "mumps":
        env.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MKL_DYNAMIC="FALSE",
                   BLIS_NUM_THREADS="1", GOTO_NUM_THREADS="1", BENCH_CPU_IDS=",".join(map(str,cpus)))
        command = [args.mpirun,"--bind-to","none","-np",str(len(cpus)),*command[3:]]
        if int(env.get("SLURM_JOB_NUM_NODES",env.get("SLURM_NNODES","1"))) != 1:
            raise ValueError("MUMPS benchmark requires a single Slurm node")
    elif args.solver == "pardiso":
        env.update(MKL_NUM_THREADS=str(len(cpus)), MKL_DYNAMIC="FALSE", MKL_THREADING_LAYER="GNU",
                   MKL_INTERFACE_LAYER="LP64", OMP_PROC_BIND="spread", OMP_PLACES="cores")
        command[-1] = args.mkl_library
    return command, env


def build_result(args):
    result = dict(schema="direct-solvers-auto-benchmark.v1", solver=args.solver, version=VERSIONS[args.solver],
                  strategy=dict(factorization=args.method, precision="FP64"), configuration={},
                  phases_seconds=dict.fromkeys(PHASES), phase_codes={}, total_seconds=None,
                  memory=dict(kind="gpu" if args.solver in GPU else "cpu", peak_bytes=None, samples=0,
                              metric="nvml_process_framebuffer" if args.solver in GPU else "sampled_process_tree_rss",
                              interval_ms=20),
                  residual=None, matrix=dict(name=args.matrix.name), rhs=dict(source="file" if args.rhs else "A_times_1"),
                  status="failed", exit_code=None)
    try:
        matrix_pin, rhs_pin = fingerprint(args.matrix), fingerprint(args.rhs)
        result["matrix"]["sha256"] = matrix_pin[0]
        if rhs_pin:
            result["rhs"]["file_sha256"] = rhs_pin[0]
        with tempfile.TemporaryDirectory(prefix="direct-solvers-") as tmp:
            directory = Path(tmp)
            receipt = directory/"rhs.petsc"
            cmd,env = stage_configuration(args,receipt)
            events, exit_code, timed_out, sampler, diagnostic = invoke(cmd,env,args.solver in GPU,args.timeout,directory)
            if receipt.is_file():
                result["rhs"]["canonical_petsc_vec_sha256"] = digest(receipt)
        result["exit_code"] = exit_code
        result["memory"].update(peak_bytes=sampler.peak,samples=sampler.count)
        check_identity(args.matrix,matrix_pin)
        check_identity(args.rhs,rhs_pin)
        phase_name = "setup"
        for entry in events:
            name = entry["event"]
            fields = {k:v for k,v in entry.items() if k != "event"}
            if name == "input":
                result["matrix"].update(fields)
                phase_name = "setup"
            elif name == "runtime":
                if result["version"] != fields["version"]:
                    raise ValueError("runtime version does not match the strategy")
                if args.solver == "pangulu":
                    core = digest(Path(fields.pop("library_path")))
                    fields["core_sha256"] = core
                    if core not in PANGULU_CORES:
                        raise ValueError("the loaded PanguLU Core is not the pinned 26.48 CUDA 12.9 Store build")
                if args.solver == "pardiso":
                    runtime = Path(fields.pop("library_path")).resolve()
                    library_pins = {name: digest(runtime if name == "libmkl_rt.so.3" else runtime.with_name(name))
                                    for name in MKL_RUNTIME}
                    if library_pins != MKL_RUNTIME:
                        raise ValueError("the oneMKL runtime differs from the pinned 2026.2.2 Linux wheel")
                    fields["library_sha256"] = library_pins
                result["runtime"] = fields
            elif name == "config":
                result["configuration"] = fields
            elif name == "phase_begin":
                phase_name = fields["phase"]
            elif name == "phase":
                result["phases_seconds"][fields["phase"]] = fields["seconds"]
                result["phase_codes"][fields["phase"]] = fields["code"]
            elif name == "residual":
                result["residual"] = fields
            elif name == "memory" and args.solver == "pardiso":
                result["memory"].update(peak_bytes=fields["peak_bytes"], samples=None,
                                        interval_ms=None, metric="process_peak_rss")
            elif name == "failure":
                result.update(status=fields["status"],error=fields["message"])
        if timed_out:
            result.update(status="timeout",error=f"process exceeded {args.timeout:g} seconds",failure_phase=phase_name)
        elif exit_code == 0:
            solve_metrics = result["residual"]
            timings = result["phases_seconds"].values()
            if not solve_metrics or any(t is None or not math.isfinite(t) or t < 0 for t in timings):
                raise ValueError("backend completed without all timings or residual information")
            if "runtime" not in result or not result["configuration"] or "canonical_petsc_vec_sha256" not in result["rhs"]:
                raise ValueError("backend completed without version, configuration or RHS evidence")
            result["total_seconds"] = sum(timings)
            residual = solve_metrics["relative_l2"]
            result["status"] = ("zero_rhs" if solve_metrics["zero_rhs"] else
                                "ok" if residual is not None and 0 <= residual <= 1e-8 else "residual_failed")
        else:
            result.setdefault("error",diagnostic or "backend exited unsuccessfully")
            result["failure_phase"] = phase_name
    except (OSError, ValueError, KeyError) as ex:
        result.update(status="failed",error=str(ex))
    return result


def atomic_json(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent,prefix=f".{path.name}.")
    temp = Path(name)
    try:
        with os.fdopen(fd,"w") as out:
            json.dump(result,out,ensure_ascii=False,allow_nan=False,indent=2)
            out.write("\n")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver",choices=sorted(CPU|GPU))
    parser.add_argument("--matrix",required=True,type=Path)
    parser.add_argument("--rhs",type=Path)
    parser.add_argument("--method",choices=("lu","ldlt","cholesky"),default="lu")
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--build-dir",type=Path,default=ROOT/"build")
    parser.add_argument("--timeout",type=float,default=300)
    parser.add_argument("--mpirun",default="mpirun")
    parser.add_argument("--mkl-library",default=os.environ.get("MKL_RT","libmkl_rt.so.3"))
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")
    args.build_dir = args.build_dir.resolve()
    args.matrix = args.matrix.resolve()
    if args.rhs is not None:
        args.rhs = args.rhs.resolve()
    # Avoid replacing either input through an accidental output path collision.
    for path in (args.matrix,args.rhs):
        if path is not None and args.output.resolve() == path.resolve():
            parser.error("--output must differ from the matrix and RHS")
    result = build_result(args)
    atomic_json(args.output,result)
    return 0 if result["status"] in {"ok","zero_rhs"} else 3 if result["status"] == "not_applicable" else 2


if __name__ == "__main__":
    raise SystemExit(main())
