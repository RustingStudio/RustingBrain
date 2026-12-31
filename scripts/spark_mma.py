"""Compare dense SM120 E4M3 instructions on CUDA 13.1 (Windows, GPU 0).

Runs a register-only throughput probe with 8 independent accumulators per
thread. A and B have only ones. The block scales encode exactly 1 (UE8M0).
This measures tensor instructions, not training or a cuBLAS kernel.
"""

import ctypes as c
import os
from pathlib import Path
from statistics import median

P = c.c_void_p
SOURCE = r"""
extern "C" __global__ void issue(float *dst, unsigned a) {
    // Different initial values prevent the compiler merging identical chains.
    float x[8][4];
    #pragma unroll
    for(int j = 0; j < 8; ++j)
        for(int k = 0; k < 4; ++k)
            x[j][k] = (float)j;
    for(int i = 0; i < 256; ++i) {
        #pragma unroll
        for(int j = 0; j < 8; ++j) {
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.FORM "
                "{%0,%1,%2,%3}, {%4,%4,%4,%4}, {%4,%4}, {%0,%1,%2,%3}SCALES;"
                : "+f"(x[j][0]), "+f"(x[j][1]), "+f"(x[j][2]), "+f"(x[j][3])
                : "r"(a)PARAM);
        }
    }
    float total = 0;
    for(int j = 0; j < 8; ++j)
        for(int k = 0; k < 4; ++k)
            total += x[j][k];
    dst[blockIdx.x * blockDim.x + threadIdx.x] = total;
}
"""


def check(code):
    if code:
        raise RuntimeError(f"CUDA status {code}")


def compile_kernel(nv, block_scaled):
    form = "f32.e4m3.e4m3.f32"
    scales = params = ""
    if block_scaled:
        form = "kind::mxf8f6f4.block_scale.scale_vec::1X." + form + ".ue8m0"
        scales = ",%5,{%6,%6},%5,{%6,%6}"
        params = ', "r"(0x7f7f7f7fu), "h"((unsigned short)0)'
    source = SOURCE.replace("FORM", form).replace("SCALES", scales).replace("PARAM", params)
    prog = P()
    check(nv.nvrtcCreateProgram(c.byref(prog), source.encode(), b"issue.cu", 0, None, None))
    options = (c.c_char_p * 1)(b"--gpu-architecture=sm_120a")
    size = c.c_size_t()
    if nv.nvrtcCompileProgram(prog, len(options), options):
        check(nv.nvrtcGetProgramLogSize(prog, c.byref(size)))
        log = c.create_string_buffer(size.value)
        check(nv.nvrtcGetProgramLog(prog, log))
        raise RuntimeError(log.value.decode())
    check(nv.nvrtcGetCUBINSize(prog, c.byref(size)))
    data = c.create_string_buffer(size.value)
    check(nv.nvrtcGetCUBIN(prog, data))
    check(nv.nvrtcDestroyProgram(c.byref(prog)))
    return data


def main():
    nv = c.WinDLL("nvrtc64_130_0.dll")
    cu = c.WinDLL("nvcuda.dll")
    check(cu.cuInit(0))
    context = P()
    check(cu.cuDevicePrimaryCtxRetain(c.byref(context), 0))
    check(cu.cuCtxSetCurrent(context))
    blocks, threads = 1152, 256
    ops = blocks * (threads // 32) * 256 * 8 * 2 * 16 * 8 * 32
    dst, one = P(), c.c_uint(0x38383838)
    host = (c.c_float * (blocks * threads))()
    check(cu.cuMemAlloc_v2(c.byref(dst), c.c_size_t(c.sizeof(host))))
    args = (P * 2)(c.addressof(dst), c.addressof(one))
    start, end = P(), P()
    for event in (start, end):
        check(cu.cuEventCreate(c.byref(event), 0))
    kernels, times = {}, {}
    for scaled in (False, True):
        module, fn = P(), P()
        check(cu.cuModuleLoadData(c.byref(module), compile_kernel(nv, scaled)))
        check(cu.cuModuleGetFunction(c.byref(fn), module, b"issue"))
        kernels[scaled] = (module, fn)
        times[scaled] = []
    expected = 256 * 8 * 4 * 32 + 4 * sum(range(8))
    for trial in range(8):
        for scaled in (bool(trial % 2), not bool(trial % 2)):
            fn = kernels[scaled][1]
            check(cu.cuMemsetD32_v2(dst, 0, c.c_size_t(len(host))))
            check(cu.cuEventRecord(start, None))
            for _ in range(32):
                check(cu.cuLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, 0, None, args, None))
            check(cu.cuEventRecord(end, None))
            check(cu.cuEventSynchronize(end))
            ms = c.c_float()
            check(cu.cuEventElapsedTime(c.byref(ms), start, end))
            check(cu.cuMemcpyDtoH_v2(host, dst, c.c_size_t(c.sizeof(host))))
            if any(x != expected for x in host):
                raise ValueError(f"unexpected tensor result, first value {host[0]}")
            if trial:
                times[scaled].append(ms.value / 32)
    for scaled, samples in times.items():
        t = median(samples)
        print(f"block_scaled={scaled} operations={ops} ms={t:.6f} TFLOPS={ops/t/1e9:.3f}")
        check(cu.cuModuleUnload(kernels[scaled][0]))
    check(cu.cuMemFree_v2(dst))
    for event in (start, end):
        check(cu.cuEventDestroy_v2(event))
    check(cu.cuDevicePrimaryCtxRelease_v2(0))


if __name__ == "__main__":
    folder = next(Path(d) for d in os.get_exec_path() if (Path(d) / "nvrtc64_130_0.dll").is_file())
    with os.add_dll_directory(str(folder.resolve())):
        main()
