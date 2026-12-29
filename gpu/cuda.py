"""Compile CUDA C at run time (NVRTC from the torch wheel) and launch kernels
on torch's current stream through the driver API, so no host compiler is
needed and launches can be captured in CUDA graphs.

Kernels are compiled with --fmad=false: no fused multiply-adds, so every
double expression rounds like the same expression in numpy.
"""

import ctypes
import os
from pathlib import Path

import torch

_TORCH_LIB = Path(torch.__file__).resolve().parent / "lib"
KERNEL_DIR = Path(__file__).resolve().parent


def _load(name, *dirs):
    for d in dirs:
        p = Path(d) / name
        if p.exists():
            return ctypes.CDLL(str(p))
    return ctypes.CDLL(name)


def _nvrtc_linux():
    """libnvrtc of the torch wheel (site-packages/nvidia/cuda_nvrtc/lib), else
    of the system; NVRTC_LIBRARY overrides with an explicit path."""
    dirs = [_TORCH_LIB, _TORCH_LIB.parents[1] / "nvidia" / "cuda_nvrtc" / "lib"]
    for d in dirs:
        for p in sorted(Path(d).glob("libnvrtc.so*")):
            if "builtins" not in p.name:
                try:
                    return ctypes.CDLL(str(p))
                except OSError:
                    pass
    for name in ("libnvrtc.so", "libnvrtc.so.12", "libnvrtc.so.13"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            pass
    raise OSError("NVRTC not found: pip install nvidia-cuda-nvrtc-cu12, or set NVRTC_LIBRARY to libnvrtc.so")


def _load_nvrtc():
    if os.environ.get("NVRTC_LIBRARY"):
        return ctypes.CDLL(os.environ["NVRTC_LIBRARY"])
    return _load("nvrtc64_120_0.dll", _TORCH_LIB) if os.name == "nt" else _nvrtc_linux()


class _Lazy:
    """A shared library loaded at its first use, so that machines without a GPU can import this module."""

    def __init__(self, loader):
        self._loader, self._lib = loader, None

    def __getattr__(self, name):
        if self._lib is None:
            self._lib = self._loader()
        return getattr(self._lib, name)


_nvrtc = _Lazy(_load_nvrtc)
_cuda = _Lazy(lambda: ctypes.CDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1"))


def _check_cu(code, what):
    if code != 0:
        msg = ctypes.c_char_p()
        _cuda.cuGetErrorString(code, ctypes.byref(msg))
        raise RuntimeError(f"{what}: CUDA error {code} {msg.value.decode() if msg.value else ''}")


def compile_module(source, name="kernels.cu", options=()):
    """Device code for source (compute capability of the current device):
    a cubin (sm_XY), which any driver of the same CUDA major version loads,
    or PTX (compute_XY) if NVRTC cannot build a cubin for this device; PTX
    needs a driver at least as new as NVRTC."""
    torch.cuda.init()
    major, minor = torch.cuda.get_device_capability()
    last = ""
    for arch, get_size, get in ((f"sm_{major}{minor}", "nvrtcGetCUBINSize", "nvrtcGetCUBIN"),
                                (f"compute_{major}{minor}", "nvrtcGetPTXSize", "nvrtcGetPTX")):
        prog = ctypes.c_void_p()
        if _nvrtc.nvrtcCreateProgram(ctypes.byref(prog), source.encode(), name.encode(), 0, None, None):
            raise RuntimeError("nvrtcCreateProgram failed")
        opts = [f"--gpu-architecture={arch}", "--fmad=false", "--std=c++17", *options]
        arr = (ctypes.c_char_p * len(opts))(*[o.encode() for o in opts])
        status = _nvrtc.nvrtcCompileProgram(prog, len(opts), arr)
        size = ctypes.c_size_t()
        _nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
        log = ctypes.create_string_buffer(size.value)
        _nvrtc.nvrtcGetProgramLog(prog, log)
        if status != 0:
            last = log.value.decode(errors="replace")
            _nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            continue
        getattr(_nvrtc, get_size)(prog, ctypes.byref(size))
        code = ctypes.create_string_buffer(size.value)
        getattr(_nvrtc, get)(prog, code)
        _nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        return code.raw
    raise RuntimeError(f"NVRTC failed for {name}:\n{last}")


class Module:
    """Kernels of one .cu file in this directory; module.kernel_name(grid, block, *args)."""

    def __init__(self, filename, options=()):
        source = (KERNEL_DIR / filename).read_text()
        image = compile_module(source, filename, options)
        torch.zeros(1, device="cuda")          # make torch's primary context current
        _check_cu(_cuda.cuInit(0), "cuInit")
        ctx = ctypes.c_void_p()
        _check_cu(_cuda.cuCtxGetCurrent(ctypes.byref(ctx)), "cuCtxGetCurrent")
        if not ctx.value:
            dev = ctypes.c_int()
            _check_cu(_cuda.cuDeviceGet(ctypes.byref(dev), torch.cuda.current_device()), "cuDeviceGet")
            _check_cu(_cuda.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev), "cuDevicePrimaryCtxRetain")
            _check_cu(_cuda.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
        self._module = ctypes.c_void_p()
        _check_cu(_cuda.cuModuleLoadData(ctypes.byref(self._module), image), f"cuModuleLoadData {filename}")
        self._functions = {}

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        if name not in self._functions:
            fn = ctypes.c_void_p()
            _check_cu(_cuda.cuModuleGetFunction(ctypes.byref(fn), self._module, name.encode()),
                      f"kernel {name}")
            self._functions[name] = Kernel(fn, name)
        return self._functions[name]


class Kernel:
    def __init__(self, fn, name):
        self.fn, self.name = fn, name

    def __call__(self, grid, block, *args, shared=0):
        """args: tensors (passed as device pointers, or None for a null pointer),
        Python ints (int32), floats (double), or ctypes values as they are."""
        values = []
        for a in args:
            if isinstance(a, torch.Tensor):
                if not a.is_cuda or not a.is_contiguous():
                    raise ValueError(f"{self.name}: tensor arguments must be contiguous CUDA tensors")
                values.append(ctypes.c_void_p(a.data_ptr()))
            elif a is None:
                values.append(ctypes.c_void_p(0))
            elif isinstance(a, bool):
                values.append(ctypes.c_int(int(a)))
            elif isinstance(a, int):
                values.append(ctypes.c_int(a))
            elif isinstance(a, float):
                values.append(ctypes.c_double(a))
            else:
                values.append(a)
        params = (ctypes.c_void_p * len(values))(*[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p)
                                                   for v in values])
        grid = tuple(grid) + (1,) * (3 - len(tuple(grid))) if not isinstance(grid, int) else (grid, 1, 1)
        block = tuple(block) + (1,) * (3 - len(tuple(block))) if not isinstance(block, int) else (block, 1, 1)
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        _check_cu(_cuda.cuLaunchKernel(self.fn, *[ctypes.c_uint(g) for g in grid],
                                       *[ctypes.c_uint(b) for b in block], ctypes.c_uint(shared),
                                       stream, params, None), f"launch {self.name}")


def blocks(n, threads=128):
    return (max(1, (n + threads - 1) // threads),)
