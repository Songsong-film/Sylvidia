#!/usr/bin/env python3
"""Compile the shared kernels to PTX with NVRTC. No GPU or CUDA SDK needed:

    pip install nvidia-cuda-nvrtc-cu11==11.8.89
    python3 scripts/gen_ptx.py            # rewrites src/kernels/SyKernels.ptx
    python3 scripts/gen_ptx.py --check    # verifies the committed PTX is current

11.8 is used on purpose: its PTX loads on every driver from release 520 on.
"""
import ctypes, glob, hashlib, pathlib, site, sys

root = pathlib.Path(__file__).resolve().parent.parent / "src" / "kernels"
source = "\n".join((root / f).read_text(encoding="utf-8").replace("\r\n", "\n") for f in ("SyShared.h", "SyKernels.h"))
digest = hashlib.sha256(source.encode()).hexdigest()
target = root / "SyKernels.ptx"

if "--check" in sys.argv:
    ok = target.exists() and target.read_text().startswith(f"// source {digest}")
    print("PTX is up to date" if ok else "PTX is stale: run scripts/gen_ptx.py")
    sys.exit(0 if ok else 1)

def find():
    for base in site.getsitepackages() + [site.getusersitepackages()] + sys.path:
        for pat in ("nvidia/cuda*/lib*/libnvrtc.so.*", "nvidia/cuda*/bin/nvrtc64_*.dll"):
            hits = [h for h in glob.glob(f"{base}/{pat}") if "builtins" not in h]
            if hits:
                return hits[0]
    sys.exit("NVRTC not found, see the usage note at the top of this file")

rtc = ctypes.CDLL(find())
prog = ctypes.c_void_p()
rtc.nvrtcCreateProgram(ctypes.byref(prog), source.encode(), b"sylvidia.cu", 0, None, None)
opts = [b"--gpu-architecture=compute_52", b"--use_fast_math", b"-std=c++14"]
err = rtc.nvrtcCompileProgram(prog, len(opts), (ctypes.c_char_p * len(opts))(*opts))
size = ctypes.c_size_t()
rtc.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
log = ctypes.create_string_buffer(size.value)
rtc.nvrtcGetProgramLog(prog, log)
if log.value.strip():
    print(log.value.decode())
if err:
    sys.exit("compilation failed")
rtc.nvrtcGetPTXSize(prog, ctypes.byref(size))
ptx = ctypes.create_string_buffer(size.value)
rtc.nvrtcGetPTX(prog, ptx)
target.write_text(f"// source {digest}\n{ptx.value.decode()}", newline="\n")
print(f"wrote {target} ({size.value} bytes)")
