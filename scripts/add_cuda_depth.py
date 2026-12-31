#!/usr/bin/env python3
"""Optional: let the depth network run on CUDA as well.

Rendering always uses the GPU API chosen in Resolve (CUDA on NVIDIA). The depth
network runs through ONNX Runtime: DirectML on Windows, CoreML on the Mac, CPU on
Linux. This script adds ONNX Runtime's CUDA provider and NVIDIA's CUDA 12 / cuDNN 9
libraries (about 2 GB) to an installed bundle. The plug-in then tries CUDA first and
falls back to the others by itself.

    python3 add_cuda_depth.py "/usr/OFX/Plugins/Sylvidia.ofx.bundle"
"""
import hashlib, io, json, pathlib, sys, tarfile, urllib.request, zipfile

ORT = "1.23.2"
WHEELS = ["nvidia-cuda-runtime-cu12", "nvidia-cublas-cu12", "nvidia-cufft-cu12", "nvidia-curand-cu12", "nvidia-cudnn-cu12", "nvidia-nvjitlink-cu12"]
PINS = {"nvidia-cuda-runtime-cu12": "12.4.127", "nvidia-cublas-cu12": "12.4.5.8", "nvidia-cufft-cu12": "11.2.1.3", "nvidia-curand-cu12": "10.3.5.147",
        "nvidia-cudnn-cu12": "9.1.0.70", "nvidia-nvjitlink-cu12": "12.4.127"}

def fetch(url, sha=None):
    print("downloading", url.rsplit("/", 1)[-1], flush=True)
    data = urllib.request.urlopen(url).read()
    if sha and hashlib.sha256(data).hexdigest() != sha:
        sys.exit("checksum mismatch: " + url)
    return data

def main():
    if len(sys.argv) != 2 or sys.platform == "darwin":
        sys.exit(__doc__)
    win = sys.platform == "win32"
    res = pathlib.Path(sys.argv[1]) / "Contents" / "Resources" / "runtime" / ("win-x64" if win else "linux-x64")
    if not res.is_dir():
        sys.exit(f"{res} not found, is this the Sylvidia bundle?")
    base = f"https://github.com/microsoft/onnxruntime/releases/download/v{ORT}/onnxruntime-"
    if win:
        z = zipfile.ZipFile(io.BytesIO(fetch(f"{base}win-x64-gpu-{ORT}.zip")))
        for n in z.namelist():
            name = n.rsplit("/", 1)[-1]
            if name.endswith(".dll") and "tensorrt" not in name:
                (res / name).write_bytes(z.read(n))
    else:
        t = tarfile.open(fileobj=io.BytesIO(fetch(f"{base}linux-x64-gpu-{ORT}.tgz")))
        for m in t.getmembers():
            name = m.name.rsplit("/", 1)[-1]
            if m.isfile() and ".so" in name and "tensorrt" not in name:
                (res / ("libonnxruntime.so.1" if name.startswith("libonnxruntime.so") else name)).write_bytes(t.extractfile(m).read())
    tag = "win_amd64" if win else "x86_64"
    for w in WHEELS:
        info = json.loads(urllib.request.urlopen(f"https://pypi.org/pypi/{w}/{PINS[w]}/json").read())
        f = next(u for u in info["urls"] if u["filename"].endswith(".whl") and tag in u["filename"])
        z = zipfile.ZipFile(io.BytesIO(fetch(f["url"], f["digests"]["sha256"])))
        for n in z.namelist():
            name = n.rsplit("/", 1)[-1]
            if name.endswith(".dll") or ".so" in name:
                (res / name).write_bytes(z.read(n))
    print("done, the plug-in status line shows CUDA after the next analysis")

if __name__ == "__main__":
    main()
