// The worker threads, and that the thread's CUDA context survives the depth network.
#include <atomic>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "gpu/Backend.h"
#include "gpu/DynLib.h"

int main() {
    int bad = 0;
    auto need = [&](bool ok, const char* what) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", what); bad += !ok; };
    for (int round = 0; round < 2; round++) {
        bool once = true;
        for (int n : {0, 1, 2, 7, 1000}) {
            std::vector<std::atomic<int>> hit(n);
            sy::parallelFor(n, [&](int i) { hit[i]++; });
            for (auto& h : hit) once = once && h == 1;
        }
        need(once, "every index runs exactly once");
        std::vector<std::atomic<int>> row(1001);
        sy::parallelRows(1001, [&](int a, int b) { for (int y = a; y < b; y++) row[y]++; });
        bool rows = true;
        for (auto& r : row) rows = rows && r == 1;
        need(rows, "every row runs exactly once");
        std::atomic<int> total{0};
        sy::parallelFor(20, [&](int) { sy::parallelFor(50, [&](int) { total++; }); });
        need(total == 1000, "nested calls");
        for (int n : {1, 300}) {
            std::string got;
            try { sy::parallelFor(n, [&](int i) { if (i == n / 2) throw std::runtime_error("boom"); }); } catch (std::exception& e) { got = e.what(); }
            need(got == "boom", "an exception reaches the caller");
        }
        sy::stopWorkers();  // the second round checks that they start again
    }
#ifndef __APPLE__
#ifdef _WIN32
    void* lib = sy::libOpen("nvcuda.dll");
#else
    void* lib = sy::libOpen("libcuda.so.1");
#endif
    auto get = lib ? (int (*)(void**))sy::libSym(lib, "cuCtxGetCurrent") : nullptr;
    auto set = lib ? (int (*)(void*))sy::libSym(lib, "cuCtxSetCurrent") : nullptr;
    void *host = nullptr, *now = nullptr;
    if (get && set && !get(&host) && host) {
        { sy::CudaContextKeeper keep; set(nullptr); }
        need(!get(&now) && now == host, "the host's CUDA context is put back");
    } else std::printf("skip CUDA context, no driver\n");
#endif
    return bad;
}
