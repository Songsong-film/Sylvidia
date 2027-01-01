// Worker threads for everything that runs on the CPU. They stay alive between calls, because a
// render makes several short parallel calls and starting threads for each of them costs more
// than the work itself on machines with many cores.
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#include "Backend.h"
#include "DynLib.h"

namespace sy {
namespace {
struct Job {
    const std::function<void(int)>* body;
    int count;
    std::atomic<int> next{0};
    int helpers = 0;                    // the rest is guarded by Workers::m
    std::exception_ptr error;
    std::condition_variable idle;
};

struct Workers {
    std::mutex m;
    std::condition_variable wake;
    std::vector<Job*> jobs;             // innermost last
    std::vector<std::thread> threads;
    bool quit = false;

    // An exception must not leave a worker thread, that would end the host application.
    void work(Job& j) {
        for (int i; (i = j.next.fetch_add(1)) < j.count;) {
            try {
                (*j.body)(i);
            } catch (...) {
                j.next = j.count;
                std::lock_guard<std::mutex> l(m);
                if (!j.error) j.error = std::current_exception();
            }
        }
    }
    void loop() {
        std::unique_lock<std::mutex> l(m);
        for (;;) {
            wake.wait(l, [&] { return quit || !jobs.empty(); });
            if (quit) return;
            Job& j = *jobs.back();
            if (j.next >= j.count) { jobs.pop_back(); continue; } // all parts handed out
            j.helpers++;
            l.unlock();
            work(j);
            l.lock();
            if (--j.helpers == 0) j.idle.notify_all();
        }
    }
    void start() {                      // with m held
        if (!threads.empty() || quit) return;
        pinModule();
        try {
            for (unsigned i = 1; i < std::thread::hardware_concurrency(); i++) threads.emplace_back([this] { loop(); });
        } catch (std::exception&) {}    // fewer threads, or only the caller
    }
    void run(int n, const std::function<void(int)>& body) {
        Job j;
        j.body = &body; j.count = n;
        {
            std::lock_guard<std::mutex> l(m);
            start();
            jobs.push_back(&j);
        }
        wake.notify_all();
        work(j);
        std::unique_lock<std::mutex> l(m);
        jobs.erase(std::remove(jobs.begin(), jobs.end(), &j), jobs.end());
        j.idle.wait(l, [&] { return j.helpers == 0; });
        if (j.error) std::rethrow_exception(j.error);
    }
    void stop() {
        std::vector<std::thread> t;
        { std::lock_guard<std::mutex> l(m); quit = true; t.swap(threads); }
        wake.notify_all();
        for (auto& x : t) x.join();
        std::lock_guard<std::mutex> l(m);
        quit = false;
    }
    // A host that unmaps the plug-in without the unload action would pull the code from under
    // the sleeping threads, so keep it mapped until the process ends.
    static void pinModule() {
#ifdef _WIN32
        HMODULE h;
        static int here;
        GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN, (LPCWSTR)&here, &h);
#else
        Dl_info i;
        static int here;
        if (dladdr(&here, &i) && i.dli_fname) dlopen(i.dli_fname, RTLD_NOW | RTLD_NOLOAD | RTLD_NODELETE);
#endif
    }
};
Workers& workers() { static auto* w = new Workers; return *w; } // never destroyed, threads may outlive main()
} // namespace

void parallelFor(int count, const std::function<void(int)>& body) {
    if (count <= 1) { if (count == 1) body(0); return; }
    workers().run(count, body);
}
void parallelRows(int rows, const std::function<void(int, int)>& body) {
    const int block = 8;
    parallelFor((rows + block - 1) / block, [&](int i) { body(i * block, std::min(rows, (i + 1) * block)); });
}
void stopWorkers() { workers().stop(); }

} // namespace sy
