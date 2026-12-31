// Device memory recycling, including queues the host has abandoned.
#include <cstdio>
#include <thread>

#include "gpu/Pool.h"

int main() {
    using Key = std::pair<int, int>;    // context, queue
    sy::Pool<Key, int> p;
    const Key now{1, 1}, old{1, 2}, busy{1, 3}, foreign{2, 1};
    const auto idle = std::chrono::milliseconds(200);
    auto mine = [&](const Key& k) { return k.first == 1; };
    int bad = 0, h = 0;
    auto need = [&](bool ok, const char* what) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", what); bad += !ok; };

    p.give(old, 64, 10); p.give(old, 32, 11); p.give(foreign, 64, 12); p.give(now, 64, 13);
    need(p.sweepIdle(now, mine, idle).empty(), "a queue used a moment ago keeps its blocks");
    std::this_thread::sleep_for(2 * idle);
    p.give(busy, 64, 14);
    need(p.sweepIdle(now, mine, idle).size() == 2, "both blocks of the abandoned queue are returned");
    need(!p.take(old, 64, h), "and are not handed out again");
    need(p.take(busy, 64, h) && h == 14, "a queue in use is left alone");
    need(p.take(foreign, 64, h) && h == 12, "another context is left alone");
    need(p.take(now, 64, h) && h == 13, "the current queue is left alone");
    p.give(now, 64, 13);
    size_t dead = 0;
    for (int i = 0; i < 13; i++) dead += p.sweep(now).size();
    need(dead == 1, "unused blocks of the current queue age out");
    return bad;
}
