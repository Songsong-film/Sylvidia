#pragma once
#include <chrono>
#include <list>
#include <map>
#include <mutex>
#include <vector>

namespace sy {
// Recycles device allocations between renders on the same queue. Work on one
// queue runs in order, so handing a block back before the GPU is done is safe.
template <class Key, class Handle>
class Pool {
    using Clock = std::chrono::steady_clock;
    struct Item { size_t bytes; Handle h; int age; };
    struct Queue { std::list<Item> items; Clock::time_point used = Clock::now(); };
    std::mutex m_;
    std::map<Key, Queue> free_;
public:
    bool take(const Key& k, size_t bytes, Handle& h) {
        std::lock_guard<std::mutex> l(m_);
        auto& f = free_[k].items;
        for (auto it = f.begin(); it != f.end(); ++it)
            if (it->bytes == bytes) { h = it->h; f.erase(it); return true; }
        return false;
    }
    void give(const Key& k, size_t bytes, Handle h) {
        std::lock_guard<std::mutex> l(m_);
        auto& q = free_[k];
        q.items.push_front({bytes, h, 0});
        q.used = Clock::now();
    }
    // Called once per render: returns blocks of this queue that nobody asked for lately.
    std::vector<Handle> sweep(const Key& k) {
        std::lock_guard<std::mutex> l(m_);
        std::vector<Handle> dead;
        auto& q = free_[k];
        q.used = Clock::now();
        for (auto it = q.items.begin(); it != q.items.end();)
            if (++it->age > 12) { dead.push_back(it->h); it = q.items.erase(it); } else ++it;
        return dead;
    }
    // Returns everything held for other queues that the host stopped using. reachable(key)
    // says whether the caller may free that queue's blocks from here.
    template <class F>
    std::vector<Handle> sweepIdle(const Key& k, F reachable, std::chrono::milliseconds idle = std::chrono::seconds(10)) {
        std::lock_guard<std::mutex> l(m_);
        std::vector<Handle> dead;
        const auto now = Clock::now();
        for (auto it = free_.begin(); it != free_.end();) {
            if (it->first == k || now - it->second.used < idle || !reachable(it->first)) { ++it; continue; }
            for (auto& i : it->second.items) dead.push_back(i.h);
            it = free_.erase(it);
        }
        return dead;
    }
};
} // namespace sy
