#pragma once
#include <list>
#include <map>
#include <mutex>
#include <vector>

namespace sy {
// Recycles device allocations between renders on the same queue. Work on one
// queue runs in order, so handing a block back before the GPU is done is safe.
template <class Key, class Handle>
class Pool {
    struct Item { size_t bytes; Handle h; int age; };
    std::mutex m_;
    std::map<Key, std::list<Item>> free_;
public:
    bool take(const Key& k, size_t bytes, Handle& h) {
        std::lock_guard<std::mutex> l(m_);
        auto& f = free_[k];
        for (auto it = f.begin(); it != f.end(); ++it)
            if (it->bytes == bytes) { h = it->h; f.erase(it); return true; }
        return false;
    }
    void give(const Key& k, size_t bytes, Handle h) {
        std::lock_guard<std::mutex> l(m_);
        free_[k].push_front({bytes, h, 0});
    }
    // Called once per render: returns blocks nobody asked for lately.
    std::vector<Handle> sweep(const Key& k) {
        std::lock_guard<std::mutex> l(m_);
        std::vector<Handle> dead;
        auto& f = free_[k];
        for (auto it = f.begin(); it != f.end();)
            if (++it->age > 12) { dead.push_back(it->h); it = f.erase(it); } else ++it;
        return dead;
    }
};
} // namespace sy
