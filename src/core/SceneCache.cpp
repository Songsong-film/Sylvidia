#include "Scene.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <list>
#include <mutex>
#include <random>

namespace fs = std::filesystem;

namespace sy {
namespace {
std::mutex gLock;
struct Item { std::string key; std::shared_ptr<const DepthMap> map; };
std::list<Item>& lru() { static auto* l = new std::list<Item>; return *l; }
// Most recently used first. Long clips take some ten megabytes each, so old ones are dropped and read again when needed.
std::list<std::pair<std::string, ScenePtr>>& scenes() { static auto* l = new std::list<std::pair<std::string, ScenePtr>>; return *l; }
void keepScene(const std::string& id, const ScenePtr& s) { // with gLock held
    scenes().remove_if([&](const auto& e) { return e.first == id; });
    scenes().push_front({id, s});
    size_t total = 0;
    auto it = scenes().begin();
    for (; it != scenes().end(); ++it) {
        total += it->second->warp.size() * sizeof(float) + it->second->cloud.size() * sizeof(CloudPoint);
        if (total > SceneCache::kSceneMemory && it != scenes().begin()) break;
    }
    scenes().erase(it, scenes().end());
}

bool validId(const std::string& id) { // ids come back from project files: never let one name a path
    return !id.empty() && id.size() <= 64 && std::all_of(id.begin(), id.end(), [](char c) { return std::isalnum((unsigned char)c); });
}
fs::path dirOf(const std::string& id) { return fs::u8path(SceneCache::root()) / id; }
fs::path depthPath(const std::string& id, int frame) {
    char n[32];
    std::snprintf(n, sizeof n, "depth_%08d.syd", frame);
    return dirOf(id) / n;
}
template <class T> void put(std::ostream& o, const T& v) { o.write(reinterpret_cast<const char*>(&v), sizeof v); }
template <class T> bool get(std::istream& i, T& v) { return (bool)i.read(reinterpret_cast<char*>(&v), sizeof v); }

template <class F> bool writeAtomic(const fs::path& p, F body) {
    std::error_code ec;
    fs::create_directories(p.parent_path(), ec);
    fs::path tmp = p;
    tmp += "." + SceneCache::newId().substr(0, 8) + ".tmp";
    {
        std::ofstream o(tmp, std::ios::binary);
        if (!o) return false;
        body(o);
        if (!o.flush()) { o.close(); fs::remove(tmp, ec); return false; }
    }
    fs::rename(tmp, p, ec);
    if (ec) { std::error_code e2; fs::remove(tmp, e2); return false; }
    return true;
}
// Raise the last digit when stored values change meaning. Older files are then ignored.
constexpr uint32_t kDepthMagic = 0x32445953, kSceneMagic = 0x35535953;
} // namespace

std::string SceneCache::root() {
    auto env = [](const char* n) { const char* v = std::getenv(n); return std::string(v ? v : ""); };
    std::string r = env("SYLVIDIA_CACHE");
    if (!r.empty()) return r;
#if defined(_WIN32)
    const wchar_t* w = _wgetenv(L"LOCALAPPDATA");
    return ((w ? fs::path(w) : fs::temp_directory_path()) / "Sylvidia" / "Cache").u8string();
#elif defined(__APPLE__)
    return env("HOME") + "/Library/Caches/Sylvidia";
#else
    std::string x = env("XDG_CACHE_HOME");
    return (x.empty() ? env("HOME") + "/.cache" : x) + "/Sylvidia";
#endif
}

std::string SceneCache::newId() {
    std::random_device rd;
    uint64_t v = ((uint64_t)rd() << 32) ^ rd() ^ (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();
    char s[24];
    std::snprintf(s, sizeof s, "%016llx", (unsigned long long)v);
    return s;
}

bool SceneCache::saveDepth(const std::string& id, int frame, const DepthMap& d) {
    if (!validId(id) || d.empty()) return false;
    auto mm = std::minmax_element(d.v.begin(), d.v.end());
    float lo = *mm.first, hi = std::max(*mm.second, lo + 1e-6f);
    std::vector<uint16_t> q(d.v.size());
    for (size_t i = 0; i < q.size(); i++) q[i] = (uint16_t)std::lround((d.v[i] - lo) / (hi - lo) * 65535.0f);
    bool ok = writeAtomic(depthPath(id, frame), [&](std::ostream& o) {
        put(o, kDepthMagic); put(o, (int32_t)d.w); put(o, (int32_t)d.h); put(o, lo); put(o, hi);
        o.write(reinterpret_cast<const char*>(q.data()), (std::streamsize)(q.size() * 2));
    });
    std::lock_guard<std::mutex> l(gLock);
    std::string key = id + ":" + std::to_string(frame);
    lru().remove_if([&](const Item& i) { return i.key == key; });
    return ok;
}

std::shared_ptr<const DepthMap> SceneCache::loadDepth(const std::string& id, int frame) {
    if (!validId(id)) return nullptr;
    std::string key = id + ":" + std::to_string(frame);
    {
        std::lock_guard<std::mutex> l(gLock);
        for (auto it = lru().begin(); it != lru().end(); ++it)
            if (it->key == key) { lru().splice(lru().begin(), lru(), it); return it->map; }
    }
    std::ifstream in(depthPath(id, frame), std::ios::binary);
    uint32_t magic; int32_t w, h; float lo, hi;
    if (!in || !get(in, magic) || magic != kDepthMagic || !get(in, w) || !get(in, h) || !get(in, lo) || !get(in, hi)) return nullptr;
    if (w <= 0 || h <= 0 || w > 8192 || h > 8192) return nullptr;
    std::vector<uint16_t> q((size_t)w * h);
    if (!in.read(reinterpret_cast<char*>(q.data()), (std::streamsize)(q.size() * 2))) return nullptr;
    auto m = std::make_shared<DepthMap>();
    m->w = w; m->h = h; m->v.resize(q.size());
    for (size_t i = 0; i < q.size(); i++) m->v[i] = lo + (hi - lo) * q[i] / 65535.0f;
    std::lock_guard<std::mutex> l(gLock);
    lru().push_front({key, m});
    if (lru().size() > 24) lru().pop_back();
    return m;
}

bool SceneCache::saveScene(const std::string& id, const Scene& s) {
    if (!validId(id)) return false;
    bool ok = writeAtomic(dirOf(id) / "scene.sys", [&](std::ostream& o) {
        put(o, kSceneMagic); put(o, (int32_t)s.first); put(o, (int32_t)s.space);
        put(o, s.fov); put(o, s.range); put(o, s.aspect); put(o, s.error);
        put(o, (uint32_t)s.frames.size()); put(o, (uint32_t)s.cloudStart.size()); put(o, (uint32_t)s.cloud.size());
        o.write(reinterpret_cast<const char*>(s.frames.data()), (std::streamsize)(s.frames.size() * sizeof(SceneFrame)));
        bool warp = s.warp.size() == s.frames.size() * Scene::kGrid;
        put(o, (uint32_t)warp);
        if (warp) o.write(reinterpret_cast<const char*>(s.warp.data()), (std::streamsize)(s.warp.size() * sizeof(float)));
        o.write(reinterpret_cast<const char*>(s.cloudStart.data()), (std::streamsize)(s.cloudStart.size() * sizeof(int)));
        o.write(reinterpret_cast<const char*>(s.cloud.data()), (std::streamsize)(s.cloud.size() * sizeof(CloudPoint)));
    });
    std::lock_guard<std::mutex> l(gLock);
    keepScene(id, std::make_shared<Scene>(s));
    return ok;
}

ScenePtr SceneCache::loadScene(const std::string& id) {
    if (!validId(id)) return nullptr;
    std::lock_guard<std::mutex> l(gLock);
    for (auto it = scenes().begin(); it != scenes().end(); ++it)
        if (it->first == id) { scenes().splice(scenes().begin(), scenes(), it); return it->second; }
    std::ifstream in(dirOf(id) / "scene.sys", std::ios::binary);
    auto s = std::make_shared<Scene>();
    uint32_t magic, nf, nk, nc; int32_t first, space;
    if (!in || !get(in, magic) || magic != kSceneMagic || !get(in, first) || !get(in, space) || !get(in, s->fov) || !get(in, s->range) ||
        !get(in, s->aspect) || !get(in, s->error) || !get(in, nf) || !get(in, nk) || !get(in, nc)) return nullptr;
    if (nf > 10000000u || nk > 100000u || nc > 50000000u) return nullptr;
    s->first = first;
    s->space = space;
    s->frames.resize(nf); s->cloudStart.resize(nk); s->cloud.resize(nc);
    in.read(reinterpret_cast<char*>(s->frames.data()), (std::streamsize)(nf * sizeof(SceneFrame)));
    uint32_t warp = 0;
    if (!get(in, warp) || warp > 1) return nullptr;
    if (warp) { s->warp.resize((size_t)nf * Scene::kGrid); in.read(reinterpret_cast<char*>(s->warp.data()), (std::streamsize)(s->warp.size() * sizeof(float))); }
    in.read(reinterpret_cast<char*>(s->cloudStart.data()), (std::streamsize)(nk * sizeof(int)));
    in.read(reinterpret_cast<char*>(s->cloud.data()), (std::streamsize)(nc * sizeof(CloudPoint)));
    if (!in) return nullptr;
    for (int v : s->cloudStart) if (v < 0 || v > (int)nc) return nullptr;
    keepScene(id, s);
    return s;
}

void SceneCache::remove(const std::string& id) {
    if (!validId(id)) return;
    std::lock_guard<std::mutex> l(gLock);
    scenes().remove_if([&](const auto& e) { return e.first == id; });
    lru().remove_if([&](const Item& i) { return i.key.compare(0, id.size() + 1, id + ":") == 0; });
    std::error_code ec;
    // only files this class wrote
    for (auto& e : fs::directory_iterator(dirOf(id), ec)) {
        auto x = e.path().extension();
        if (x == ".syd" || x == ".sys" || x == ".tmp") { std::error_code e2; fs::remove(e.path(), e2); }
    }
    fs::remove(dirOf(id), ec);
}

} // namespace sy
