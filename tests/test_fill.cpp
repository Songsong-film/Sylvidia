// DepthFill on a drawn clip: a textured card moves over a textured wall, then the picture cuts to
// another scene. The stand-in for the network gives the exact depth in a different scale every time.
#include <algorithm>
#include <cmath>
#include <cstdio>

#include "../src/core/DepthFill.h"

using namespace sy;

static float hash(int x, int y, int s) { unsigned h = x * 374761393u + y * 668265263u + s * 2147483647u; h = (h ^ (h >> 13)) * 1274126177u; return (h ^ (h >> 16)) % 1000 / 999.0f; }
static float texture(float x, float y, int s) {
    float v = 0;
    for (int o = 0; o < 3; o++) {
        const float f = 1 / (4.0f * (1 << o)), u = x * f + 100, w = y * f + 100;
        const int i = (int)u, j = (int)w;
        const float a = u - i, b = w - j;
        v += (hash(i, j, s + o) * (1 - a) + hash(i + 1, j, s + o) * a) * (1 - b) + (hash(i, j + 1, s + o) * (1 - a) + hash(i + 1, j + 1, s + o) * a) * b;
    }
    return v / 3;
}

int main() {
    const int W = 256, H = 144, N = 40, cut = 25;
    auto card = [&](int t, int x, int y) { const float cx = (t < cut ? 60 : 150) + 1.7f * (t % cut), cy = 70 + 0.6f * (t % cut); return std::fabs(x - cx) < 32 && std::fabs(y - cy) < 30; };
    auto truth = [&](int t) {
        DepthMap d{W, H, std::vector<float>(W * H)};
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) d.v[y * W + x] = card(t, x, y) ? 4.0f : 1.0f + (float)y / H;
        return d;
    };
    int bad = 0, calls = 0, next = 0;
    double worst = 0, sum = 0;
    DepthFill fill(W, H, [&](const std::vector<float>& net) {
        DepthMap d = truth((int)net[0]);
        const float s = 1 + 0.3f * (calls % 3), o = 0.5f * (calls % 2);
        calls++;
        for (float& v : d.v) v = s * v + o;
        return d;
    }, [&](int i, const std::vector<float>&, const DepthMap& d) {
        if (i != next++) bad++;
        // best scale and offset, then the share of pixels that are off by a tenth of the range
        const DepthMap t = truth(i);
        double sx = 0, sy = 0, sxx = 0, sxy = 0;
        const double n = W * H;
        for (size_t k = 0; k < t.v.size(); k++) { sx += d.v[k]; sy += t.v[k]; sxx += d.v[k] * d.v[k]; sxy += d.v[k] * t.v[k]; }
        const double a = (n * sxy - sx * sy) / (n * sxx - sx * sx), b = (sy - a * sx) / n;
        double off = 0;
        for (size_t k = 0; k < t.v.size(); k++) off += std::fabs(a * d.v[k] + b - t.v[k]) > 0.3;
        worst = std::max(worst, off / n); sum += off / n;
    });
    for (int t = 0; t < N; t++) {
        std::vector<float> g(W * H);
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
            const bool c = card(t, x, y);
            const float mx = c ? 1.7f * (t % cut) : 0, my = c ? 0.6f * (t % cut) : 0;
            g[y * W + x] = texture(x - mx, y - my, (c ? 10 : 20) + (t < cut ? 0 : 50));
        }
        fill.add(std::move(g), {(float)t});
    }
    fill.finish();
    auto check = [&](bool ok, const char* what) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", what); bad += !ok; };
    std::printf("%d network frames for %d, wrong pixels %.2f%% on average, %.2f%% in the worst frame\n", calls, N, 100 * sum / N, 100 * worst);
    check(next == N, "every frame arrives once and in order");
    check(calls == fill.estimated() && calls <= 8, "few network frames");
    check(sum / N < 0.01 && worst < 0.03, "depth follows the card, also across the cut");
    return bad != 0;
}
