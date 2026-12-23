#pragma once
// Ridge fill: calibration capture and in-process quality test. The corpus is cut into 32K-token blocks;
// every fifth block is held out: capture never reads it, the quality test reads only those.

#include "ninfer/ops/muse_nope_fmm.h"
#include "targets/muse_glimmer/muse_glimmer_engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

namespace ridge {

using ninfer::targets::muse_glimmer::MuseGlimmerConfig;
using ninfer::targets::muse_glimmer::MuseGlimmerRunner;
constexpr int kBlock = 32768;

inline int env_int(const char* n, int d) { const char* v = std::getenv(n); return v ? std::atoi(v) : d; }
inline std::vector<int> blocks(std::size_t corpus, bool held) {
    std::vector<int> v;
    for (int b = 0; (static_cast<std::size_t>(b) + 1) * kBlock <= corpus; ++b) {
        if ((b % 5 == 4) == held) { v.push_back(b); }
    }
    return v;
}
inline std::vector<std::int32_t> doc(const std::vector<std::int32_t>& c, int block, int n) {
    std::vector<std::int32_t> v{MuseGlimmerConfig::kBosToken};
    const auto o = static_cast<std::ptrdiff_t>(block) * kBlock;
    v.insert(v.end(), c.begin() + o, c.begin() + o + n - 1);
    return v;
}

inline int capture(MuseGlimmerRunner& r, const std::vector<std::int32_t>& corpus, const std::string& out) {
    std::vector<int> splits;
    std::stringstream ss(std::getenv("RIDGE_SPLITS") ? std::getenv("RIDGE_SPLITS") : "24,32,40,44");
    for (std::string s; std::getline(ss, s, ',');) { splits.push_back(std::stoi(s)); }
    const int len = env_int("RIDGE_LEN", 16384), max_docs = env_int("RIDGE_DOCS", 1000);
    r.ridge_capture_begin(splits);
    for (bool held : {false, true}) {
        const auto t0 = std::chrono::steady_clock::now();
        auto bl = blocks(corpus.size(), held);
        const int lim = held ? 4 : max_docs;
        // spread the chosen blocks over the whole corpus (its sources are not shuffled)
        const int use = std::min<int>(lim, static_cast<int>(bl.size()));
        for (int i = 0; i < use; ++i) { r.prefill(doc(corpus, bl[bl.size() * i / use], len), 0); }
        r.ridge_capture_dump(out + (held ? ".held" : ".train"));
        std::printf("[RIDGE] captured %s: %d docs x %d tokens, %.0f s\n", held ? "held-out" : "train", use,
                    len, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        std::fflush(stdout);
    }
    return 0;
}

// Per document: exact prefill as the reference, then each "split:tail" of RIDGE_CFG (0:0 = exact again,
// the noise floor). Rows: E natural next tokens, and E tokens of a span copied from the filled region.
inline int eval(MuseGlimmerRunner& r, const std::vector<std::int32_t>& corpus, const std::string& maps) {
    r.ridge_load(maps);
    r.set_decode_page_budget(0);
    std::vector<std::pair<int, int>> cfg;
    std::stringstream ss(std::getenv("RIDGE_CFG") ? std::getenv("RIDGE_CFG")
                                                 : "0:0,44:4096,40:4096,32:4096,24:4096");
    for (std::string s; std::getline(ss, s, ',');) {
        cfg.emplace_back(std::stoi(s), std::stoi(s.substr(s.find(':') + 1)));
    }
    const int N = env_int("RIDGE_LEN", 20480), E = env_int("RIDGE_N", 48), docs = env_int("RIDGE_DOCS", 4);
    const auto bl = blocks(corpus.size(), true);
    struct Acc { double kl[2]{}, nll[2]{}, ref[2]{}, s = 0; int top[2]{}, n[2]{}; double worst = 0; };
    std::vector<Acc> acc(cfg.size());
    const int V = MuseGlimmerConfig::kVocabSize;
    auto logp = [&](std::vector<float>& l) {
        const float mx = *std::max_element(l.begin(), l.end());
        double s = 0;
        for (float v : l) { s += std::exp(double(v) - mx); }
        const float z = static_cast<float>(mx + std::log(s));
        for (float& v : l) { v -= z; }
    };
    for (int di = 0; di < docs; ++di) {
        const int b = bl[bl.size() * static_cast<std::size_t>(di) / static_cast<std::size_t>(docs)];
        auto d = doc(corpus, b, N + E + 1);
        const std::vector<std::int32_t> prompt(d.begin(), d.begin() + N - 1);
        std::vector<std::int32_t> in(d.begin() + N - 1, d.begin() + N + E);
        const int src = N / 4;
        in.insert(in.end(), d.begin() + src, d.begin() + src + E + 1); // copied span
        std::vector<std::vector<float>> ref;
        for (int ci = -1; ci < static_cast<int>(cfg.size()); ++ci) {
            r.set_ridge(ci < 0 ? 0 : cfg[ci].first, ci < 0 ? 0 : cfg[ci].second);
            const auto t0 = std::chrono::steady_clock::now();
            r.prefill(prompt, 0);
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            Acc doc_acc;
            for (std::size_t j = 0; j + 1 < in.size(); ++j) {
                auto l = r.decode_step_logits(in[j], N - 1 + static_cast<int>(j));
                // natural rows 0..E-1; the next E/3 rows only start the copy; then copied rows
                const int k = static_cast<int>(j) < E ? 0 : (static_cast<int>(j) < E + E / 3 ? -1 : 1);
                logp(l);
                if (ci < 0) { ref.push_back(std::move(l)); continue; }
                if (k < 0) { continue; }
                const auto& p = ref[j];
                double kl = 0;
                for (int v = 0; v < V; ++v) { if (p[v] > -30.f) { kl += std::exp(double(p[v])) * (double(p[v]) - l[v]); } }
                Acc& a = acc[static_cast<std::size_t>(ci)];
                a.kl[k] += kl; doc_acc.kl[k] += kl;
                a.nll[k] -= l[in[j + 1]]; a.ref[k] -= p[in[j + 1]];
                a.top[k] += std::max_element(p.begin(), p.end()) - p.begin() == std::max_element(l.begin(), l.end()) - l.begin();
                a.n[k]++; doc_acc.n[k]++;
            }
            if (ci < 0) { std::printf("[RIDGE] doc %d (block %d) reference prefill %.2f s\n", di, b, sec); }
            else {
                acc[static_cast<std::size_t>(ci)].s += sec;
                std::printf("[RIDGE]   %d:%d prefill %.2f s  KLD natural %.4f copy %.4f\n", cfg[ci].first, cfg[ci].second,
                            sec, doc_acc.kl[0] / doc_acc.n[0], doc_acc.kl[1] / doc_acc.n[1]);
            }
            std::fflush(stdout);
        }
    }
    std::printf("[RIDGE] split:tail | prefill s | KLD nat / copy | top-1 nat / copy | NLL nat (exact) | NLL copy (exact)\n");
    for (std::size_t i = 0; i < cfg.size(); ++i) {
        const Acc& a = acc[i];
        std::printf("[RIDGE] %2d:%-5d | %6.2f | %.4f / %.4f | %5.1f%% / %5.1f%% | %.4f (%.4f) | %.4f (%.4f)\n", cfg[i].first,
                    cfg[i].second, a.s / docs, a.kl[0] / a.n[0], a.kl[1] / a.n[1], 100.0 * a.top[0] / a.n[0],
                    100.0 * a.top[1] / a.n[1], a.nll[0] / a.n[0], a.ref[0] / a.n[0], a.nll[1] / a.n[1], a.ref[1] / a.n[1]);
    }
    return 0;
}

// Long-prompt attention settings against exact reading, in one process. FMM_CFG = comma list of
// budget:pages:cut:local[:ridge split[:spread correction[:exact skip bits[:hex mask of exact layers[:top pages[:for layers >= 27[:exact before 27 up to position]]]]]]]; budget 0 = exact again (noise floor). FMM_LEN, FMM_DOCS, FMM_N.
// FMM_REF = file prefix: the exact reference is loaded from PREFIX.LEN.DOC if it exists (it may come from another process,
// e.g. one with an FP16 KV cache), else computed here and saved there. FMM_DOC0 = first document of FMM_DOCS_TOTAL.
inline int fmm_eval(MuseGlimmerRunner& r, const std::vector<std::int32_t>& corpus, const std::string& maps) {
    struct Cfg { int budget = 0, pages = 1, local = 512, split = 0; float cut = -8, var = 1, skip = 0; unsigned mask = 0; int top = 0, late = 0, early = 0; std::string name; };
    std::vector<Cfg> cfg;
    std::stringstream ss(std::getenv("FMM_CFG"));
    for (std::string s; std::getline(ss, s, ',');) {
        Cfg c;
        c.name = s;
        std::sscanf(s.c_str(), "%d:%d:%f:%d:%d:%f:%f:%x:%d:%d:%d", &c.budget, &c.pages, &c.cut, &c.local, &c.split, &c.var, &c.skip, &c.mask, &c.top, &c.late, &c.early);
        if (c.late == 0) { c.late = c.top; }
        cfg.push_back(c);
    }
    if (!maps.empty()) { r.ridge_load(maps); }
    r.set_decode_page_budget(0);
    const int N = env_int("FMM_LEN", 65536), E = env_int("FMM_N", 96), docs = env_int("FMM_DOCS", 4);
    const int doc0 = env_int("FMM_DOC0", 0), total = env_int("FMM_DOCS_TOTAL", 3);
    const char* ref_prefix = std::getenv("FMM_REF");
    const int V = MuseGlimmerConfig::kVocabSize;
    struct Acc { double kl[2]{}, nll[2]{}, ref[2]{}, s = 0; int top[2]{}, n[2]{}, worse = 0, better = 0; double d2 = 0; std::vector<double> all; };
    std::vector<Acc> acc(cfg.size());
    for (int di = doc0; di < doc0 + docs; ++di) {
        const auto o = static_cast<std::ptrdiff_t>((corpus.size() - static_cast<std::size_t>(N) - 512) / static_cast<std::size_t>(total) * static_cast<std::size_t>(di) + 7777);
        std::vector<std::int32_t> d{MuseGlimmerConfig::kBosToken};
        d.insert(d.end(), corpus.begin() + o, corpus.begin() + o + N + E);
        const std::vector<std::int32_t> prompt(d.begin(), d.begin() + N - 1);
        std::vector<std::int32_t> in(d.begin() + N - 1, d.begin() + N + E);
        in.insert(in.end(), d.begin() + N / 8, d.begin() + N / 8 + E / 2 + 17);
        std::vector<std::vector<float>> ref;
        const std::string ref_file = ref_prefix != nullptr ? std::string(ref_prefix) + "." + std::to_string(N) + "." + std::to_string(di) : std::string();
        const std::size_t steps = in.size() - 1, bytes = static_cast<std::size_t>(V) * sizeof(float);
        if (std::FILE* f = ref_file.empty() ? nullptr : std::fopen(ref_file.c_str(), "rb")) {
            std::vector<std::int32_t> seen(in.size());
            bool ok = std::fread(seen.data(), 4, seen.size(), f) == seen.size() && seen == in;
            for (std::size_t j = 0; ok && j < steps; ++j) { ref.emplace_back(static_cast<std::size_t>(V)); ok = std::fread(ref.back().data(), 1, bytes, f) == bytes; }
            std::fclose(f);
            if (!ok) { std::printf("[FMM] ERROR: %s does not match this document\n", ref_file.c_str()); return 1; }
            std::printf("[FMM] doc %d reference loaded\n", di);
        }
        for (int ci = ref.empty() ? -1 : 0; ci < static_cast<int>(cfg.size()); ++ci) {
            if (ci < 0 && std::getenv("FMM_NOREF") != nullptr) { ref.assign(steps, std::vector<float>(static_cast<std::size_t>(V), -1.0f)); continue; }
            Cfg c = ci < 0 ? Cfg{} : cfg[static_cast<std::size_t>(ci)];
            if (ci < 0) { c.skip = static_cast<float>(env_int("FMM_REF_SKIP", 0)); }
            r.set_fmm(c.budget, c.pages, c.cut, c.local, c.var);
            r.set_ridge(c.split, 2304);
            r.set_fmm_exact_layers(c.mask);
            ninfer::ops::muse_glimmer::nope_fmm_tuning().top_pages = c.top;
            ninfer::ops::muse_glimmer::nope_fmm_tuning().top_pages_late = c.late;
            ninfer::ops::muse_glimmer::nope_fmm_tuning().early_exact = c.early;
            ninfer::ops::muse_glimmer::set_exact_skip(c.skip);
            unsigned long long st[6];
            if (std::getenv("FMM_STATS") != nullptr) { ninfer::ops::muse_glimmer::exact_skip_stats(st); }
            if (const char* dump = std::getenv("FMM_DUMP")) { // attention inputs of the full layers, for offline work
                setenv("NINFER_MUSE_KV_DUMP", (std::string(dump) + "." + std::to_string(N) + "." + std::to_string(di)).c_str(), 1);
                setenv("NINFER_MUSE_KV_DUMP_END", std::to_string(N - 1).c_str(), 1);
            }
            const auto t0 = std::chrono::steady_clock::now();
            r.prefill(prompt, 0);
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (std::getenv("FMM_STATS") != nullptr && c.skip > 0) {
                ninfer::ops::muse_glimmer::exact_skip_stats(st);
                const double t = static_cast<double>(st[0]) / 100.0;
                std::printf("[FMM] %s values read %.1f%% (blocks %.1f%%); within 2^-16 %.1f%%, 2^-12 %.1f%%, 2^-8 %.1f%%\n", c.name.c_str(), double(st[1]) / t, 8.0 * double(st[5]) / t, double(st[2]) / t, double(st[3]) / t, double(st[4]) / t);
            }
            double dk[2]{}; int dn[2]{};
            for (std::size_t j = 0; j + 1 < in.size(); ++j) {
                auto l      = r.decode_step_logits(in[j], N - 1 + static_cast<int>(j));
                const int k = static_cast<int>(j) < E ? 0 : (static_cast<int>(j) < E + 16 ? -1 : 1);
                const float mx = *std::max_element(l.begin(), l.end());
                double z = 0;
                for (float v : l) { z += std::exp(double(v) - mx); }
                const float lz = static_cast<float>(mx + std::log(z));
                for (float& v : l) { v -= lz; }
                if (ci < 0) { ref.push_back(std::move(l)); continue; }
                if (k < 0) { continue; }
                const auto& p = ref[j];
                double kl = 0;
                for (int v = 0; v < V; ++v) { if (p[v] > -30.f) { kl += std::exp(double(p[v])) * (double(p[v]) - l[v]); } }
                Acc& a = acc[static_cast<std::size_t>(ci)];
                a.kl[k] += kl; dk[k] += kl; dn[k]++;
                if (k == 0) {
                    // Change of the loss on the word that really follows; a word counts as worse / better from a factor of 2.
                    const double dl = double(p[in[j + 1]]) - l[in[j + 1]];
                    a.all.push_back(kl); a.d2 += dl * dl; a.worse += dl > 0.693; a.better += dl < -0.693;
                }
                if (kl > 0.3) {
                    const auto pt = std::max_element(p.begin(), p.end()) - p.begin(), lt = std::max_element(l.begin(), l.end()) - l.begin();
                    std::printf("[WORST] doc %d %s step %zu kl %.2f | true %d: exact %.3f here %.3f | exact top %d %.3f here %.3f | here top %d %.3f exact %.3f\n",
                                di, c.name.c_str(), j, kl, in[j + 1], std::exp(p[in[j + 1]]), std::exp(l[in[j + 1]]), static_cast<int>(pt), std::exp(p[pt]),
                                std::exp(l[pt]), static_cast<int>(lt), std::exp(l[lt]), std::exp(p[lt]));
                }
                a.nll[k] -= l[in[j + 1]]; a.ref[k] -= p[in[j + 1]]; a.n[k]++;
                a.top[k] += std::max_element(p.begin(), p.end()) - p.begin() == std::max_element(l.begin(), l.end()) - l.begin();
            }
            if (ci < 0 && !ref_file.empty()) {
                const std::string part = ref_file + ".part";
                std::FILE* f = std::fopen(part.c_str(), "wb");
                bool ok = f != nullptr && std::fwrite(in.data(), 4, in.size(), f) == in.size();
                for (std::size_t j = 0; ok && j < ref.size(); ++j) { ok = std::fwrite(ref[j].data(), 1, bytes, f) == bytes; }
                if (f != nullptr) { ok = std::fclose(f) == 0 && ok; }
                if (!ok || std::rename(part.c_str(), ref_file.c_str()) != 0) { std::printf("[FMM] ERROR: cannot save %s\n", ref_file.c_str()); return 1; }
            }
            if (ci < 0) { std::printf("[FMM] doc %d exact %.1f s\n", di, sec); }
            else { acc[static_cast<std::size_t>(ci)].s += sec; std::printf("[FMM]   %-22s %.1f s  %.4f / %.4f\n", c.name.c_str(), sec, dk[0] / dn[0], dk[1] / dn[1]); }
            std::fflush(stdout);
        }
    }
    std::printf("[FMM] == %d tokens, %d documents: setting | read s | KLD normal / copy | top-1 | loss normal (exact) | loss copy (exact) | KLD normal median, 95%%, max | loss change +- error, words 2x worse / better of all\n", N, docs);
    for (std::size_t i = 0; i < cfg.size(); ++i) {
        Acc& a = acc[i];
        std::sort(a.all.begin(), a.all.end());
        auto q = [&](double f) { return a.all[static_cast<std::size_t>(f * static_cast<double>(a.all.size() - 1))]; };
        std::printf("[FMM] %-22s | %6.1f | %.4f / %.4f | %.1f%% / %.1f%% | %.4f (%.4f) | %.4f (%.4f) | %.4f %.3f %.2f | %+.4f +- %.4f, %d / %d of %d\n", cfg[i].name.c_str(), a.s / docs,
                    a.kl[0] / a.n[0], a.kl[1] / a.n[1], 100.0 * a.top[0] / a.n[0], 100.0 * a.top[1] / a.n[1],
                    a.nll[0] / a.n[0], a.ref[0] / a.n[0], a.nll[1] / a.n[1], a.ref[1] / a.n[1], q(0.5), q(0.95), q(1.0),
                    (a.nll[0] - a.ref[0]) / a.n[0], std::sqrt(std::max(0.0, a.d2 / a.n[0] - std::pow((a.nll[0] - a.ref[0]) / a.n[0], 2)) / a.n[0]), a.worse, a.better, a.n[0]);
    }
    return 0;
}

} // namespace ridge
