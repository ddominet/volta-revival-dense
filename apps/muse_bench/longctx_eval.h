#pragma once
// Long-context attention quality harness: dense vs page-screened decode attention.
//
// --longctx-eval streams a real multi-document corpus through the model and, at each checkpoint
// (131,072 / 524,288 / ~max_context tokens), records full next-token log-probabilities from the
// T=1 decode path for
//   kind 0: E natural continuation tokens of the corpus,
//   kind 1: E-1 tokens of a span copied from 7/8 of the context back (only the 13 full-attention
//           layers can reach it, so this isolates what page screening drops).
// Run it once with NINFER_MUSE_DECODE_EXACT_PAGES=0 (dense) and once with the setting under test,
// then compare the two dumps with `ninfer-muse-bench --kld-compare dense.bin test.bin`.

#include "targets/muse_glimmer/muse_glimmer_engine.h"
#include "targets/muse_glimmer/muse_glimmer_frontend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace longctx {

using ninfer::targets::muse_glimmer::MuseGlimmerConfig;
using ninfer::targets::muse_glimmer::MuseGlimmerFrontend;
using ninfer::targets::muse_glimmer::MuseGlimmerRunner;

struct RowHdr {
    std::int32_t ckpt;
    std::int32_t kind;
    std::int32_t pos;
    std::int32_t target;
};

inline std::vector<std::int32_t> load_or_encode(const std::string& path, MuseGlimmerFrontend& fe) {
    const std::string cache = path + ".tok.bin";
    {
        std::ifstream ti(cache, std::ios::binary);
        if (ti) {
            std::uint64_t n = 0;
            ti.read(reinterpret_cast<char*>(&n), sizeof(n));
            std::vector<std::int32_t> v(n);
            ti.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * 4));
            if (ti) { return v; }
        }
    }
    std::ifstream tf(path);
    if (!tf) { throw std::runtime_error("cannot open corpus " + path); }
    std::ostringstream ss;
    ss << tf.rdbuf();
    const std::string text = ss.str();
    std::vector<std::int32_t> out;
    std::size_t p = 0;
    while (p < text.size()) {
        std::size_t end = std::min(text.size(), p + 65536);
        if (end < text.size()) {
            const std::size_t brk = text.find("\n\n", end);
            end = (brk == std::string::npos) ? text.size() : brk + 2;
        }
        const auto toks = fe.encode(text.substr(p, end - p), false);
        out.insert(out.end(), toks.begin(), toks.end());
        p = end;
    }
    std::ofstream to(cache, std::ios::binary);
    const std::uint64_t n = out.size();
    to.write(reinterpret_cast<const char*>(&n), sizeof(n));
    to.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(n * 4));
    return out;
}

inline double write_row(std::ofstream& out, const RowHdr& h, const std::vector<float>& logits,
                        std::vector<float>& lp) {
    float mx = -INFINITY;
    for (float v : logits) { mx = std::max(mx, v); }
    double s = 0.0;
    for (float v : logits) { s += std::exp(static_cast<double>(v) - mx); }
    const double lse = mx + std::log(s);
    lp.resize(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) {
        lp[i] = static_cast<float>(static_cast<double>(logits[i]) - lse);
    }
    out.write(reinterpret_cast<const char*>(&h), sizeof(h));
    out.write(reinterpret_cast<const char*>(lp.data()),
              static_cast<std::streamsize>(lp.size() * sizeof(float)));
    out.flush();
    return -static_cast<double>(lp[static_cast<std::size_t>(h.target)]);
}

// Replays the same eval tokens at each checkpoint once per decode page budget (dense = 0 must be
// last so the KV written for the eval positions, which later context attends to, is exact).
// Writes one dump per budget: <out_path>.b<budget>.
inline int run_eval(MuseGlimmerRunner& runner, const std::vector<std::int32_t>& corpus,
                    int max_ctx, const std::string& out_path, int E,
                    const std::vector<std::pair<int, float>>& budgets) {
    std::vector<int> ckpts;
    for (int c : {131072, 524288, max_ctx - 4 * E}) {
        if (c + 2 * E + 4 <= max_ctx && static_cast<std::size_t>(c + 4 * E) < corpus.size() &&
            (ckpts.empty() || c > ckpts.back() + 4 * E)) {
            ckpts.push_back(c);
        }
    }
    if (ckpts.empty()) { throw std::runtime_error("longctx: corpus/context too short"); }

    std::vector<std::ofstream> outs;
    for (const auto& b : budgets) {
        std::ostringstream tag;
        tag << ".b" << b.first;
        if (b.second != 1.0f) { tag << "r" << b.second; }
        outs.emplace_back(out_path + tag.str(), std::ios::binary);
        if (!outs.back()) { throw std::runtime_error("cannot write " + out_path); }
        const char magic[4]      = {'L', 'C', 'E', '1'};
        const std::int32_t vocab = MuseGlimmerConfig::kVocabSize;
        outs.back().write(magic, 4);
        outs.back().write(reinterpret_cast<const char*>(&vocab), 4);
    }

    std::vector<std::int32_t> fed;
    fed.reserve(static_cast<std::size_t>(max_ctx));
    std::vector<float> lp;
    std::size_t ci    = 0;  // next unread corpus token
    int pos           = 0;  // next KV position
    std::int32_t pend = -1; // token still to be fed at `pos`

    for (std::size_t k = 0; k < ckpts.size(); ++k) {
        const int L = ckpts[k];
        // Prefill positions [pos, L-1); the token at L-1 is decoded by every replay.
        std::vector<std::int32_t> seg;
        if (pos == 0) { seg.push_back(MuseGlimmerConfig::kBosToken); }
        if (pend >= 0) { seg.push_back(pend); }
        while (pos + static_cast<int>(seg.size()) < L - 1) { seg.push_back(corpus[ci++]); }
        const std::int32_t last = corpus[ci++];
        const auto t0 = std::chrono::steady_clock::now();
        runner.prefill(seg, pos);
        const double pf_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fed.insert(fed.end(), seg.begin(), seg.end());
        fed.push_back(last);
        // Eval stream: [last, nat_0 .. nat_{E-1}, S_0 .. S_{E-2}] fed at positions L-1 ...
        std::vector<std::int32_t> nat(corpus.begin() + static_cast<std::ptrdiff_t>(ci),
                                      corpus.begin() + static_cast<std::ptrdiff_t>(ci) + E);
        ci += static_cast<std::size_t>(E);
        const int src = L / 8;
        std::vector<std::int32_t> S(fed.begin() + src, fed.begin() + src + E);
        std::vector<std::int32_t> in, tgt, kind;
        in.push_back(last);
        for (int j = 0; j < E; ++j) {
            tgt.push_back(nat[j]);
            kind.push_back(0);
            in.push_back(nat[j]);
        }
        // in.back() == nat[E-1] predicts S_0 (not scored), then S_j predicts S_{j+1}
        tgt.push_back(S[0]);
        kind.push_back(-1);
        for (int j = 0; j + 1 < E; ++j) {
            in.push_back(S[j]);
            tgt.push_back(S[j + 1]);
            kind.push_back(1);
        }
        // Optional: speculative (DFlash2) generation speed per budget from the same state. Runs
        // before the quality replays, which overwrite the KV it wrote (dense replay last).
        const int gen_n = std::getenv("LONGCTX_GEN") ? std::atoi(std::getenv("LONGCTX_GEN")) : 0;
        if (gen_n > 0 && runner.has_dflash2()) {
            const std::vector<std::int32_t> prompt(fed.begin(), fed.end() - 1);
            ninfer::targets::muse_glimmer::SpecDecodeOptions so;
            for (std::size_t bi = 0; bi < budgets.size(); ++bi) {
                runner.set_decode_page_budget(budgets[bi].first, budgets[bi].second);
                runner.generate_speculative(prompt, last, 16, so); // capture graphs for this budget
                const auto st = runner.generate_speculative(prompt, last, gen_n, so);
                const int toks = std::max(0, static_cast<int>(st.tokens.size()) - 1);
                std::cout << std::fixed << std::setprecision(2) << "[LONGCTX-GEN] ckpt=" << L
                          << " budget=" << budgets[bi].first << " tokens=" << toks
                          << " tok_s=" << (st.total_ms > 0 ? toks * 1000.0 / st.total_ms : 0.0)
                          << " rounds=" << st.rounds << " acc/round="
                          << (st.rounds ? double(st.total_accepted) / st.rounds : 0.0)
                          << " verify_ms/round=" << (st.rounds ? st.verify_ms / st.rounds : 0.0)
                          << " lookup_rounds=" << st.lookup_rounds << std::endl;
            }
        }
        for (std::size_t bi = 0; bi < budgets.size(); ++bi) {
            runner.set_decode_page_budget(budgets[bi].first, budgets[bi].second);
            double nll[2] = {0.0, 0.0};
            int cnt[2]    = {0, 0};
            const auto t1 = std::chrono::steady_clock::now();
            for (std::size_t j = 0; j < in.size() && j < tgt.size(); ++j) {
                const int p = L - 1 + static_cast<int>(j);
                auto lg     = runner.decode_step_logits(in[j], p);
                if (kind[j] < 0) { continue; }
                nll[kind[j]] += write_row(outs[bi],
                                          {static_cast<std::int32_t>(k), kind[j], p + 1, tgt[j]},
                                          lg, lp);
                cnt[kind[j]]++;
            }
            const double ev_s =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            std::cout << std::fixed << std::setprecision(4) << "[LONGCTX] ckpt=" << L
                      << " budget=" << budgets[bi].first << " radius=" << budgets[bi].second
                      << " prefill=" << pf_s
                      << "s natural_nll=" << nll[0] / cnt[0] << " copy_nll=" << nll[1] / cnt[1]
                      << " copy_src_back=" << (L - src) << " decode_ms/tok="
                      << 1000.0 * ev_s / static_cast<double>(tgt.size()) << std::endl;
        }
        // Advance the context past the eval stream (KV for these positions is from the last,
        // dense replay); the last copied token S_{E-1} is fed by the next prefill.
        fed.insert(fed.end(), in.begin() + 1, in.end());
        pos  = L - 1 + static_cast<int>(tgt.size());
        pend = S[static_cast<std::size_t>(E - 1)];
    }
    return 0;
}

inline int compare(const std::string& a_path, const std::string& b_path) {
    std::ifstream a(a_path, std::ios::binary), b(b_path, std::ios::binary);
    if (!a || !b) { throw std::runtime_error("kld-compare: cannot open inputs"); }
    char ma[4], mb[4];
    std::int32_t va = 0, vb = 0;
    a.read(ma, 4);
    b.read(mb, 4);
    a.read(reinterpret_cast<char*>(&va), 4);
    b.read(reinterpret_cast<char*>(&vb), 4);
    if (std::string(ma, 4) != "LCE1" || std::string(mb, 4) != "LCE1" || va != vb) {
        throw std::runtime_error("kld-compare: bad headers");
    }
    struct Acc {
        int n = 0, top1 = 0, tgt_a = 0, tgt_b = 0;
        double kld = 0, kld_max = 0, nll_a = 0, nll_b = 0;
    };
    std::map<std::pair<int, int>, Acc> acc;
    std::vector<float> la(static_cast<std::size_t>(va)), lb(static_cast<std::size_t>(vb));
    RowHdr ha{}, hb{};
    while (a.read(reinterpret_cast<char*>(&ha), sizeof(ha)) &&
           b.read(reinterpret_cast<char*>(&hb), sizeof(hb))) {
        a.read(reinterpret_cast<char*>(la.data()), static_cast<std::streamsize>(la.size() * 4));
        b.read(reinterpret_cast<char*>(lb.data()), static_cast<std::streamsize>(lb.size() * 4));
        if (!a || !b) { break; }
        if (ha.pos != hb.pos || ha.target != hb.target) {
            std::cout << "(stopping at first non-matching row: pos " << ha.pos << " vs " << hb.pos
                      << ")\n";
            break;
        }
        double kld = 0.0;
        std::size_t am = 0, bm = 0;
        for (std::size_t i = 0; i < la.size(); ++i) {
            const double p = std::exp(static_cast<double>(la[i]));
            kld += p * (static_cast<double>(la[i]) - lb[i]);
            if (la[i] > la[am]) { am = i; }
            if (lb[i] > lb[bm]) { bm = i; }
        }
        auto& s = acc[{ha.ckpt, ha.kind}];
        s.n++;
        s.kld += kld;
        s.kld_max = std::max(s.kld_max, kld);
        s.top1 += (am == bm);
        s.tgt_a += (static_cast<std::int32_t>(am) == ha.target);
        s.tgt_b += (static_cast<std::int32_t>(bm) == ha.target);
        s.nll_a -= la[static_cast<std::size_t>(ha.target)];
        s.nll_b -= lb[static_cast<std::size_t>(ha.target)];
    }
    std::cout << "ckpt kind   n   mean_KLD    max_KLD  top1_agree  nll_A    nll_B    acc_A  acc_B\n";
    for (const auto& [key, s] : acc) {
        std::cout << std::fixed << std::setw(4) << key.first << " "
                  << (key.second == 0 ? "nat " : "copy") << std::setw(4) << s.n << "  "
                  << std::setprecision(6) << std::setw(9) << s.kld / s.n << "  " << std::setw(9)
                  << s.kld_max << "  " << std::setprecision(3) << std::setw(6)
                  << double(s.top1) / s.n << "    " << std::setprecision(4) << s.nll_a / s.n
                  << "   " << s.nll_b / s.n << "   " << std::setprecision(3)
                  << double(s.tgt_a) / s.n << "  " << double(s.tgt_b) / s.n << "\n";
    }
    return 0;
}

} // namespace longctx
