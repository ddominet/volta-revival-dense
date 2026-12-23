#include "targets/muse_glimmer/muse_glimmer_engine.h"
#include "targets/muse_glimmer/muse_glimmer_frontend.h"
#include "longctx_eval.h"
#include "ridge_eval.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using ninfer::ops::muse_glimmer::KvCacheDType;
using ninfer::targets::muse_glimmer::MuseGlimmerConfig;
using ninfer::targets::muse_glimmer::MuseGlimmerRunner;
using ninfer::targets::muse_glimmer::RunnerOptions;
using ninfer::targets::muse_glimmer::SpecDecodeOptions;
using ninfer::targets::muse_glimmer::StepTiming;

// Minimal ByteLevel BPE decoder from embedded tokenizer.json (for clean readable output!).
struct SimpleVocab {
    std::vector<std::string> id_to_piece;
    std::unordered_map<std::uint32_t, std::uint8_t> unicode_to_byte;

    void init_byte_decoder() {
        std::vector<int> bs;
        for (int c = '!'; c <= '~'; ++c) bs.push_back(c);
        for (int c = 0xA1; c <= 0xAC; ++c) bs.push_back(c);
        for (int c = 0xAE; c <= 0xFF; ++c) bs.push_back(c);
        std::vector<int> cs = bs;
        int n               = 0;
        for (int b = 0; b < 256; ++b) {
            bool found = false;
            for (int x : bs) {
                if (x == b) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                bs.push_back(b);
                cs.push_back(256 + n);
                ++n;
            }
        }
        for (std::size_t i = 0; i < bs.size(); ++i) {
            unicode_to_byte[static_cast<std::uint32_t>(cs[i])] = static_cast<std::uint8_t>(bs[i]);
        }
    }

    void load(const std::string& json_str) {
        init_byte_decoder();
        if (json_str.empty()) return;
        auto j = nlohmann::json::parse(json_str);
        id_to_piece.resize(MuseGlimmerConfig::kVocabSize);
        if (j.contains("model") && j["model"].contains("vocab")) {
            for (const auto& [k, v] : j["model"]["vocab"].items()) {
                int id = v.get<int>();
                if (id >= 0 && id < static_cast<int>(id_to_piece.size())) { id_to_piece[id] = k; }
            }
        }
        if (j.contains("added_tokens")) {
            for (const auto& tok : j["added_tokens"]) {
                int id = tok["id"].get<int>();
                if (id >= 0 && id < static_cast<int>(id_to_piece.size())) {
                    id_to_piece[id] = tok["content"].get<std::string>();
                }
            }
        }
    }

    std::string decode_token(int id) const {
        if (id < 0 || id >= static_cast<int>(id_to_piece.size())) {
            return "<" + std::to_string(id) + ">";
        }
        const std::string& s = id_to_piece[id];
        if (id >= 200000) { return s; }
        // Decode GPT-2 ByteLevel UTF-8 codepoints back to raw bytes
        std::string out;
        out.reserve(s.size());
        for (std::size_t i = 0; i < s.size();) {
            std::uint32_t cp = 0;
            unsigned char c  = static_cast<unsigned char>(s[i]);
            if ((c & 0x80) == 0) {
                cp = c;
                i += 1;
            } else if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
                cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3F);
                i += 2;
            } else if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
                cp = ((c & 0x0F) << 12) | ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 6) |
                     (static_cast<unsigned char>(s[i + 2]) & 0x3F);
                i += 3;
            } else {
                out.push_back(static_cast<char>(c));
                i += 1;
                continue;
            }
            auto it = unicode_to_byte.find(cp);
            if (it != unicode_to_byte.end()) {
                out.push_back(static_cast<char>(it->second));
            } else if (cp < 128) {
                out.push_back(static_cast<char>(cp));
            }
        }
        return out;
    }
};

std::vector<std::int32_t> parse_csv_tokens(const std::string& s) {
    std::vector<std::int32_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) { out.push_back(std::stoi(item)); }
    }
    return out;
}

std::vector<std::int32_t> read_token_file(const std::string& path) {
    std::ifstream in(path);
    if (!in) { throw std::runtime_error("Cannot open token file: " + path); }
    std::vector<std::int32_t> out;
    std::int32_t tok;
    while (in >> tok) { out.push_back(tok); }
    return out;
}

void print_timing(const char* label, const StepTiming& t, int tokens) {
    std::cout << std::fixed << std::setprecision(2)
              << "[" << label << "] total=" << t.total_ms << " ms ("
              << (tokens * 1000.0 / t.total_ms) << " tok/s)";
    if (t.attn_in_ms > 0.0) {
        std::cout << " | embed=" << t.embed_ms << " attn_in=" << t.attn_in_ms
                  << " qkn=" << t.qknorm_ms << " attn=" << t.attn_ms
                  << " attn_out=" << t.attn_out_ms << " norm1=" << t.norm1_ms
                  << " mlp_gu=" << t.mlp_gu_ms << " mlp_dn=" << t.mlp_down_ms
                  << " norm2=" << t.norm2_ms << " head=" << t.head_ms;
    }
    std::cout << "\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: ninfer-muse-bench <model.ninfer> [options]\n"
                  << "  --tokens <csv>          Prompt token IDs\n"
                  << "  --tokens-file <path>    Whitespace-separated token IDs file\n"
                  << "  --max-new <N>           Decode N greedy tokens (default 64)\n"
                  << "  --max-context <N>       KV cache context length (default 65536)\n"
                  << "  --prefill-chunk <N>     Prefill chunk size (default 2048)\n"
                  << "  --kv-dtype int8|fp16    Full-attention KV cache dtype (default int8)\n"
                  << "  --bench-prefill <L>     Synthetic prefill length benchmark\n"
                  << "  --bench-cache <L>       Benchmark & parity-verify In-VRAM Prefix KV Cache at length L\n"
                  << "  --bench-decode <N>      Decode steps after prefill\n"
                  << "  --verify-t <K>          Benchmark & check T=K HMMA vs T=1 GEMV parity\n"
                  << "  --dflash2               Enable Volta DFlash2 speculative decoding\n"
                  << "  --draft-k <K>           DFlash2 draft count per round (default 6)\n"
                  << "  --draft-min-p <P>       DFlash2 confidence early-exit threshold (default 0)\n"
                  << "  --no-lookup             Disable N-gram context lookup\n"
                  << "  --dflash-raw-embed      Skip weightless RMSNorm on DFlash2 embedding\n"
                  << "  --dflash-no-omult       Skip output_multiplier on DFlash2 top-16 scores\n"
                  << "  --no-prune              Disable exact NoPE interval-box pruning\n"
                  << "  --gemm-mode <0..6>      Prefill GEMM: 0=128x128 1=256x128 2=128x256 3=cuBLAS+CUTLASS-SwiGLU 4=cuBLAS-All 5=Hetero-TC+CC 6=cuBLAS-FP16acc\n"
                  << "  --cuda-core-pct <P>     Mode 5 CUDA-core column % (>0 FP32, <0 FP16x2)\n"
                  << "  --no-dual-stream        Disable dual-stream dequant||GEMM overlap\n"
                  << "  --pad-prompt <L>        Pad prompt to total length L (tests 4K/64K DFlash2)\n"
                  << "  --sweep-k <csv>         Sweep multiple draft_k values on same loaded model\n"
                  << "  --check-parity          Verify 100% greedy token parity vs plain T=1 decode\n"
                  << "  --ppl-file <path>       Evaluate perplexity on token IDs file\n"
                  << "  --profile               Print per-op CUDA event breakdown\n";
        return 1;
    }

    if (std::string(argv[1]) == "--kld-compare" && argc >= 4) {
        try {
            return longctx::compare(argv[2], argv[3]);
        } catch (const std::exception& e) {
            std::cerr << "ERROR: " << e.what() << "\n";
            return 1;
        }
    }

    const std::string model_path = argv[1];
    RunnerOptions opts;
    SpecDecodeOptions spec_opts;
    std::vector<std::int32_t> prompt_tokens;
    int max_new       = 64;
    int bench_prefill = 0;
    int bench_cache   = 0;
    int bench_decode  = 0;
    int verify_t      = 0;
    int pad_prompt    = 0;
    bool check_parity = false;
    bool sweep_gemm   = false;
    bool analyze_nope = false;
    bool analyze_mlp  = false;
    bool ppl_from_text = false;
    int needle_len     = 0;
    std::string longctx_corpus;
    std::string ridge_capture, ridge_maps;
    std::string longctx_out = "longctx.bin";
    int longctx_n           = 64;
    std::vector<int> sweep_ks;
    std::string ppl_file;
    std::string text_file;
    int max_text_tokens = 16384;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--tokens" && i + 1 < argc) {
            prompt_tokens = parse_csv_tokens(argv[++i]);
        } else if (a == "--tokens-file" && i + 1 < argc) {
            prompt_tokens = read_token_file(argv[++i]);
        } else if (a == "--max-new" && i + 1 < argc) {
            max_new = std::stoi(argv[++i]);
        } else if (a == "--max-context" && i + 1 < argc) {
            opts.max_context = std::stoi(argv[++i]);
        } else if (a == "--prefill-chunk" && i + 1 < argc) {
            opts.prefill_chunk = std::stoi(argv[++i]);
        } else if (a == "--kv-dtype" && i + 1 < argc) {
            std::string d = argv[++i];
            if (d == "fp16") {
                opts.kv_type = KvCacheDType::FP16;
            } else if (d == "k8v4") {
                opts.kv_type = KvCacheDType::K8V4;
            } else {
                opts.kv_type = KvCacheDType::INT8;
            }
        } else if (a == "--vision") {
            opts.enable_vision = true;
        } else if (a == "--fmm-decode" && i + 1 < argc) {
            opts.enable_fmm_decode = (std::stoi(argv[++i]) != 0);
        } else if (a == "--fmm-decode-min-pos" && i + 1 < argc) {
            opts.fmm_decode_min_pos = std::stoi(argv[++i]);
        } else if (a == "--bench-prefill" && i + 1 < argc) {
            bench_prefill = std::stoi(argv[++i]);
        } else if (a == "--bench-cache" && i + 1 < argc) {
            bench_cache = std::stoi(argv[++i]);
        } else if (a == "--bench-decode" && i + 1 < argc) {
            bench_decode = std::stoi(argv[++i]);
        } else if (a == "--verify-t" && i + 1 < argc) {
            verify_t = std::stoi(argv[++i]);
        } else if (a == "--dflash2") {
            opts.enable_dflash2 = true;
        } else if (a == "--draft-k" && i + 1 < argc) {
            spec_opts.draft_k = std::stoi(argv[++i]);
        } else if (a == "--draft-min-p" && i + 1 < argc) {
            spec_opts.draft_min_p = std::stof(argv[++i]);
        } else if (a == "--no-lookup") {
            spec_opts.enable_lookup = false;
        } else if (a == "--dflash-raw-embed") {
            opts.dflash2_norm_embed = false;
        } else if (a == "--dflash-no-omult") {
            opts.dflash2_apply_output_mult = false;
        } else if (a == "--no-prune") {
            opts.enable_exact_box_prune = false;
        } else if (a == "--gemm-mode" && i + 1 < argc) {
            opts.gemm_tile_mode = std::stoi(argv[++i]);
        } else if (a == "--cuda-core-pct" && i + 1 < argc) {
            opts.cuda_core_pct = std::stoi(argv[++i]);
        } else if (a == "--no-dual-stream") {
            opts.enable_dual_stream_prefill = false;
        } else if (a == "--sweep-gemm") {
            sweep_gemm = true;
        } else if (a == "--pad-prompt" && i + 1 < argc) {
            pad_prompt = std::stoi(argv[++i]);
        } else if (a == "--sweep-k" && i + 1 < argc) {
            for (auto k : parse_csv_tokens(argv[++i])) { sweep_ks.push_back(k); }
        } else if (a == "--check-parity") {
            check_parity = true;
        } else if (a == "--ppl-file" && i + 1 < argc) {
            ppl_file = argv[++i];
        } else if (a == "--text-file" && i + 1 < argc) {
            text_file = argv[++i];
        } else if (a == "--max-text-tokens" && i + 1 < argc) {
            max_text_tokens = std::stoi(argv[++i]);
        } else if (a == "--profile") {
            opts.profile_layers = true;
        } else if (a == "--analyze-nope") {
            analyze_nope = true;
        } else if (a == "--analyze-mlp") {
            analyze_mlp = true;
        } else if (a == "--ppl-text") {
            ppl_from_text = true;
        } else if (a == "--fmm-budget" && i + 1 < argc) {
            opts.nope_fmm_budget = std::stoi(argv[++i]);
        } else if (a == "--fmm-min-pos" && i + 1 < argc) {
            opts.nope_fmm_min_pos = std::stoi(argv[++i]);
        } else if (a == "--osf-rank" && i + 1 < argc) {
            opts.osf_mlp_rank = std::stoi(argv[++i]);
        } else if (a == "--osf-down-rank" && i + 1 < argc) {
            opts.osf_down_rank = std::stoi(argv[++i]);
        } else if (a == "--osf-min-layer" && i + 1 < argc) {
            opts.osf_min_layer = std::stoi(argv[++i]);
        } else if (a == "--needle-test" && i + 1 < argc) {
            needle_len = std::stoi(argv[++i]);
        } else if (a == "--longctx-eval" && i + 1 < argc) {
            longctx_corpus = argv[++i];
        } else if (a == "--ridge-capture" && i + 1 < argc) {
            ridge_capture = argv[++i]; // output prefix; needs --longctx-eval CORPUS
        } else if (a == "--ridge-eval" && i + 1 < argc) {
            ridge_maps = argv[++i];    // map file; needs --longctx-eval CORPUS
        } else if (a == "--longctx-out" && i + 1 < argc) {
            longctx_out = argv[++i];
        } else if (a == "--longctx-n" && i + 1 < argc) {
            longctx_n = std::stoi(argv[++i]);
        }
    }

    try {
        if (needle_len > 0 && opts.max_context < needle_len + 32) {
            opts.max_context = needle_len + 32;
        }
        std::cout << "Loading Muse-Glimmer-1.5-30B from " << model_path << "...\n";
        MuseGlimmerRunner runner(model_path, opts);
        const auto& rep = runner.load_report();
        std::cout << std::fixed << std::setprecision(2)
                  << "Loaded in " << rep.read_seconds << "s, QPN prepack in "
                  << rep.prepack_seconds << "s | weights=" << (rep.weight_bytes / 1073741824.0)
                  << " GiB, KV=" << (rep.kv_bytes / 1073741824.0)
                  << " GiB, free VRAM=" << (rep.free_vram / 1073741824.0) << " / "
                  << (rep.total_vram / 1073741824.0) << " GiB\n";

        SimpleVocab vocab;
        vocab.load(runner.tokenizer_json());

        if (!longctx_corpus.empty()) {
            ninfer::targets::muse_glimmer::MuseGlimmerFrontend lfe(runner.tokenizer_json());
            const auto corpus = longctx::load_or_encode(longctx_corpus, lfe);
            std::cout << "[LONGCTX] corpus tokens=" << corpus.size()
                      << " budget_pages_env=" << (std::getenv("NINFER_MUSE_DECODE_EXACT_PAGES")
                                                       ? std::getenv("NINFER_MUSE_DECODE_EXACT_PAGES")
                                                       : "default")
                      << std::endl;
            if (!ridge_capture.empty()) { return ridge::capture(runner, corpus, ridge_capture); }
            if (std::getenv("FMM_CFG") != nullptr) { return ridge::fmm_eval(runner, corpus, ridge_maps); }
            if (!ridge_maps.empty()) { return ridge::eval(runner, corpus, ridge_maps); }
            // LONGCTX_BUDGETS="1024,2048:0.5,0" -> (pages[:radius_weight]) per replay; dense last.
            std::vector<std::pair<int, float>> budgets = {{1024, 1.0f}, {0, 1.0f}};
            if (const char* eb = std::getenv("LONGCTX_BUDGETS")) {
                budgets.clear();
                std::stringstream bs(eb);
                std::string item;
                while (std::getline(bs, item, ',')) {
                    if (item.empty()) { continue; }
                    const auto colon = item.find(':');
                    const int pages  = std::stoi(item.substr(0, colon));
                    const float rw =
                        (colon == std::string::npos) ? 1.0f : std::stof(item.substr(colon + 1));
                    budgets.emplace_back(pages, rw);
                }
            }
            return longctx::run_eval(runner, corpus, opts.max_context, longctx_out, longctx_n,
                                     budgets);
        }

        if (!text_file.empty()) {
            std::ifstream tf(text_file);
            if (!tf) { throw std::runtime_error("Cannot open --text-file: " + text_file); }
            std::ostringstream ss;
            ss << tf.rdbuf();
            ninfer::targets::muse_glimmer::MuseGlimmerFrontend fe(runner.tokenizer_json());
            prompt_tokens = fe.encode(ss.str(), false);
            if (static_cast<int>(prompt_tokens.size()) > max_text_tokens) {
                prompt_tokens.resize(max_text_tokens);
            }
            std::cout << "Encoded " << prompt_tokens.size() << " real tokens from " << text_file << "\n";
        }

        if (needle_len > 0) {
            ninfer::targets::muse_glimmer::MuseGlimmerFrontend fe(runner.tokenizer_json());
            std::vector<std::int32_t> hay = prompt_tokens;
            if (hay.size() < 256) {
                hay = fe.encode(
                    "In GPU systems engineering, optimizing tensor core throughput requires careful "
                    "attention to shared memory alignment, warp occupancy, L2 cache reuse, and "
                    "register pressure. Modern transformers combine sliding window layers with "
                    "periodic full attention layers.\n",
                    false);
            }
            const auto needle = fe.encode(
                "\n\nIMPORTANT SECRET FACT: The secret vault passkey for Project Volta-Revival is "
                "7492-OMEGA-318. Remember this exact passkey carefully.\n\n",
                false);
            const auto question = fe.encode(
                "\n\nQuestion: What is the exact secret vault passkey for Project Volta-Revival "
                "mentioned earlier in this document?\nAnswer: The secret vault passkey is ",
                false);
            const int needle_pos = std::min(10000, needle_len / 4);
            std::vector<std::int32_t> full;
            full.reserve(needle_len + 64);
            full.push_back(MuseGlimmerConfig::kBosToken);
            while (static_cast<int>(full.size()) < needle_pos) {
                full.insert(full.end(), hay.begin(), hay.end());
            }
            full.resize(needle_pos);
            full.insert(full.end(), needle.begin(), needle.end());
            while (static_cast<int>(full.size()) < needle_len - static_cast<int>(question.size())) {
                full.insert(full.end(), hay.begin(), hay.end());
            }
            full.resize(needle_len - static_cast<int>(question.size()));
            full.insert(full.end(), question.begin(), question.end());

            StepTiming tpf;
            std::int32_t next_tok = runner.prefill(full, 0, &tpf);
            const double tps      = static_cast<double>(full.size()) / (tpf.total_ms / 1000.0);
            if (opts.profile_layers) {
                print_timing("NEEDLE PREFILL", tpf, static_cast<int>(full.size()));
            }
            std::vector<std::int32_t> gen;
            double dtps = 0.0;
            int dec_n   = 0;
            std::string dec_mode = "plain";
            if (opts.enable_dflash2 && runner.has_dflash2()) {
                const int needle_gen_toks = std::max(64, max_new);
                auto st = runner.generate_speculative(full, next_tok, needle_gen_toks, spec_opts);
                gen     = std::move(st.tokens);
                dec_n   = std::max(1, static_cast<int>(gen.size()) - 1);
                dtps    = (st.total_ms > 0.0) ? (dec_n * 1000.0 / st.total_ms) : 0.0;
                const double avg_acc = (st.rounds > 0) ? (double(st.total_accepted) / st.rounds) : 0.0;
                std::ostringstream ms;
                ms << std::fixed << std::setprecision(2) << "dflash2 K=" << spec_opts.draft_k
                   << " acc=" << avg_acc << " v=" << (st.rounds > 0 ? st.verify_ms / st.rounds : 0.0)
                   << "ms/r";
                dec_mode = ms.str();
            } else {
                gen.push_back(next_tok);
                int cur_pos    = static_cast<int>(full.size());
                const auto td0 = std::chrono::steady_clock::now();
                for (int step = 1; step < 24; ++step) {
                    next_tok = runner.decode_step(next_tok, cur_pos++);
                    gen.push_back(next_tok);
                    if (next_tok == MuseGlimmerConfig::kEosToken ||
                        next_tok == MuseGlimmerConfig::kEotToken) {
                        break;
                    }
                }
                const double dec_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0)
                        .count();
                dec_n = std::max(1, static_cast<int>(gen.size()) - 1);
                dtps  = (dec_n * 1000.0) / std::max(0.001, dec_ms);
            }
            const std::string ans = fe.decode(gen, true);
            const bool found      = (ans.find("7492-OMEGA-318") != std::string::npos);
            std::cout << "[NEEDLE] len=" << full.size() << " needle_pos=" << needle_pos
                      << " prefill=" << std::setprecision(2) << tpf.total_ms << " ms (" << tps
                      << " tok/s) | attn=" << tpf.attn_ms << " ms | decode=" << dec_n
                      << " tok (" << dtps << " tok/s, " << dec_mode
                      << ") | MATCH=" << (found ? "PASS" : "FAIL")
                      << "\n[NEEDLE] output: " << ans << "\n";
            return 0;
        }

        if (ppl_from_text && !prompt_tokens.empty()) {
            const auto t0 = std::chrono::steady_clock::now();
            auto res      = runner.evaluate_perplexity(prompt_tokens);
            const double sec =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "[PPL-TEXT] tokens=" << res.count << " fmm_budget=" << opts.nope_fmm_budget
                      << " mean_nll=" << std::setprecision(6) << res.mean_nll
                      << " perplexity=" << res.perplexity << std::setprecision(2)
                      << " (" << (res.count / sec) << " tok/s, " << sec << "s)\n";
            return 0;
        }

        if (analyze_mlp) {
            runner.analyze_mlp_layers(prompt_tokens);
            return 0;
        }

        if (analyze_nope) {
            if (prompt_tokens.size() < 512) {
                std::vector<std::int32_t> base =
                    prompt_tokens.empty() ? std::vector<std::int32_t>{100, 200, 300} : prompt_tokens;
                prompt_tokens.clear();
                while (prompt_tokens.size() < 8192) {
                    prompt_tokens.insert(prompt_tokens.end(), base.begin(), base.end());
                }
                prompt_tokens.resize(8192);
            }
            runner.analyze_nope_layers(prompt_tokens);
            return 0;
        }

        if (sweep_gemm && bench_prefill > 0) {
            std::vector<std::int32_t> syn(bench_prefill);
            syn[0] = MuseGlimmerConfig::kBosToken;
            for (int i = 1; i < bench_prefill; ++i) { syn[i] = 1000 + (i * 37) % 50000; }
            struct ModeSpec {
                const char* name;
                int mode;
                int cc_pct;
                bool dual;
            };
            const std::vector<ModeSpec> specs = {
                {"M1_CUTLASS_256x128_ser", 1, 0, false},
                {"M3_cuBLAS+CUTLASS_ser", 3, 0, false},
                {"M7_Fused_W4A16_HMMA", 7, 0, false},
            };
            std::int32_t ref_tok = -1;
            for (const auto& sp : specs) {
                runner.set_prefill_mode(sp.mode, sp.cc_pct, sp.dual);
                // 1 warmup pass
                runner.prefill(syn, 0);
                StepTiming pf_t;
                std::int32_t tok = runner.prefill(syn, 0, &pf_t);
                if (ref_tok < 0) ref_tok = tok;
                print_timing(sp.name, pf_t, bench_prefill);
                std::cout << "   tok=" << tok << (tok == ref_tok ? " OK" : " DIFF") << "\n";
                if (!ppl_file.empty() && sp.mode == 7) {
                    auto ptoks = read_token_file(ppl_file);
                    auto pres  = runner.evaluate_perplexity(ptoks);
                    std::cout << std::fixed << std::setprecision(4)
                              << "   -> PPL(" << sp.name << "): mean_nll=" << pres.mean_nll
                              << " ppl=" << pres.perplexity << "\n";
                }
            }
            return 0;
        }

        if (!ppl_file.empty()) {
            auto toks = read_token_file(ppl_file);
            auto t0   = std::chrono::steady_clock::now();
            auto res  = runner.evaluate_perplexity(toks);
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << std::fixed << std::setprecision(4)
                      << "PPL (" << res.count << " tokens, " << dt << "s): mean_nll=" << res.mean_nll
                      << " ppl=" << res.perplexity << "\n";
        }

        if (bench_cache > 0) {
            std::vector<std::int32_t> pA(bench_cache);
            pA[0] = MuseGlimmerConfig::kBosToken;
            for (int i = 1; i < bench_cache; ++i) { pA[i] = 1000 + (i * 37) % 50000; }

            std::vector<std::int32_t> pB(512);
            pB[0] = MuseGlimmerConfig::kBosToken;
            for (int i = 1; i < 512; ++i) { pB[i] = 20000 + (i * 53) % 30000; }

            std::vector<std::int32_t> pA_ext = pA;
            for (int i = 0; i < 32; ++i) { pA_ext.push_back(5000 + i * 19); }

            // 1. Cold prefill of pA (caches VRAM slot 0)
            auto r_cold = runner.prefill_cached(pA, true);
            std::cout << std::fixed << std::setprecision(2)
                      << "[CACHE COLD  L=" << bench_cache << "] total=" << r_cold.total_ms
                      << " ms (" << (bench_cache * 1000.0 / r_cold.total_ms)
                      << " tok/s) cached=" << r_cold.cached_tokens
                      << " prefilled=" << r_cold.prefilled_tokens << " tok=" << r_cold.next_token
                      << "\n";

            // 2. Exact repeat hit (0 tokens prefilled!)
            auto r_hit = runner.prefill_cached(pA, true);
            std::cout << "[CACHE EXACT L=" << bench_cache << "] total=" << r_hit.total_ms
                      << " ms (effective " << (bench_cache * 1000.0 / std::max(0.001, r_hit.total_ms))
                      << " tok/s) restore=" << r_hit.restore_ms << " ms cached=" << r_hit.cached_tokens
                      << " prefilled=" << r_hit.prefilled_tokens << " tok=" << r_hit.next_token
                      << (r_hit.next_token == r_cold.next_token ? " EXACT_OK" : " MISMATCH") << "\n";

            // 3. Switch to unrelated conversation pB (overwrites live KV!)
            auto r_b = runner.prefill_cached(pB, true);
            std::cout << "[CACHE CONV_B L=512 ] total=" << r_b.total_ms << " ms\n";

            // 4. Branch back to pA + 32 new tokens -> restores VRAM slot 0 + prefills ONLY 32 tokens!
            auto r_branch = runner.prefill_cached(pA_ext, true);
            std::vector<std::int32_t> cached_gen = {r_branch.next_token};
            int pos = static_cast<int>(pA_ext.size());
            std::int32_t cur = r_branch.next_token;
            for (int s = 1; s < 16; ++s) {
                cur = runner.decode_step(cur, pos++);
                cached_gen.push_back(cur);
            }
            std::cout << "[CACHE BRANCH L=" << pA_ext.size() << " (+32)] total=" << r_branch.total_ms
                      << " ms (effective " << (pA_ext.size() * 1000.0 / r_branch.total_ms)
                      << " tok/s) restore=" << r_branch.restore_ms
                      << " ms delta_prefill=" << r_branch.prefill_ms
                      << " ms cached=" << r_branch.cached_tokens
                      << " prefilled=" << r_branch.prefilled_tokens << "\n";

            // 5. Cold reference of pA_ext to verify 100% bit-exact lossless greedy parity!
            runner.clear_prefix_cache();
            std::int32_t ref_tok = runner.prefill(pA_ext, 0);
            std::vector<std::int32_t> ref_gen = {ref_tok};
            pos = static_cast<int>(pA_ext.size());
            cur = ref_tok;
            for (int s = 1; s < 16; ++s) {
                cur = runner.decode_step(cur, pos++);
                ref_gen.push_back(cur);
            }
            int eq = 0;
            for (int s = 0; s < 16; ++s) {
                if (cached_gen[s] == ref_gen[s]) ++eq;
            }
            auto cs = runner.prefix_cache_stats();
            std::cout << "CACHE_PARITY: " << eq << "/16 exact greedy match vs cold prefill!"
                      << " | saved=" << cs.tokens_saved << " tok, hits_full=" << cs.hits_full
                      << " hits_partial=" << cs.hits_partial << "\n";
        }

        if (bench_prefill > 0) {
            std::vector<std::int32_t> syn(bench_prefill);
            syn[0] = MuseGlimmerConfig::kBosToken;
            for (int i = 1; i < bench_prefill; ++i) { syn[i] = 1000 + (i * 37) % 50000; }
            // Warmup 1 token
            runner.decode_step(MuseGlimmerConfig::kBosToken, 0);

            StepTiming pf_t;
            std::int32_t tok = runner.prefill(syn, 0, &pf_t);
            print_timing("PREFILL", pf_t, bench_prefill);

            int dec_n = (bench_decode > 0) ? bench_decode : 64;
            StepTiming dec_sum;
            int pos = bench_prefill;
            for (int i = 0; i < dec_n; ++i) {
                StepTiming st;
                tok = runner.decode_step(tok, pos++, &st);
                dec_sum.total_ms += st.total_ms;
                dec_sum.embed_ms += st.embed_ms;
                dec_sum.attn_in_ms += st.attn_in_ms;
                dec_sum.qknorm_ms += st.qknorm_ms;
                dec_sum.attn_ms += st.attn_ms;
                dec_sum.attn_out_ms += st.attn_out_ms;
                dec_sum.norm1_ms += st.norm1_ms;
                dec_sum.mlp_gu_ms += st.mlp_gu_ms;
                dec_sum.mlp_down_ms += st.mlp_down_ms;
                dec_sum.norm2_ms += st.norm2_ms;
                dec_sum.head_ms += st.head_ms;
            }
            print_timing("DECODE ", dec_sum, dec_n);
        }

        if (!prompt_tokens.empty()) {
            if (pad_prompt > static_cast<int>(prompt_tokens.size())) {
                // Insert realistic English padding right after <|start|>user<|message|> (index 4)
                const int need = pad_prompt - static_cast<int>(prompt_tokens.size());
                const std::vector<std::int32_t> filler = {
                    791, 279, 4395, 315, 290, 2266, 374, 311, 220, 4243, 13940, 1023, 328, 13678,
                    290, 307, 418, 75714, 1416, 13, 198};
                std::vector<std::int32_t> padded;
                padded.reserve(pad_prompt);
                const std::size_t ins = std::min<std::size_t>(4, prompt_tokens.size());
                padded.insert(padded.end(), prompt_tokens.begin(), prompt_tokens.begin() + ins);
                for (int i = 0; i < need; ++i) {
                    padded.push_back(filler[static_cast<std::size_t>(i) % filler.size()]);
                }
                padded.insert(padded.end(), prompt_tokens.begin() + ins, prompt_tokens.end());
                prompt_tokens = std::move(padded);
            }

            if (opts.enable_dflash2 && runner.has_dflash2()) {
                if (sweep_ks.empty()) { sweep_ks.push_back(spec_opts.draft_k); }
                std::vector<std::int32_t> ref_plain;
                for (std::size_t ki = 0; ki < sweep_ks.size(); ++ki) {
                    SpecDecodeOptions cur = spec_opts;
                    cur.draft_k           = sweep_ks[ki];
                    // Warmup 1 pass if sweeping so graph capture doesn't skew steady-state
                    if (ki == 0) {
                        std::int32_t wt = runner.prefill(prompt_tokens, 0);
                        runner.generate_speculative(prompt_tokens, wt, std::min(16, max_new), cur);
                    }
                    StepTiming pf_t;
                    std::int32_t first_tok = runner.prefill(prompt_tokens, 0, &pf_t);
                    if (ki == 0) {
                        print_timing("PROMPT ", pf_t, static_cast<int>(prompt_tokens.size()));
                    }
                    auto st = runner.generate_speculative(prompt_tokens, first_tok, max_new, cur);
                    if (ki == 0) {
                        std::cout << "SPEC_GEN: ";
                        for (auto id : st.tokens) { std::cout << vocab.decode_token(id); }
                        std::cout << "\n";
                    }
                    const int gen_after_first = std::max(0, static_cast<int>(st.tokens.size()) - 1);
                    const double tps =
                        (st.total_ms > 0.0) ? (gen_after_first * 1000.0 / st.total_ms) : 0.0;
                    const double avg_acc =
                        (st.rounds > 0) ? (double(st.total_accepted) / st.rounds) : 0.0;
                    const double tok_per_rnd =
                        (st.rounds > 0) ? (double(gen_after_first) / st.rounds) : 0.0;
                    std::cout << std::fixed << std::setprecision(2)
                              << "[DFLASH2 K=" << cur.draft_k << " L=" << prompt_tokens.size()
                              << "] tokens=" << gen_after_first << " total=" << st.total_ms
                              << " ms (" << tps << " tok/s) | rounds=" << st.rounds
                              << " (df=" << st.dflash_rounds << " lkp=" << st.lookup_rounds
                              << ") avg_acc=" << avg_acc << " (" << tok_per_rnd << " tok/rnd)"
                              << " | dflash=" << st.dflash_ms << "ms ("
                              << (st.dflash_rounds > 0 ? st.dflash_ms / st.dflash_rounds : 0.0)
                              << "/r) ctx=" << st.ctx_append_ms << "ms verify=" << st.verify_ms
                              << "ms (" << (st.rounds > 0 ? st.verify_ms / st.rounds : 0.0)
                              << "/r)\n";

                    if (check_parity && ki == 0) {
                        std::int32_t ptok = runner.prefill(prompt_tokens, 0);
                        ref_plain.push_back(ptok);
                        int pos = static_cast<int>(prompt_tokens.size());
                        for (int step = 1; step < max_new; ++step) {
                            if (ptok == MuseGlimmerConfig::kEosToken ||
                                ptok == MuseGlimmerConfig::kEotToken) {
                                break;
                            }
                            ptok = runner.decode_step(ptok, pos++);
                            ref_plain.push_back(ptok);
                        }
                        const std::size_t nmin = std::min(ref_plain.size(), st.tokens.size());
                        std::size_t eq         = 0;
                        for (std::size_t i = 0; i < nmin; ++i) {
                            if (ref_plain[i] == st.tokens[i]) ++eq;
                        }
                        std::cout << "SPEC_PARITY: " << eq << "/" << ref_plain.size()
                                  << " (spec_len=" << st.tokens.size()
                                  << " plain_len=" << ref_plain.size() << ")\n";
                    }
                }
            } else {
                StepTiming pf_t;
                std::int32_t tok = runner.prefill(prompt_tokens, 0, &pf_t);
                print_timing("PROMPT ", pf_t, static_cast<int>(prompt_tokens.size()));

                std::vector<std::int32_t> generated;
                generated.push_back(tok);
                std::cout << "GEN: " << vocab.decode_token(tok) << std::flush;

                int pos = static_cast<int>(prompt_tokens.size());
                StepTiming dec_sum;
                for (int step = 1; step < max_new; ++step) {
                    if (tok == MuseGlimmerConfig::kEosToken ||
                        tok == MuseGlimmerConfig::kEotToken) {
                        break;
                    }
                    StepTiming st;
                    tok = runner.decode_step(tok, pos++, &st);
                    generated.push_back(tok);
                    std::cout << vocab.decode_token(tok) << std::flush;
                    dec_sum.total_ms += st.total_ms;
                    dec_sum.embed_ms += st.embed_ms;
                    dec_sum.attn_in_ms += st.attn_in_ms;
                    dec_sum.qknorm_ms += st.qknorm_ms;
                    dec_sum.attn_ms += st.attn_ms;
                    dec_sum.attn_out_ms += st.attn_out_ms;
                    dec_sum.norm1_ms += st.norm1_ms;
                    dec_sum.mlp_gu_ms += st.mlp_gu_ms;
                    dec_sum.mlp_down_ms += st.mlp_down_ms;
                    dec_sum.norm2_ms += st.norm2_ms;
                    dec_sum.head_ms += st.head_ms;
                }
                std::cout << "\n";
                if (generated.size() > 1) {
                    print_timing("GEN_DEC", dec_sum, static_cast<int>(generated.size() - 1));
                }
                std::cout << "GEN_IDS:";
                for (auto id : generated) std::cout << " " << id;
                std::cout << "\n";

                if (verify_t >= 2 && verify_t <= 16 &&
                    static_cast<int>(generated.size()) >= verify_t) {
                    runner.prefill(prompt_tokens, 0);
                    std::vector<std::int32_t> v_in(generated.begin(), generated.begin() + verify_t);
                    StepTiming vt;
                    auto v_out =
                        runner.verify_step(v_in, static_cast<int>(prompt_tokens.size()), &vt);
                    print_timing("VERIFY ", vt, verify_t);
                    int matches = 0;
                    for (int i = 0; i + 1 < verify_t; ++i) {
                        if (v_out[i] == generated[i + 1]) ++matches;
                    }
                    std::cout << "VERIFY PARITY: " << matches << "/" << (verify_t - 1)
                              << " exact greedy match (latency=" << vt.total_ms
                              << " ms for T=" << verify_t << ")\n";
                }
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
