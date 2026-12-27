#include "targets/muse_glimmer/muse_glimmer_frontend.h"

#include "media/decode/decode.h"
#include "targets/muse_glimmer/muse_glimmer_engine.h"
#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ninfer::targets::muse_glimmer {
namespace {

using Json        = nlohmann::json;
using OrderedJson = nlohmann::ordered_json;
namespace uni     = ninfer::text::unicode_internal;

// GPT-2 ByteLevel bijection: raw byte 0..255 <-> Unicode codepoint.
struct ByteLevelTables {
    std::array<std::string, 256> byte_to_utf8;
    std::unordered_map<std::uint32_t, std::uint8_t> cp_to_byte;

    ByteLevelTables() {
        std::vector<int> bs;
        for (int c = '!'; c <= '~'; ++c) bs.push_back(c);
        for (int c = 0xA1; c <= 0xAC; ++c) bs.push_back(c);
        for (int c = 0xAE; c <= 0xFF; ++c) bs.push_back(c);
        std::vector<int> cs = bs;
        int n               = 0;
        for (int b = 0; b < 256; ++b) {
            if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
                bs.push_back(b);
                cs.push_back(256 + n);
                ++n;
            }
        }
        for (std::size_t i = 0; i < bs.size(); ++i) {
            const auto b  = static_cast<std::uint8_t>(bs[i]);
            const auto cp = static_cast<std::uint32_t>(cs[i]);
            byte_to_utf8[b] = uni::codepoint_to_utf8(static_cast<std::int32_t>(cp));
            cp_to_byte[cp]  = b;
        }
    }
};

const ByteLevelTables& byte_level_tables() {
    static const ByteLevelTables tbl;
    return tbl;
}

std::string decode_bytelevel_piece(std::string_view piece) {
    const auto& tbl = byte_level_tables();
    std::string out;
    out.reserve(piece.size());
    std::size_t i = 0;
    while (i < piece.size()) {
        const auto span = uni::utf8_codepoint_at(piece, i, "muse_glimmer_vocab");
        auto it         = tbl.cp_to_byte.find(static_cast<std::uint32_t>(span.value));
        if (it != tbl.cp_to_byte.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out.append(piece.substr(span.offset, span.length));
        }
        i = span.offset + span.length;
    }
    return out;
}

// Case-insensitive contraction suffix matcher: 's|'t|'re|'ve|'m|'ll|'d
std::size_t match_contraction(const std::vector<uni::CodepointSpan>& cps, std::size_t pos) {
    if (pos + 1 >= cps.size() || cps[pos].value != '\'') { return 0; }
    auto low = [](std::int32_t c) -> std::int32_t {
        return (c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c;
    };
    const std::int32_t c1 = low(cps[pos + 1].value);
    if (pos + 2 < cps.size()) {
        const std::int32_t c2 = low(cps[pos + 2].value);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
            return 3;
        }
    }
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') { return 2; }
    return 0;
}

bool is_word_letter(std::int32_t cp) noexcept { return uni::is_letter(cp) || uni::is_mark(cp); }
bool is_cr_lf(std::int32_t cp) noexcept { return cp == '\r' || cp == '\n'; }

// Exact Llama-4 / o200k Unicode pre-tokenizer matching Muse-Glimmer's tokenizer.json regex.
std::vector<std::pair<std::size_t, std::size_t>> pretokenize_spans(std::string_view text) {
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    if (text.empty()) { return spans; }
    const auto cps     = uni::utf8_codepoints(text, "muse_glimmer_pretokenize");
    const std::size_t n = cps.size();
    std::size_t i      = 0;

    auto push_span = [&](std::size_t b_idx, std::size_t e_idx) {
        const std::size_t byte_b = cps[b_idx].offset;
        const std::size_t byte_e = cps[e_idx - 1].offset + cps[e_idx - 1].length;
        spans.emplace_back(byte_b, byte_e);
    };

    while (i < n) {
        const std::int32_t c0 = cps[i].value;

        // Branch 1 & 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
        if (is_word_letter(c0)) {
            std::size_t j = i + 1;
            while (j < n && is_word_letter(cps[j].value)) { ++j; }
            j += match_contraction(cps, j);
            push_span(i, j);
            i = j;
            continue;
        }
        if (!is_cr_lf(c0) && !uni::is_number(c0) && i + 1 < n && is_word_letter(cps[i + 1].value)) {
            std::size_t j = i + 2;
            while (j < n && is_word_letter(cps[j].value)) { ++j; }
            j += match_contraction(cps, j);
            push_span(i, j);
            i = j;
            continue;
        }

        // Branch 3: \p{N}{1,3}
        if (uni::is_number(c0)) {
            std::size_t j = i + 1;
            while (j < n && j < i + 3 && uni::is_number(cps[j].value)) { ++j; }
            push_span(i, j);
            i = j;
            continue;
        }

        // Branch 4: ' '?[^\s\p{L}\p{N}]+[\r\n/]*
        auto is_punct = [](std::int32_t c) noexcept {
            return !uni::is_whitespace(c) && !uni::is_letter(c) && !uni::is_number(c);
        };
        if (is_punct(c0) || (c0 == ' ' && i + 1 < n && is_punct(cps[i + 1].value))) {
            std::size_t j = (c0 == ' ') ? (i + 2) : (i + 1);
            while (j < n && is_punct(cps[j].value)) { ++j; }
            while (j < n && (is_cr_lf(cps[j].value) || cps[j].value == '/')) { ++j; }
            push_span(i, j);
            i = j;
            continue;
        }

        // Branch 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+
        if (uni::is_whitespace(c0)) {
            std::size_t j = i;
            std::size_t last_nl = std::string::npos;
            while (j < n && uni::is_whitespace(cps[j].value)) {
                if (is_cr_lf(cps[j].value)) { last_nl = j; }
                ++j;
            }
            if (last_nl != std::string::npos) {
                push_span(i, last_nl + 1);
                i = last_nl + 1;
                continue;
            }
            // No newlines in this whitespace run: if followed by non-whitespace and len > 1,
            // leave the last space attached to the following token (matches \s+(?!\S)).
            if (j < n && j > i + 1) {
                push_span(i, j - 1);
                i = j - 1;
            } else {
                push_span(i, j);
                i = j;
            }
            continue;
        }

        // Fallback single codepoint
        push_span(i, i + 1);
        ++i;
    }
    return spans;
}

std::string replace_all(std::string s, std::string_view from, std::string_view to) {
    if (from.empty()) { return s; }
    std::size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}

std::string escape_text(std::string_view v) {
    std::string s(v);
    s = replace_all(std::move(s), "<|", "< |");
    s = replace_all(std::move(s), "<image>", "< image>");
    s = replace_all(std::move(s), "<video>", "< video>");
    return s;
}

std::string escape_header(std::string_view v) {
    std::string s = escape_text(v);
    s             = replace_all(std::move(s), "\r", " ");
    s             = replace_all(std::move(s), "\n", " ");
    return s;
}

std::string escape_attr(std::string_view v) {
    std::string s = escape_header(v);
    s             = replace_all(std::move(s), "&", "&amp;");
    s             = replace_all(std::move(s), "\"", "&quot;");
    s             = replace_all(std::move(s), "'", "&#39;");
    s             = replace_all(std::move(s), "<", "&lt;");
    s             = replace_all(std::move(s), ">", "&gt;");
    return s;
}

// IEEE-754 float32 -> float16 (round-to-nearest-even) for host patchification.
std::uint16_t float_to_fp16_bits(float f) noexcept {
    std::uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const std::uint32_t sign = (x >> 16) & 0x8000u;
    const int exp            = static_cast<int>((x >> 23) & 0xFFu) - 127;
    std::uint32_t mant       = x & 0x7FFFFFu;
    if (exp > 15) { return static_cast<std::uint16_t>(sign | 0x7BFFu); }
    if (exp < -24) { return static_cast<std::uint16_t>(sign); }
    if (exp < -14) {
        mant |= 0x800000u;
        const int shift = -14 - exp;
        const std::uint32_t m = mant >> (shift + 13);
        return static_cast<std::uint16_t>(sign | m);
    }
    const std::uint32_t h_exp  = static_cast<std::uint32_t>(exp + 15) << 10;
    const std::uint32_t h_mant = (mant + 0x1000u) >> 13;
    return static_cast<std::uint16_t>(sign | (h_exp + h_mant));
}

// Exact HF MuseGlimmerImageProcessor smart_resize(height, width, patch_size=28, max_tokens=4096).
std::pair<int, int> muse_smart_resize(int height, int width, int patch_unit = 28,
                                      int max_tokens = 4096) {
    double ideal_h     = static_cast<double>(height) / static_cast<double>(patch_unit);
    double ideal_w     = static_cast<double>(width) / static_cast<double>(patch_unit);
    const double ratio = (ideal_h > 0.0) ? (ideal_w / ideal_h) : 1.0;
    if (ideal_h * ideal_w > static_cast<double>(max_tokens)) {
        ideal_h = std::sqrt(static_cast<double>(max_tokens) / ratio);
        ideal_w = ideal_h * ratio;
    }
    const int hs[2] = {static_cast<int>(std::floor(ideal_h)), static_cast<int>(std::ceil(ideal_h))};
    const int ws[2] = {static_cast<int>(std::floor(ideal_w)), static_cast<int>(std::ceil(ideal_w))};
    const double orig_ar = static_cast<double>(height) / static_cast<double>(std::max(1, width));
    int best_h = 0, best_w = 0;
    double best_err = 1e30;
    for (int ch : hs) {
        for (int cw : ws) {
            if (ch >= 1 && cw >= 1 && ch * cw <= max_tokens) {
                const double err = std::abs(static_cast<double>(ch) / static_cast<double>(cw) - orig_ar);
                if (err < best_err) {
                    best_err = err;
                    best_h   = ch;
                    best_w   = cw;
                }
            }
        }
    }
    if (best_h == 0) {
        best_h = std::max(1, static_cast<int>(std::lround(ideal_h)));
        best_w = std::max(1, static_cast<int>(std::lround(ideal_w)));
    }
    return {best_h * patch_unit, best_w * patch_unit};
}

inline double lanczos3_kernel(double x) noexcept {
    x = std::abs(x);
    if (x < 1e-8) { return 1.0; }
    if (x >= 3.0) { return 0.0; }
    constexpr double kPi = 3.14159265358979323846;
    const double pix     = kPi * x;
    return (std::sin(pix) / pix) * (std::sin(pix / 3.0) / (pix / 3.0));
}

// High-quality separable Lanczos-3 antialiased RGB resize matching PIL LANCZOS.
std::vector<float> resize_rgb_lanczos3(const ninfer::media::decode::Image& img, int dst_h,
                                       int dst_w) {
    const int src_h = img.height;
    const int src_w = img.width;
    std::vector<float> tmp(static_cast<std::size_t>(src_h) * dst_w * 3, 0.0f);

    // Horizontal pass: src[src_h, src_w, 3] -> tmp[src_h, dst_w, 3]
    {
        const double scale  = static_cast<double>(src_w) / static_cast<double>(dst_w);
        const double filter = std::max(1.0, scale);
        const double radius = 3.0 * filter;
        std::vector<int> k_start(dst_w), k_len(dst_w);
        std::vector<std::vector<double>> weights(dst_w);
        for (int x = 0; x < dst_w; ++x) {
            const double center = (static_cast<double>(x) + 0.5) * scale - 0.5;
            const int x0        = std::max(0, static_cast<int>(std::ceil(center - radius)));
            const int x1        = std::min(src_w - 1, static_cast<int>(std::floor(center + radius)));
            k_start[x]          = x0;
            k_len[x]            = std::max(1, x1 - x0 + 1);
            weights[x].resize(k_len[x]);
            double wsum = 0.0;
            for (int i = 0; i < k_len[x]; ++i) {
                const double w = lanczos3_kernel((static_cast<double>(x0 + i) - center) / filter);
                weights[x][i]  = w;
                wsum += w;
            }
            if (wsum > 0.0) {
                for (double& w : weights[x]) { w /= wsum; }
            }
        }
        for (int y = 0; y < src_h; ++y) {
            const std::uint8_t* srow = img.rgb.data() + static_cast<std::size_t>(y) * src_w * 3;
            float* trow              = tmp.data() + static_cast<std::size_t>(y) * dst_w * 3;
            for (int x = 0; x < dst_w; ++x) {
                double r = 0.0, g = 0.0, b = 0.0;
                const int x0 = k_start[x];
                const auto& ws = weights[x];
                for (int i = 0; i < k_len[x]; ++i) {
                    const std::uint8_t* px = srow + (x0 + i) * 3;
                    const double w         = ws[i];
                    r += w * static_cast<double>(px[0]);
                    g += w * static_cast<double>(px[1]);
                    b += w * static_cast<double>(px[2]);
                }
                trow[x * 3 + 0] = static_cast<float>(std::clamp(r, 0.0, 255.0));
                trow[x * 3 + 1] = static_cast<float>(std::clamp(g, 0.0, 255.0));
                trow[x * 3 + 2] = static_cast<float>(std::clamp(b, 0.0, 255.0));
            }
        }
    }

    // Vertical pass: tmp[src_h, dst_w, 3] -> out[dst_h, dst_w, 3]
    std::vector<float> out(static_cast<std::size_t>(dst_h) * dst_w * 3, 0.0f);
    {
        const double scale  = static_cast<double>(src_h) / static_cast<double>(dst_h);
        const double filter = std::max(1.0, scale);
        const double radius = 3.0 * filter;
        for (int y = 0; y < dst_h; ++y) {
            const double center = (static_cast<double>(y) + 0.5) * scale - 0.5;
            const int y0        = std::max(0, static_cast<int>(std::ceil(center - radius)));
            const int y1        = std::min(src_h - 1, static_cast<int>(std::floor(center + radius)));
            const int len       = std::max(1, y1 - y0 + 1);
            std::vector<double> ws(len);
            double wsum = 0.0;
            for (int i = 0; i < len; ++i) {
                ws[i] = lanczos3_kernel((static_cast<double>(y0 + i) - center) / filter);
                wsum += ws[i];
            }
            if (wsum > 0.0) {
                for (double& w : ws) { w /= wsum; }
            }
            float* orow = out.data() + static_cast<std::size_t>(y) * dst_w * 3;
            for (int i = 0; i < len; ++i) {
                const float* srow = tmp.data() + static_cast<std::size_t>(y0 + i) * dst_w * 3;
                const float wf    = static_cast<float>(ws[i]);
                for (int k = 0; k < dst_w * 3; ++k) { orow[k] += wf * srow[k]; }
            }
            for (int k = 0; k < dst_w * 3; ++k) { orow[k] = std::clamp(orow[k], 0.0f, 255.0f); }
        }
    }
    return out;
}

VisionImageInput preprocess_muse_image(std::span<const std::uint8_t> raw_bytes) {
    ninfer::media::decode::Policy policy;
    const auto img = ninfer::media::decode::decode_image(raw_bytes, policy);
    const auto [dst_h, dst_w] = muse_smart_resize(img.height, img.width, 28, 4096);
    const auto rgb_f          = resize_rgb_lanczos3(img, dst_h, dst_w);

    constexpr int kPatch    = 14;
    constexpr int kTemp     = 2;
    constexpr int kPatchDim = kTemp * 3 * kPatch * kPatch; // 1176
    const int grid_h        = dst_h / kPatch;
    const int grid_w        = dst_w / kPatch;
    const int n_patches     = grid_h * grid_w;

    VisionImageInput out;
    out.grid_h = grid_h;
    out.grid_w = grid_w;
    out.pixel_values_f16.resize(static_cast<std::size_t>(n_patches) * kPatchDim);

    // FNV-1a 64-bit content hash of raw encoded bytes for multi-turn KV+Vision cache reuse!
    std::uint64_t h = 14695981039346656037ULL;
    for (std::uint8_t b : raw_bytes) {
        h ^= b;
        h *= 1099511628211ULL;
    }
    out.content_hash = (h == 0) ? 1 : h;

    // Exact HF MuseGlimmerImageProcessor.patchify layout:
    //   patch[gh, gw] -> (t=0..1, c=0..2, ph=0..13, pw=0..13), normalized (px/255 - 0.5)/0.5
    constexpr float kInv127_5 = 1.0f / 127.5f;
    for (int gh = 0; gh < grid_h; ++gh) {
        for (int gw = 0; gw < grid_w; ++gw) {
            std::uint16_t* dst =
                out.pixel_values_f16.data() + static_cast<std::size_t>(gh * grid_w + gw) * kPatchDim;
            int idx = 0;
            for (int c = 0; c < 3; ++c) {
                for (int ph = 0; ph < kPatch; ++ph) {
                    const int py = gh * kPatch + ph;
                    for (int pw = 0; pw < kPatch; ++pw) {
                        const int px  = gw * kPatch + pw;
                        const float v = rgb_f[(static_cast<std::size_t>(py) * dst_w + px) * 3 + c] *
                                            kInv127_5 -
                                        1.0f;
                        const std::uint16_t h16 = float_to_fp16_bits(v);
                        dst[idx]                = h16;       // temporal frame 0
                        dst[idx + 3 * 14 * 14]  = h16;       // temporal frame 1 (duplicated)
                        ++idx;
                    }
                }
            }
        }
    }
    return out;
}

std::string render_parts(const std::vector<MessagePart>& parts,
                         std::vector<VisionImageInput>* images_out = nullptr) {
    std::string out;
    for (const auto& p : parts) {
        if (p.kind == MessagePartKind::Text) {
            out += escape_text(p.text);
        } else if (p.kind == MessagePartKind::Media) {
            if (p.media.kind == MediaKind::Image) {
                if (images_out != nullptr && !p.media.bytes.empty()) {
                    VisionImageInput vi = preprocess_muse_image(p.media.bytes);
                    const int n_tokens  = (vi.grid_h / 2) * (vi.grid_w / 2);
                    images_out->push_back(std::move(vi));
                    out += "<|image_start|>";
                    out.reserve(out.size() + static_cast<std::size_t>(n_tokens) * 9 + 16);
                    for (int t = 0; t < n_tokens; ++t) { out += "<|patch|>"; }
                    out += "<|image_end|>";
                } else {
                    out += "<|patch|>";
                }
            } else {
                out += "<|video|>";
            }
        }
    }
    return out;
}

std::string render_atem_tool_call(const ToolCall& tc) {
    std::string out = "<atem:function_calls>\n<atem:invoke name=\"" + escape_attr(tc.name) + "\">\n";
    try {
        auto j = OrderedJson::parse(tc.arguments_json.empty() ? "{}" : tc.arguments_json);
        if (j.is_object()) {
            for (const auto& [k, v] : j.items()) {
                out += "<atem:parameter name=\"" + escape_attr(k) + "\">";
                if (v.is_boolean()) {
                    out += v.get<bool>() ? "true" : "false";
                } else if (v.is_null()) {
                    out += "null";
                } else if (v.is_string()) {
                    out += escape_text(v.get<std::string>());
                } else {
                    out += escape_text(v.dump());
                }
                out += "</atem:parameter>\n";
            }
        }
    } catch (...) {}
    out += "</atem:invoke>\n</atem:function_calls>";
    return out;
}

void collect_string_params(const std::string& fn_name, const OrderedJson& params,
                           ToolStringParamMap& out) {
    if (fn_name.empty() || !params.is_object() || !params.contains("properties") ||
        !params["properties"].is_object()) {
        return;
    }
    auto& set = out[fn_name];
    for (const auto& [k, prop] : params["properties"].items()) {
        if (!prop.is_object() || !prop.contains("type")) { continue; }
        const auto& t = prop["type"];
        if (t.is_string() && t.get<std::string>() == "string") {
            set.insert(k);
        }
    }
}

std::string render_tool_defs(const std::vector<std::string>& tool_jsons,
                             std::vector<std::string>& tool_names_out,
                             ToolStringParamMap& string_params_out,
                             DeclaredToolSet& declared_tools_out) {
    // Matches Meta's official Muse-Glimmer-1.5-30B chat_template.jinja word for word.
    std::string out =
        "In this environment you have access to a set of tools you can use to answer the user's "
        "question.\n\n"
        "You can invoke a function by writing a \"<atem:function_calls>\" block like the "
        "following:\n"
        "<atem:function_calls>\n"
        "<atem:invoke name=\"$FUNCTION_NAME\">\n"
        "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n"
        "...\n"
        "</atem:invoke>\n"
        "</atem:function_calls>\n\n"
        "String and scalar parameters should be specified as is, while lists and objects should "
        "use JSON format. Note that spaces for string values are not stripped. The output is not "
        "expected to be valid XML and is parsed with regular expressions.\n"
        "Here are the functions available in JSONSchema format:\n";

    std::string meta;
    std::string schemas;
    bool has_loose = false;

    auto append_fn = [&](const std::string& name, const OrderedJson& fn) {
        std::string desc;
        if (fn.contains("description") && fn["description"].is_string()) {
            desc = fn["description"].get<std::string>();
        }
        OrderedJson params =
            (fn.contains("parameters") && fn["parameters"].is_object()) ? fn["parameters"]
                                                                        : OrderedJson::object();
        collect_string_params(name, params, string_params_out);
        if (!name.empty()) { declared_tools_out.insert(name); }
        std::string p_str;
        if (params.is_object() && params.empty()) {
            p_str = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
        } else if (params.is_object() && !params.contains("additionalProperties")) {
            params["additionalProperties"] = false;
            p_str                          = params.dump();
        } else {
            p_str = params.dump();
        }
        schemas += "\n{\"name\": " + escape_text(OrderedJson(name).dump()) + ", \"description\": " +
                   escape_text(OrderedJson(desc).dump()) + ", \"parameters\": " +
                   escape_text(p_str) + "}";
    };

    for (const auto& raw : tool_jsons) {
        try {
            auto j = OrderedJson::parse(raw);
            if (j.is_object() && j.contains("type") && j["type"].is_string() &&
                j["type"].get<std::string>() == "namespace") {
                const std::string ns_name =
                    (j.contains("name") && j["name"].is_string()) ? j["name"].get<std::string>() : "";
                const std::string ns_desc = (j.contains("description") && j["description"].is_string())
                                                ? j["description"].get<std::string>()
                                                : "";
                meta += "\n{\"name\": " + escape_text(OrderedJson(ns_name).dump()) +
                        ", \"description\": " + escape_text(OrderedJson(ns_desc).dump()) + "}";
                if (!ns_name.empty()) { tool_names_out.push_back(ns_name + ".*"); }
                if (j.contains("tools") && j["tools"].is_array()) {
                    for (const auto& m : j["tools"]) {
                        const auto& mfn =
                            (m.is_object() && m.contains("function") && m["function"].is_object())
                                ? m["function"]
                                : m;
                        const std::string mname =
                            (mfn.is_object() && mfn.contains("name") && mfn["name"].is_string())
                                ? mfn["name"].get<std::string>()
                                : "";
                        append_fn(ns_name + "." + mname, mfn);
                    }
                }
            } else {
                const auto& fn =
                    (j.is_object() && j.contains("function") && j["function"].is_object()) ? j["function"]
                                                                                           : j;
                const std::string name =
                    (fn.is_object() && fn.contains("name") && fn["name"].is_string())
                        ? fn["name"].get<std::string>()
                        : "";
                if (!name.empty()) { tool_names_out.push_back(name); }
                if (!has_loose) {
                    meta += "\n{\"name\": \"\", \"description\": \"\"}";
                    has_loose = true;
                }
                append_fn(name, fn);
            }
        } catch (...) {
            schemas += "\n" + escape_text(raw);
        }
    }
    out += "// Tool metadata" + meta + "\n// Function schemas" + schemas;
    out +=
        "\n\nHere are examples of how to call functions in the tool set. To make parallel tool "
        "calls, emit each call as its own message (one tool call per message) in consecutive "
        "messages, as shown below:\n"
        "(If the tool namespace is not specified, invoke the function directly as "
        "`example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
        "to=example_tool_name_1.example_function_name_1\n\n"
        "<atem:function_calls>\n"
        "<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
        "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls>\n\n"
        "to=example_tool_name_2.example_function_name_2\n\n"
        "<atem:function_calls>\n"
        "<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
        "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\n"
        "that can span\n"
        "\"multiple\" lines\n"
        "</atem:parameter>\n"
        "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls>\n\n"
        "Tool Use Constraints:\n"
        "You can only invoke one tool call in a single message. To invoke multiple tools in "
        "parallel, emit them across separate messages in the same assistant turn, one per message.";
    return out;
}

// Replace invalid or truncated UTF-8 byte sequences with U+FFFD so JSON serialization never throws.
std::string sanitize_utf8(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    std::size_t i       = 0;
    const std::size_t n = s.size();
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80u) {
            out.push_back(static_cast<char>(c));
            ++i;
            continue;
        }
        std::size_t len      = 0;
        std::uint32_t cp     = 0;
        std::uint32_t min_cp = 0;
        if ((c & 0xE0u) == 0xC0u) {
            len    = 2;
            cp     = c & 0x1Fu;
            min_cp = 0x80u;
        } else if ((c & 0xF0u) == 0xE0u) {
            len    = 3;
            cp     = c & 0x0Fu;
            min_cp = 0x800u;
        } else if ((c & 0xF8u) == 0xF0u) {
            len    = 4;
            cp     = c & 0x07u;
            min_cp = 0x10000u;
        }
        bool ok = (len >= 2 && i + len <= n);
        if (ok) {
            for (std::size_t k = 1; k < len; ++k) {
                const unsigned char cc = static_cast<unsigned char>(s[i + k]);
                if ((cc & 0xC0u) != 0x80u) {
                    ok = false;
                    break;
                }
                cp = (cp << 6u) | (cc & 0x3Fu);
            }
            if (ok && (cp < min_cp || cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu))) {
                ok = false;
            }
        }
        if (ok) {
            out.append(s.data() + i, len);
            i += len;
        } else {
            out.append("\xEF\xBF\xBD", 3);
            ++i;
        }
    }
    return out;
}

std::string dump_json_utf8_safe(const OrderedJson& j) {
    return j.dump(-1, ' ', false, OrderedJson::error_handler_t::replace);
}

bool is_ascii_space(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v';
}

bool is_ident_char(char c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
           c == '_' || c == '-';
}

// Plain-string equivalent of `name\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))`.
std::string extract_name_attr(std::string_view attrs) {
    std::size_t pos = 0;
    while (pos + 4 <= attrs.size()) {
        const std::size_t hit = attrs.find("name", pos);
        if (hit == std::string_view::npos) { return {}; }
        if (hit > 0 && is_ident_char(attrs[hit - 1])) {
            pos = hit + 4;
            continue;
        }
        std::size_t p = hit + 4;
        while (p < attrs.size() && is_ascii_space(attrs[p])) { ++p; }
        if (p >= attrs.size() || attrs[p] != '=') {
            pos = hit + 4;
            continue;
        }
        ++p;
        while (p < attrs.size() && is_ascii_space(attrs[p])) { ++p; }
        if (p >= attrs.size()) { return {}; }
        if (attrs[p] == '"' || attrs[p] == '\'') {
            const char q       = attrs[p++];
            const std::size_t e = attrs.find(q, p);
            if (e == std::string_view::npos) { return {}; }
            return std::string(attrs.substr(p, e - p));
        }
        const std::size_t start = p;
        while (p < attrs.size() && !is_ascii_space(attrs[p]) && attrs[p] != '>') { ++p; }
        return std::string(attrs.substr(start, p - start));
    }
    return {};
}

// Find `</(?:atem:)?<tag>\s*>` starting at `from`. Returns {close_start, pos_after_gt} or {npos, npos}.
std::pair<std::size_t, std::size_t> find_closing_tag(std::string_view s, std::size_t from,
                                                     std::string_view tag) {
    std::size_t pos = from;
    while (pos < s.size()) {
        const std::size_t lt = s.find("</", pos);
        if (lt == std::string_view::npos) { return {std::string_view::npos, std::string_view::npos}; }
        std::size_t p = lt + 2;
        if (s.substr(p, 5) == "atem:") { p += 5; }
        if (p + tag.size() <= s.size() && s.substr(p, tag.size()) == tag) {
            p += tag.size();
            while (p < s.size() && is_ascii_space(s[p])) { ++p; }
            if (p < s.size() && s[p] == '>') { return {lt, p + 1}; }
        }
        pos = lt + 2;
    }
    return {std::string_view::npos, std::string_view::npos};
}

bool is_string_param(const ToolStringParamMap& map, const std::string& fn_name,
                     const std::string& key) {
    if (map.empty() || fn_name.empty()) { return false; }
    auto it = map.find(fn_name);
    if (it != map.end() && it->second.count(key) > 0) { return true; }
    return false;
}

OrderedJson parse_atem_value(std::string_view val, const ToolStringParamMap& string_params,
                             const std::string& fn_name, const std::string& key) {
    if (is_string_param(string_params, fn_name, key)) { return OrderedJson(std::string(val)); }
    const OrderedJson parsed = OrderedJson::parse(val, nullptr, false);
    if (!parsed.is_discarded()) { return parsed; }
    return OrderedJson(std::string(val));
}

// Linear, stack-safe parser for `<(?:atem:)?parameter\b([^>]*)>(.*?)</(?:atem:)?parameter\s*>`.
OrderedJson parse_atem_params(std::string_view body, const std::string& fn_name,
                              const ToolStringParamMap& string_params) {
    OrderedJson args_obj = OrderedJson::object();
    std::size_t pos      = 0;
    while (pos < body.size()) {
        const std::size_t lt = body.find('<', pos);
        if (lt == std::string_view::npos) { break; }
        std::size_t p = lt + 1;
        if (body.substr(p, 5) == "atem:") { p += 5; }
        constexpr std::string_view kParam = "parameter";
        if (p + kParam.size() <= body.size() && body.substr(p, kParam.size()) == kParam) {
            const std::size_t after = p + kParam.size();
            if (after < body.size() && (body[after] == '>' || is_ascii_space(body[after]))) {
                const std::size_t gt = body.find('>', after);
                if (gt == std::string_view::npos) { break; }
                const auto [close_start, close_end] = find_closing_tag(body, gt + 1, kParam);
                if (close_start == std::string_view::npos) { break; }
                const std::string key = extract_name_attr(body.substr(after, gt - after));
                if (!key.empty()) {
                    const std::string_view val = body.substr(gt + 1, close_start - (gt + 1));
                    args_obj[key] = parse_atem_value(val, string_params, fn_name, key);
                }
                pos = close_end;
                continue;
            }
        }
        pos = lt + 1;
    }
    return args_obj;
}

// Check trailing incomplete UTF-8 sequence length (0..3 bytes).
std::size_t incomplete_utf8_tail(std::string_view s) noexcept {
    if (s.empty()) { return 0; }
    const std::size_t max_back = std::min<std::size_t>(s.size(), 4);
    for (std::size_t back = 1; back <= max_back; ++back) {
        const unsigned char b = static_cast<unsigned char>(s[s.size() - back]);
        if ((b & 0x80u) == 0u) { return 0; } // ASCII ends cleanly
        if ((b & 0xC0u) != 0x80u) {
            // Leading byte of multi-byte sequence
            std::size_t expected = 1;
            if ((b & 0xE0u) == 0xC0u) expected = 2;
            else if ((b & 0xF0u) == 0xE0u) expected = 3;
            else if ((b & 0xF8u) == 0xF0u) expected = 4;
            return (back < expected) ? back : 0;
        }
    }
    return 0;
}

} // namespace

MuseGlimmerFrontend::MuseGlimmerFrontend(std::string_view tokenizer_json) {
    if (tokenizer_json.empty()) {
        throw std::invalid_argument("MuseGlimmerFrontend: tokenizer.json is empty");
    }
    const auto j = Json::parse(tokenizer_json);
    id_to_bytes_.resize(MuseGlimmerConfig::kVocabSize);
    is_special_.assign(MuseGlimmerConfig::kVocabSize, false);
    byte_to_id_.fill(-1);

    std::unordered_map<std::string, int> piece_to_id;
    piece_to_id.reserve(MuseGlimmerConfig::kVocabSize);

    if (j.contains("model") && j["model"].contains("vocab")) {
        for (const auto& [piece, val] : j["model"]["vocab"].items()) {
            const int id = val.get<int>();
            if (id >= 0 && id < MuseGlimmerConfig::kVocabSize) {
                piece_to_id.emplace(piece, id);
                id_to_bytes_[id] = decode_bytelevel_piece(piece);
            }
        }
    }

    // Bind single-byte tokens (0..255)
    const auto& tbl = byte_level_tables();
    for (int b = 0; b < 256; ++b) {
        auto it = piece_to_id.find(tbl.byte_to_utf8[b]);
        if (it != piece_to_id.end()) { byte_to_id_[b] = it->second; }
    }

    // Load BPE merge rules into flat open-addressed table
    if (j.contains("model") && j["model"].contains("merges") && j["model"]["merges"].is_array()) {
        const auto& merges = j["model"]["merges"];
        merges_.reset(merges.size());
        int rank = 0;
        for (const auto& m : merges) {
            std::string left, right;
            if (m.is_array() && m.size() == 2) {
                left  = m[0].get<std::string>();
                right = m[1].get<std::string>();
            } else if (m.is_string()) {
                const std::string s = m.get<std::string>();
                const auto sp       = s.find(' ');
                if (sp == std::string::npos) { continue; }
                left  = s.substr(0, sp);
                right = s.substr(sp + 1);
            } else {
                continue;
            }
            auto it_l = piece_to_id.find(left);
            auto it_r = piece_to_id.find(right);
            auto it_m = piece_to_id.find(left + right);
            if (it_l != piece_to_id.end() && it_r != piece_to_id.end() &&
                it_m != piece_to_id.end()) {
                const std::uint64_t key =
                    (static_cast<std::uint64_t>(static_cast<std::uint32_t>(it_l->second)) << 32U) |
                    static_cast<std::uint32_t>(it_r->second);
                merges_.insert(key, rank++, it_m->second);
            }
        }
    }

    // Load added / special tokens (longest-first per starting byte!)
    if (j.contains("added_tokens") && j["added_tokens"].is_array()) {
        for (const auto& tok : j["added_tokens"]) {
            const int id            = tok.at("id").get<int>();
            const std::string text  = tok.at("content").get<std::string>();
            const bool special      = tok.value("special", false);
            if (id >= 0 && id < MuseGlimmerConfig::kVocabSize && !text.empty()) {
                id_to_bytes_[id] = text;
                is_special_[id]  = special;
                added_tokens_.push_back(AddedTok{id, text, special});
            }
        }
        std::sort(added_tokens_.begin(), added_tokens_.end(),
                  [](const AddedTok& a, const AddedTok& b) {
                      return a.content.size() > b.content.size();
                  });
        for (std::size_t idx = 0; idx < added_tokens_.size(); ++idx) {
            const auto first = static_cast<unsigned char>(added_tokens_[idx].content[0]);
            added_by_first_byte_[first].push_back(idx);
        }
    }
}

void MuseGlimmerFrontend::encode_word_bytes(std::string_view bytes,
                                            std::vector<TokenId>& out) const {
    if (bytes.empty()) { return; }
    std::vector<int> syms;
    syms.reserve(bytes.size());
    for (char ch : bytes) {
        const int id = byte_to_id_[static_cast<unsigned char>(ch)];
        if (id >= 0) { syms.push_back(id); }
    }
    if (syms.size() <= 1) {
        for (int id : syms) { out.push_back(id); }
        return;
    }

    while (syms.size() >= 2) {
        int best_rank   = std::numeric_limits<int>::max();
        int best_result = -1;
        std::size_t best_pos = 0;
        for (std::size_t i = 0; i + 1 < syms.size(); ++i) {
            const std::uint64_t key =
                (static_cast<std::uint64_t>(static_cast<std::uint32_t>(syms[i])) << 32U) |
                static_cast<std::uint32_t>(syms[i + 1]);
            if (const auto* e = merges_.find(key)) {
                if (e->rank < best_rank) {
                    best_rank   = e->rank;
                    best_result = e->result;
                    best_pos    = i;
                }
            }
        }
        if (best_result < 0) { break; }
        // Merge all non-overlapping occurrences of the winning pair
        const int a = syms[best_pos];
        const int b = syms[best_pos + 1];
        std::size_t w = 0;
        for (std::size_t r = 0; r < syms.size();) {
            if (r + 1 < syms.size() && syms[r] == a && syms[r + 1] == b) {
                syms[w++] = best_result;
                r += 2;
            } else {
                syms[w++] = syms[r++];
            }
        }
        syms.resize(w);
    }
    for (int id : syms) { out.push_back(id); }
}

void MuseGlimmerFrontend::encode_ordinary(std::string_view text, std::vector<TokenId>& out) const {
    const auto spans = pretokenize_spans(text);
    for (const auto& [b, e] : spans) {
        encode_word_bytes(text.substr(b, e - b), out);
    }
}

std::vector<TokenId> MuseGlimmerFrontend::encode(std::string_view text,
                                                 bool parse_special_tokens) const {
    std::vector<TokenId> out;
    out.reserve(text.size() / 3 + 8);
    if (!parse_special_tokens) {
        encode_ordinary(text, out);
        return out;
    }

    std::size_t pos   = 0;
    std::size_t plain = 0;
    while (pos < text.size()) {
        const auto first   = static_cast<unsigned char>(text[pos]);
        const auto& cands  = added_by_first_byte_[first];
        const AddedTok* hit = nullptr;
        for (std::size_t idx : cands) {
            const auto& cand = added_tokens_[idx];
            if (pos + cand.content.size() <= text.size() &&
                text.substr(pos, cand.content.size()) == cand.content) {
                hit = &cand;
                break;
            }
        }
        if (hit != nullptr) {
            if (pos > plain) { encode_ordinary(text.substr(plain, pos - plain), out); }
            out.push_back(hit->id);
            pos += hit->content.size();
            plain = pos;
        } else {
            ++pos;
        }
    }
    if (plain < text.size()) { encode_ordinary(text.substr(plain), out); }
    return out;
}

std::string MuseGlimmerFrontend::decode_token_bytes(TokenId id, bool skip_special) const {
    if (id < 0 || id >= static_cast<TokenId>(id_to_bytes_.size())) { return {}; }
    if (skip_special && is_special_[id]) { return {}; }
    return id_to_bytes_[id];
}

std::string MuseGlimmerFrontend::decode(std::span<const TokenId> ids, bool skip_special) const {
    std::string out;
    for (TokenId id : ids) { out += decode_token_bytes(id, skip_special); }
    return out;
}

bool MuseGlimmerFrontend::is_special_token(TokenId id) const noexcept {
    return id >= 0 && id < static_cast<TokenId>(is_special_.size()) && is_special_[id];
}

MusePreparedPrompt MuseGlimmerFrontend::prepare(const PromptInput& input) const {
    // Render Meta's exact Muse-Glimmer chat template!
    std::string prompt = "<|begin_of_text|>";
    std::string instructions;
    std::size_t start_idx = 0;
    if (!input.messages.empty() &&
        (input.messages[0].role == ChatRole::System ||
         input.messages[0].role == ChatRole::Developer)) {
        instructions = render_parts(input.messages[0].parts);
        instructions = replace_all(std::move(instructions), "Reasoning effort", "Reasoning strength");
        instructions = replace_all(std::move(instructions), "Reasoning Effort", "Reasoning Strength");
        instructions = replace_all(std::move(instructions), "reasoning effort", "reasoning strength");
        instructions = replace_all(std::move(instructions), "REASONING EFFORT", "REASONING STRENGTH");
        start_idx    = 1;
    }

    int strength = 512; // default xhigh
    if (!input.options.enable_thinking) {
        strength = 8;
    } else if (input.options.reasoning_effort) {
        switch (*input.options.reasoning_effort) {
        case ReasoningEffort::Low:    strength = 8; break;
        case ReasoningEffort::Medium: strength = 32; break;
        case ReasoningEffort::High:   strength = 256; break;
        case ReasoningEffort::XHigh:  strength = 512; break;
        }
    }

    MusePreparedPrompt out;
    std::vector<std::string> sys_parts;
    sys_parts.push_back(
        "You are an open source large language model trained by Meta Superintelligence Labs");
    sys_parts.push_back("Knowledge cutoff: 2026-02-28.");
    if (!instructions.empty()) { sys_parts.push_back(instructions); }

    std::vector<std::string> tool_names;
    out.has_tools = !input.options.tool_jsons.empty();
    if (!input.options.tool_jsons.empty()) {
        sys_parts.push_back(render_tool_defs(input.options.tool_jsons, tool_names,
                                             out.string_params_by_tool, out.declared_tools));
    }

    std::string lower_inst = instructions;
    std::transform(lower_inst.begin(), lower_inst.end(), lower_inst.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (lower_inst.find("reasoning strength:") == std::string::npos) {
        sys_parts.push_back("Reasoning strength: " + std::to_string(strength) + ".");
    }

    // Valid recipients block (matches Meta's official Muse-Glimmer-1.5-30B chat_template.jinja)
    std::string recip_block =
        "Use the appropriate recipient for each message:\n\n"
        "- \"self\": private reasoning and tool planning.\n"
        "- \"commentary\": user-visible intermediate updates while the assistant will continue "
        "working, including messages sent to the user before or between tool calls.\n";
    std::vector<std::string> recips = {"\"self\"", "\"commentary\""};
    if (!tool_names.empty()) {
        std::vector<std::string> tool_recips;
        bool added_first_loose = false;
        for (const auto& tn : tool_names) {
            if (tn.size() >= 2 && tn.compare(tn.size() - 2, 2, ".*") == 0) {
                tool_recips.push_back(tn);
            } else if (!added_first_loose) {
                tool_recips.push_back("[func_name] (e.g., " + tn + ")");
                added_first_loose = true;
            }
        }
        std::sort(tool_recips.begin(), tool_recips.end());
        tool_recips.erase(std::unique(tool_recips.begin(), tool_recips.end()), tool_recips.end());
        for (const auto& tr : tool_recips) {
            recips.push_back("\"" + escape_header(tr) + "\"");
        }
        recip_block += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
    }
    recips.push_back("\"user\"");
    recip_block +=
        "- \"user\": messages that end the assistant turn, such as a completed response or "
        "clarification question that waits for the user's reply; do not use for pre-tool updates "
        "or partial responses.\n\n# Valid recipients: ";
    for (std::size_t i = 0; i < recips.size(); ++i) {
        if (i > 0) recip_block += ", ";
        recip_block += recips[i];
    }
    recip_block += ".";
    sys_parts.push_back(recip_block);

    prompt += "<|start|>system<|message|>";
    for (std::size_t i = 0; i < sys_parts.size(); ++i) {
        if (i > 0) prompt += "\n\n";
        prompt += sys_parts[i];
    }
    prompt += "<|eot|>";

    // Remaining messages
    for (std::size_t i = start_idx; i < input.messages.size(); ++i) {
        const auto& m     = input.messages[i];
        const bool is_last = (i + 1 == input.messages.size());
        const bool same_next = !is_last && (input.messages[i + 1].role == m.role);
        const char* end_tok  = same_next ? "<|eom|>" : "<|eot|>";

        if (m.role == ChatRole::System || m.role == ChatRole::Developer) {
            prompt += "<|start|>";
            prompt += (m.role == ChatRole::System ? "system" : "developer");
            prompt += "<|message|>" + render_parts(m.parts, &out.images) + "<|eot|>";
        } else if (m.role == ChatRole::User) {
            prompt += "<|start|>user<|message|>" + render_parts(m.parts, &out.images) + "<|eot|>";
        } else if (m.role == ChatRole::Tool) {
            std::string tname = m.tool_call_id;
            for (const auto& prev : input.messages) {
                for (const auto& tc : prev.tool_calls) {
                    if (!m.tool_call_id.empty() && tc.id == m.tool_call_id) { tname = tc.name; }
                }
            }
            if (tname.empty()) { tname = "tool"; }
            prompt += "<|start|>tool " + escape_header(tname) + "<|message|><tool_output name=\"" +
                      escape_attr(tname) + "\">\n" + render_parts(m.parts, &out.images) +
                      "\n</tool_output><|eot|>";
        } else if (m.role == ChatRole::Assistant) {
            const bool continue_final =
                is_last && input.options.continuation == PromptContinuationMode::ContinueFinalAssistant;
            if (!m.reasoning_content.empty()) {
                prompt += "<|start|>assistant to=self<|message|>" +
                          escape_text(m.reasoning_content) + "<|eom|>";
            }
            const std::string body = render_parts(m.parts, &out.images);
            if (!m.tool_calls.empty()) {
                if (!body.empty()) {
                    prompt += "<|start|>assistant to=commentary<|message|>" + body + "<|eom|>";
                }
                for (std::size_t ti = 0; ti < m.tool_calls.size(); ++ti) {
                    const auto& tc = m.tool_calls[ti];
                    prompt += "<|start|>assistant to=" + escape_header(tc.name) + "<|message|>" +
                              render_atem_tool_call(tc) +
                              ((ti + 1 == m.tool_calls.size()) ? end_tok : "<|eom|>");
                }
            } else if (!body.empty() || m.reasoning_content.empty()) {
                prompt += "<|start|>assistant to=user<|message|>" + body;
                if (!continue_final) { prompt += "<|eot|>"; }
            }
        }
    }

    if (input.options.continuation == PromptContinuationMode::NewAssistantTurn) {
        if (input.options.enable_thinking) {
            prompt += "<|start|>assistant";
            out.starts_in_content = false;
        } else {
            prompt += "<|start|>assistant to=user<|message|>";
            out.starts_in_content = true;
        }
    } else {
        out.starts_in_content = true;
    }

    out.token_ids = encode(prompt, /*parse_special_tokens=*/true);
    return out;
}

MusePreparedPrompt MuseGlimmerFrontend::prepare_tokens(std::vector<TokenId> token_ids,
                                                       bool allow_prefix_identity) const {
    MusePreparedPrompt out;
    out.token_ids             = std::move(token_ids);
    out.starts_in_content     = true;
    out.allow_prefix_identity = allow_prefix_identity;
    return out;
}

std::uint32_t MuseGlimmerFrontend::count_tokens(const PromptInput& input) const {
    return static_cast<std::uint32_t>(prepare(input).token_ids.size());
}

PromptCapabilities MuseGlimmerFrontend::prompt_capabilities() const noexcept {
    PromptCapabilities caps;
    caps.enable_thinking                  = true;
    caps.reasoning_effort.low             = true;
    caps.reasoning_effort.medium          = true;
    caps.reasoning_effort.high            = true;
    caps.reasoning_effort.xhigh           = true;
    caps.reasoning_effort.default_effort  = ReasoningEffort::XHigh;
    return caps;
}

ModelSamplingDefaults MuseGlimmerFrontend::sampling_defaults() noexcept {
    SamplingPreset preset;
    preset.temperature = 1.0f;
    preset.top_p       = 0.95f;
    preset.top_k       = 20;
    return ModelSamplingDefaults{.thinking = preset, .non_thinking = preset};
}

// Normalize a called tool name against the declared tool set.
// Trims surrounding whitespace, preserves exact matches (including legitimately dotted namespaced
// tools like `fs.stat`), and otherwise scans dot-separated suffixes left-to-right so the longest
// matching declared tool wins (e.g. `read.read` -> `read`, `functions.fs.stat` -> `fs.stat`,
// `fs.fs.stat` -> `fs.stat`). When `declared_tools` is empty, preserves legacy `functions.` strip.
std::string normalize_tool_name(std::string name, const DeclaredToolSet& declared_tools) {
    const auto b = name.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) { return {}; }
    const auto e = name.find_last_not_of(" \t\r\n");
    if (b > 0 || e + 1 < name.size()) { name = name.substr(b, e - b + 1); }

    if (declared_tools.empty()) {
        if (name.rfind("functions.", 0) == 0) { return name.substr(10); }
        return name;
    }
    if (declared_tools.count(name) > 0) { return name; }
    for (std::size_t dot = name.find('.'); dot != std::string::npos;
         dot             = name.find('.', dot + 1)) {
        if (dot + 1 < name.size()) {
            std::string suffix = name.substr(dot + 1);
            if (declared_tools.count(suffix) > 0) { return suffix; }
        }
    }
    if (name.rfind("functions.", 0) == 0) { return name.substr(10); }
    return name;
}

// ---------------------------------------------------------------------------
// Streaming Channel & ATEM Tool-Call Decoder
// ---------------------------------------------------------------------------
// Linear, stack-safe parser for Python-style tool calls: `func_name(key=value, ...)`.
// Handles single/double-quoted strings with backslash escapes, nested brackets, trailing commas,
// Python True/False/None literals, and schema-aware string parameters.
bool parse_python_call(std::string_view body, const std::string& recipient,
                       const ToolStringParamMap& string_params,
                       const DeclaredToolSet& declared_tools, std::string& py_name_out,
                       OrderedJson& args_out) {
    auto trim_sv = [](std::string_view sv) -> std::string_view {
        std::size_t b = 0;
        while (b < sv.size() && is_ascii_space(sv[b])) { ++b; }
        std::size_t e = sv.size();
        while (e > b && is_ascii_space(sv[e - 1])) { --e; }
        return sv.substr(b, e - b);
    };

    body = trim_sv(body);
    if (body.empty() || body.back() != ')') { return false; }

    std::size_t i = 0;
    const char c0 = body[0];
    if (!((c0 >= 'A' && c0 <= 'Z') || (c0 >= 'a' && c0 <= 'z') || c0 == '_')) { return false; }
    ++i;
    while (i < body.size() && (is_ident_char(body[i]) || body[i] == '.')) { ++i; }
    std::string py_name = normalize_tool_name(std::string(body.substr(0, i)), declared_tools);
    if (py_name.empty()) { return false; }

    while (i < body.size() && is_ascii_space(body[i])) { ++i; }
    if (i >= body.size() || body[i] != '(') { return false; }

    const std::string_view argstr = body.substr(i + 1, body.size() - 1 - (i + 1));
    std::vector<std::string_view> parts;
    int depth           = 0;
    bool in_q           = false;
    char qc             = 0;
    bool escaped        = false;
    std::size_t seg_pos = 0;
    for (std::size_t p = 0; p < argstr.size(); ++p) {
        const char ch = argstr[p];
        if (in_q) {
            if (escaped) {
                escaped = false;
            } else if (ch == '\\') {
                escaped = true;
            } else if (ch == qc) {
                in_q = false;
            }
            continue;
        }
        if (ch == '"' || ch == '\'') {
            in_q = true;
            qc   = ch;
            continue;
        }
        if (ch == '(' || ch == '[' || ch == '{') {
            ++depth;
            continue;
        }
        if (ch == ')' || ch == ']' || ch == '}') {
            if (depth == 0) { return false; }
            --depth;
            continue;
        }
        if (ch == ',' && depth == 0) {
            parts.push_back(argstr.substr(seg_pos, p - seg_pos));
            seg_pos = p + 1;
        }
    }
    if (in_q || depth != 0) { return false; }
    parts.push_back(argstr.substr(seg_pos));

    const std::string eff_name =
        (!recipient.empty() && recipient != "tool") ? recipient : py_name;
    OrderedJson py = OrderedJson::object();
    for (std::string_view part : parts) {
        part = trim_sv(part);
        if (part.empty()) { continue; } // trailing comma or empty ()
        const char k0 = part[0];
        if (!((k0 >= 'A' && k0 <= 'Z') || (k0 >= 'a' && k0 <= 'z') || k0 == '_')) { return false; }
        std::size_t kp = 1;
        while (kp < part.size() && is_ident_char(part[kp])) { ++kp; }
        const std::string key(part.substr(0, kp));
        while (kp < part.size() && is_ascii_space(part[kp])) { ++kp; }
        if (kp >= part.size() || part[kp] != '=') { return false; }
        const std::string_view val = trim_sv(part.substr(kp + 1));
        if (val.empty()) { return false; }

        if (val.size() >= 2 && val.front() == '\'' && val.back() == '\'') {
            std::string unquoted;
            unquoted.reserve(val.size() - 2);
            for (std::size_t s = 1; s + 1 < val.size(); ++s) {
                if (val[s] == '\\' && s + 2 < val.size()) {
                    const char esc = val[++s];
                    if (esc == 'n') unquoted.push_back('\n');
                    else if (esc == 'r') unquoted.push_back('\r');
                    else if (esc == 't') unquoted.push_back('\t');
                    else unquoted.push_back(esc);
                } else {
                    unquoted.push_back(val[s]);
                }
            }
            py[key] = std::move(unquoted);
        } else if (val.size() >= 2 && val.front() == '"' && val.back() == '"') {
            const OrderedJson parsed = OrderedJson::parse(val, nullptr, false);
            py[key]                  = parsed.is_discarded()
                                           ? OrderedJson(std::string(val.substr(1, val.size() - 2)))
                                           : parsed;
        } else if (is_string_param(string_params, eff_name, key)) {
            py[key] = std::string(val);
        } else if (val == "True") {
            py[key] = true;
        } else if (val == "False") {
            py[key] = false;
        } else if (val == "None") {
            py[key] = nullptr;
        } else {
            py[key] = parse_atem_value(val, string_params, eff_name, key);
        }
    }

    py_name_out = std::move(py_name);
    args_out    = std::move(py);
    return true;
}

MuseStreamDecoder::MuseStreamDecoder(const MuseGlimmerFrontend& frontend, bool raw_output,
                                     bool starts_in_content, ToolStringParamMap string_params,
                                     bool enable_content_tool_capture,
                                     DeclaredToolSet declared_tools)
    : frontend_(frontend), raw_output_(raw_output),
      state_(starts_in_content ? State::InContent : State::ExpectHeader),
      string_params_(std::move(string_params)),
      declared_tools_(std::move(declared_tools)),
      enable_content_tool_capture_(enable_content_tool_capture) {}

void MuseStreamDecoder::emit_utf8_safe(OutputChannel ch, std::string_view raw_bytes,
                                       std::vector<OutputDelta>& deltas_out) {
    if (raw_bytes.empty()) { return; }
    pending_utf8_.append(raw_bytes);
    const std::size_t tail = incomplete_utf8_tail(pending_utf8_);
    const std::size_t ready = pending_utf8_.size() - tail;
    if (ready > 0) {
        std::string chunk = pending_utf8_.substr(0, ready);
        pending_utf8_.erase(0, ready);
        if (ch == OutputChannel::Reasoning) {
            reasoning_ += chunk;
        } else {
            content_ += chunk;
        }
        deltas_out.push_back(OutputDelta{ch, std::move(chunk)});
    }
}

void MuseStreamDecoder::flush_utf8_pending(OutputChannel ch,
                                           std::vector<OutputDelta>& deltas_out) {
    if (!pending_utf8_.empty()) {
        std::string chunk = sanitize_utf8(pending_utf8_);
        pending_utf8_.clear();
        if (ch == OutputChannel::Reasoning) {
            reasoning_ += chunk;
        } else {
            content_ += chunk;
        }
        deltas_out.push_back(OutputDelta{ch, std::move(chunk)});
    }
}

void MuseStreamDecoder::parse_atem_buffer(bool message_complete) {
    if (tool_buf_.empty() && content_tool_capture_ && !content_tool_buf_.empty()) {
        // Markup captured from the content channel drains through this same parser; clear any
        // stale tool_recipient_ from an earlier message in the same turn.
        tool_buf_.swap(content_tool_buf_);
        tool_recipient_.clear();
    }
    if (tool_buf_.empty()) {
        content_tool_capture_ = false;
        content_tool_buf_.clear();
        return;
    }
    const std::size_t calls_before = tool_calls_.size();
    std::string recipient          = normalize_tool_name(tool_recipient_, declared_tools_);

    // 1. ATEM markup (<atem:invoke ...>, <invoke ...>, <atem:function ...>, <function ...>).
    //    Parsed with plain string searches (O(N), O(1) stack) so multi-megabyte arguments never
    //    overflow the stack like std::regex backtracking did.
    const std::string_view buf(tool_buf_);
    std::size_t pos = 0;
    while (pos < buf.size()) {
        const std::size_t lt = buf.find('<', pos);
        if (lt == std::string_view::npos) { break; }
        std::size_t p = lt + 1;
        if (buf.substr(p, 5) == "atem:") { p += 5; }
        std::string_view tag;
        if (buf.substr(p, 6) == "invoke") {
            tag = "invoke";
        } else if (buf.substr(p, 8) == "function") {
            tag = "function";
        }
        if (!tag.empty()) {
            const std::size_t after = p + tag.size();
            if (after < buf.size() && (buf[after] == '>' || is_ascii_space(buf[after]))) {
                const std::size_t gt = buf.find('>', after);
                if (gt == std::string_view::npos) { break; }
                const auto [close_start, close_end] = find_closing_tag(buf, gt + 1, tag);
                if (close_start != std::string_view::npos) {
                    tool_diag_.marker_seen = true;
                    std::string fn_name    = extract_name_attr(buf.substr(after, gt - after));
                    if (fn_name.empty() && recipient != "tool") { fn_name = recipient; }
                    fn_name = normalize_tool_name(std::move(fn_name), declared_tools_);
                    const std::string_view body = buf.substr(gt + 1, close_start - (gt + 1));
                    OrderedJson args_obj        = parse_atem_params(body, fn_name, string_params_);
                    if (!fn_name.empty()) {
                        tool_calls_.push_back(
                            GeneratedToolCall{std::move(fn_name), dump_json_utf8_safe(args_obj)});
                        tool_diag_.structured_call_count++;
                    }
                    pos = close_end;
                    continue;
                }
            }
        }
        pos = lt + 1;
    }

    // 2. Bare parameters addressed to a tool (to=<tool> then <atem:parameter ...> ... with no
    //    invoke/function wrapper). Only accepted when the message actually finished so an output
    //    limit cannot emit a truncated call with missing parameters.
    if (message_complete && tool_calls_.size() == calls_before && !recipient.empty() &&
        recipient != "tool") {
        OrderedJson args_obj = parse_atem_params(buf, recipient, string_params_);
        if (!args_obj.empty()) {
            tool_diag_.marker_seen = true;
            tool_calls_.push_back(
                GeneratedToolCall{recipient, dump_json_utf8_safe(args_obj)});
            tool_diag_.structured_call_count++;
        }
    }

    // 3. Plain JSON object (optionally in a ``` fence) or YAML-style `key: value` lines.
    if (tool_calls_.size() == calls_before) {
        std::string body = tool_buf_;
        auto trim        = [](std::string& x) {
            const auto b = x.find_first_not_of(" \t\r\n");
            const auto e = x.find_last_not_of(" \t\r\n");
            x            = (b == std::string::npos) ? std::string() : x.substr(b, e - b + 1);
        };
        trim(body);
        if (body.rfind("```", 0) == 0) {
            const auto nl    = body.find('\n');
            const auto close = body.rfind("```");
            if (nl != std::string::npos && close != std::string::npos && close > nl) {
                body = body.substr(nl + 1, close - nl - 1);
                trim(body);
            }
        }
        std::string name = recipient;
        OrderedJson args = OrderedJson::parse(body, nullptr, false);
        if (message_complete && args.is_discarded() && !body.empty()) {
            // YAML-style arguments, one `key: value` per line (plain-string parser, no regex).
            OrderedJson kv    = OrderedJson::object();
            bool all_lines    = true;
            std::size_t start = 0;
            while (start <= body.size()) {
                std::size_t nl = body.find('\n', start);
                if (nl == std::string::npos) { nl = body.size(); }
                const std::string_view line(body.data() + start, nl - start);
                start = nl + 1;
                std::size_t i = 0;
                while (i < line.size() && (line[i] == ' ' || line[i] == '\t' || line[i] == '\r')) {
                    ++i;
                }
                if (i == line.size()) { continue; }
                const std::size_t key_start = i;
                const char c0               = line[i];
                if (!((c0 >= 'A' && c0 <= 'Z') || (c0 >= 'a' && c0 <= 'z') || c0 == '_')) {
                    all_lines = false;
                    break;
                }
                ++i;
                while (i < line.size() && is_ident_char(line[i])) { ++i; }
                const std::string key(line.substr(key_start, i - key_start));
                while (i < line.size() && (line[i] == ' ' || line[i] == '\t' || line[i] == '\r')) {
                    ++i;
                }
                if (i >= line.size() || line[i] != ':') {
                    all_lines = false;
                    break;
                }
                ++i;
                if (i < line.size() && (line[i] == ' ' || line[i] == '\t' || line[i] == '\r')) {
                    ++i;
                }
                std::size_t end = line.size();
                while (end > i && (line[end - 1] == ' ' || line[end - 1] == '\t' ||
                                   line[end - 1] == '\r')) {
                    --end;
                }
                const std::string_view val = line.substr(i, end - i);
                kv[key]                    = parse_atem_value(val, string_params_, name, key);
            }
            if (all_lines && !kv.empty()) { args = std::move(kv); }
        }
        if (message_complete && args.is_discarded() && !body.empty()) {
            // Python-style call syntax: `func_name(key=value, ...)` (linear plain-string scan).
            std::string py_name;
            OrderedJson py_args;
            if (parse_python_call(body, name, string_params_, declared_tools_, py_name, py_args)) {
                if (name.empty() || name == "tool") { name = std::move(py_name); }
                if (!name.empty() && name != "tool") { args = std::move(py_args); }
            }
        }
        if (!args.is_discarded() && args.is_object() && args.size() == 2 &&
            args.contains("name") && args["name"].is_string()) {
            // Safety net: unwrap `{"name": "<tool>", "parameters"|"arguments": {...}}` when the
            // model wraps its arguments one level too deep.
            const char* inner_key = nullptr;
            if (args.contains("parameters") && args["parameters"].is_object()) {
                inner_key = "parameters";
            } else if (args.contains("arguments") && args["arguments"].is_object()) {
                inner_key = "arguments";
            }
            if (inner_key != nullptr) {
                std::string wrapped =
                    normalize_tool_name(args["name"].get<std::string>(), declared_tools_);
                if (!wrapped.empty() && (name.empty() || name == "tool" || wrapped == name)) {
                    if (name.empty() || name == "tool") { name = std::move(wrapped); }
                    args = std::move(args[inner_key]);
                }
            }
        }
        if (!name.empty() && name != "tool" && !args.is_discarded() && args.is_object()) {
            tool_calls_.push_back(
                GeneratedToolCall{std::move(name), dump_json_utf8_safe(args)});
            tool_diag_.structured_call_count++;
        } else {
            std::fprintf(stderr, "[muse] tool message to=%s was not parsed (%zu bytes): %.400s\n",
                         tool_recipient_.c_str(), tool_buf_.size(), tool_buf_.c_str());
        }
    }
    tool_buf_.clear();
    content_tool_capture_ = false;
    content_tool_buf_.clear();
}

bool MuseStreamDecoder::push_token(TokenId tok, std::vector<OutputDelta>& deltas_out) {
    if (raw_trace_.size() < 6000) { raw_trace_ += frontend_.decode_token_bytes(tok, false); }
    if (tok == MuseGlimmerConfig::kEosToken || tok == MuseGlimmerConfig::kEotToken) {
        stopped_by_model_ = true;
        finish(deltas_out);
        return true;
    }
    if (raw_output_) {
        emit_utf8_safe(OutputChannel::Content, frontend_.decode_token_bytes(tok, false), deltas_out);
        return false;
    }

    if (tok == MuseGlimmerConfig::kEomToken) {
        if (state_ == State::InReasoning) {
            flush_utf8_pending(OutputChannel::Reasoning, deltas_out);
        } else if (state_ == State::InContent) {
            if (content_tool_capture_) {
                flush_utf8_pending(OutputChannel::Content, deltas_out);
                parse_atem_buffer(/*message_complete=*/true);
            } else {
                if (!content_probe_.empty()) {
                    emit_utf8_safe(OutputChannel::Content, content_probe_, deltas_out);
                    content_probe_.clear();
                }
                flush_utf8_pending(OutputChannel::Content, deltas_out);
            }
        } else if (state_ == State::InToolCall) {
            parse_atem_buffer(/*message_complete=*/true);
        }
        header_buf_.clear();
        state_ = State::ExpectHeader;
        return false;
    }

    if (tok == 200022 /* <|start|> */) {
        header_buf_.clear();
        state_ = State::ExpectHeader;
        return false;
    }

    if (tok == 200023 /* <|message|> */) {
        const auto to = header_buf_.find("to=");
        if (to == std::string::npos) {
            state_ = State::InContent;
        } else {
            std::size_t e = to + 3;
            while (e < header_buf_.size() &&
                   !std::isspace(static_cast<unsigned char>(header_buf_[e])) &&
                   header_buf_[e] != '<') {
                ++e;
            }
            const std::string recipient = header_buf_.substr(to + 3, e - (to + 3));
            if (recipient == "self") {
                state_ = State::InReasoning;
            } else if (recipient == "user" || recipient == "commentary" || recipient.empty()) {
                state_ = State::InContent;
            } else {
                state_ = State::InToolCall;
                tool_buf_.clear();
                tool_recipient_ = recipient;
            }
        }
        header_buf_.clear();
        return false;
    }

    const std::string bytes = frontend_.decode_token_bytes(tok, /*skip_special=*/true);
    switch (state_) {
    case State::ExpectHeader:
        header_buf_ += bytes;
        // Safety valve: if model outputs ordinary text without a header, route to Content!
        if (header_buf_.size() > 64 && header_buf_.find("to=") == std::string::npos) {
            state_ = State::InContent;
            emit_utf8_safe(OutputChannel::Content, header_buf_, deltas_out);
            header_buf_.clear();
        }
        break;
    case State::InReasoning:
        ++reasoning_tokens_;
        emit_utf8_safe(OutputChannel::Reasoning, bytes, deltas_out);
        break;
    case State::InContent:
        if (!enable_content_tool_capture_) {
            emit_utf8_safe(OutputChannel::Content, bytes, deltas_out);
            break;
        }
        if (content_tool_capture_) {
            content_tool_buf_ += bytes;
            break;
        }
        // Hold back up to 5 bytes that could begin "<atem:" across token boundaries; from the
        // marker onward, capture unconditionally until message/turn end.
        content_probe_ += bytes;
        if (const auto pos = content_probe_.find("<atem:"); pos != std::string::npos) {
            if (pos > 0) {
                emit_utf8_safe(OutputChannel::Content,
                               std::string_view(content_probe_).substr(0, pos), deltas_out);
            }
            content_tool_capture_ = true;
            content_tool_buf_ += content_probe_.substr(pos);
            content_probe_.clear();
        } else {
            static constexpr std::string_view kMarker = "<atem:";
            const std::size_t limit = std::min(kMarker.size() - 1, content_probe_.size());
            std::size_t hold        = 0;
            for (std::size_t len = limit; len >= 1; --len) {
                if (content_probe_.compare(content_probe_.size() - len, len, kMarker.data(), len) ==
                    0) {
                    hold = len;
                    break;
                }
            }
            const std::size_t keep = content_probe_.size() - hold;
            if (keep > 0) {
                emit_utf8_safe(OutputChannel::Content,
                               std::string_view(content_probe_).substr(0, keep), deltas_out);
                content_probe_.erase(0, keep);
            }
        }
        break;
    case State::InToolCall:
        tool_buf_ += bytes;
        break;
    }
    return false;
}

void MuseStreamDecoder::finish(std::vector<OutputDelta>& deltas_out) {
    if (state_ == State::InReasoning) {
        flush_utf8_pending(OutputChannel::Reasoning, deltas_out);
    } else if (state_ == State::InContent) {
        if (content_tool_capture_) {
            // Flush any prose emitted before `<atem:`, then drain captured markup (fail-closed).
            flush_utf8_pending(OutputChannel::Content, deltas_out);
            parse_atem_buffer(/*message_complete=*/stopped_by_model_);
        } else {
            if (!content_probe_.empty()) {
                emit_utf8_safe(OutputChannel::Content, content_probe_, deltas_out);
                content_probe_.clear();
            }
            flush_utf8_pending(OutputChannel::Content, deltas_out);
        }
    } else if (state_ == State::InToolCall) {
        parse_atem_buffer(/*message_complete=*/stopped_by_model_);
    }
    if (!raw_output_ && stopped_by_model_ && tool_calls_.empty() && content_.find_first_not_of(" \t\r\n") == std::string::npos) {
        // A turn with neither an answer nor a tool call: log what the model wrote, so it can be diagnosed.
        std::string shown = raw_trace_.size() > 1500 ? raw_trace_.substr(0, 700) + " [...] " +
                                                           raw_trace_.substr(raw_trace_.size() - 700)
                                                     : raw_trace_;
        for (char& c : shown) { if (c == '\n') { c = ' '; } }
        std::fprintf(stderr, "[muse] turn ended with no answer and no tool call (%zu bytes): %s\n",
                     raw_trace_.size(), shown.c_str());
    }
}

} // namespace ninfer::targets::muse_glimmer
