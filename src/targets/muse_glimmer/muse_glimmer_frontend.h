#pragma once

#include "ninfer/types.h"
#include "targets/muse_glimmer/muse_glimmer_engine.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ninfer::targets::muse_glimmer {

// Fast open-addressed BPE merge table (single contiguous array, cache-line friendly).
class MuseBpeMergeTable {
public:
    struct Entry {
        std::uint64_t key = 0;
        int rank          = 0;
        int result        = -1;
    };

    void reset(std::size_t rule_count) {
        std::size_t cap = 1;
        while (cap < rule_count * 2U + 16U) { cap <<= 1U; }
        slots_.assign(cap, Entry{});
        mask_ = cap - 1U;
    }

    void insert(std::uint64_t key, int rank, int result) {
        std::uint64_t idx = mix(key) & mask_;
        while (slots_[idx].result >= 0) {
            if (slots_[idx].key == key) { return; }
            idx = (idx + 1U) & mask_;
        }
        slots_[idx] = Entry{key, rank, result};
    }

    [[nodiscard]] const Entry* find(std::uint64_t key) const noexcept {
        std::uint64_t idx = mix(key) & mask_;
        while (true) {
            const Entry& e = slots_[idx];
            if (e.result < 0) { return nullptr; }
            if (e.key == key) { return &e; }
            idx = (idx + 1U) & mask_;
        }
    }

private:
    static std::uint64_t mix(std::uint64_t key) noexcept {
        key += 0x9e3779b97f4a7c15ULL;
        key = (key ^ (key >> 30U)) * 0xbf58476d1ce4e5b9ULL;
        key = (key ^ (key >> 27U)) * 0x94d049bb133111ebULL;
        return key ^ (key >> 31U);
    }

    std::vector<Entry> slots_ = std::vector<Entry>(1);
    std::uint64_t mask_       = 0;
};

using ToolStringParamMap = std::unordered_map<std::string, std::unordered_set<std::string>>;
using DeclaredToolSet    = std::unordered_set<std::string>;

struct MusePreparedPrompt {
    std::vector<TokenId> token_ids;
    std::vector<VisionImageInput> images;
    bool starts_in_content = false; // true when prompt ends with `<|start|>assistant to=user<|message|>`
    bool allow_prefix_identity = true;
    bool has_tools             = false;
    // Tool name -> parameter names declared as `"type": "string"` in the tool's JSONSchema.
    ToolStringParamMap string_params_by_tool;
    // Exact declared function names from tool definitions (used to strip hallucinated namespaces).
    DeclaredToolSet declared_tools;
};

class MuseGlimmerFrontend {
public:
    explicit MuseGlimmerFrontend(std::string_view tokenizer_json);

    [[nodiscard]] std::vector<TokenId> encode(std::string_view text,
                                              bool parse_special_tokens = true) const;
    [[nodiscard]] std::string decode_token_bytes(TokenId id, bool skip_special = false) const;
    [[nodiscard]] std::string decode(std::span<const TokenId> ids, bool skip_special = false) const;
    [[nodiscard]] bool is_special_token(TokenId id) const noexcept;

    [[nodiscard]] MusePreparedPrompt prepare(const PromptInput& input) const;
    [[nodiscard]] MusePreparedPrompt prepare_tokens(std::vector<TokenId> token_ids,
                                                    bool allow_prefix_identity = true) const;
    [[nodiscard]] std::uint32_t count_tokens(const PromptInput& input) const;
    [[nodiscard]] PromptCapabilities prompt_capabilities() const noexcept;
    [[nodiscard]] static ModelSamplingDefaults sampling_defaults() noexcept;

private:
    struct AddedTok {
        int id = -1;
        std::string content;
        bool special = false;
    };

    void encode_ordinary(std::string_view text, std::vector<TokenId>& out) const;
    void encode_word_bytes(std::string_view bytes, std::vector<TokenId>& out) const;

    std::vector<std::string> id_to_bytes_;
    std::vector<bool> is_special_;
    std::array<int, 256> byte_to_id_{};
    MuseBpeMergeTable merges_;
    std::vector<AddedTok> added_tokens_;
    std::array<std::vector<std::size_t>, 256> added_by_first_byte_;
};

// Streaming parser for Muse-Glimmer assistant turns:
//   - `<|start|>assistant to=self<|message|>...<|eom|>` -> OutputChannel::Reasoning
//   - `<|start|>assistant to=user<|message|>...<|eot|>` -> OutputChannel::Content
//   - `<atem:function_calls>...</atem:function_calls>`  -> GeneratedToolCall
class MuseStreamDecoder {
public:
    MuseStreamDecoder(const MuseGlimmerFrontend& frontend, bool raw_output,
                      bool starts_in_content, ToolStringParamMap string_params = {},
                      bool enable_content_tool_capture = false,
                      DeclaredToolSet declared_tools = {});

    // Feeds one generated token. Appends any newly ready streaming deltas to `deltas_out`.
    // Returns true if a model EOS/EOT stop token was reached.
    bool push_token(TokenId tok, std::vector<OutputDelta>& deltas_out);

    // Flushes any buffered trailing UTF-8 / tool-call markup at end of generation.
    void finish(std::vector<OutputDelta>& deltas_out);

    [[nodiscard]] const std::string& content() const noexcept { return content_; }
    [[nodiscard]] const std::string& reasoning() const noexcept { return reasoning_; }
    [[nodiscard]] const std::vector<GeneratedToolCall>& tool_calls() const noexcept {
        return tool_calls_;
    }
    [[nodiscard]] const ToolCallParseDiagnostics& tool_call_diagnostics() const noexcept {
        return tool_diag_;
    }
    [[nodiscard]] std::uint32_t reasoning_tokens() const noexcept { return reasoning_tokens_; }
    [[nodiscard]] bool in_reasoning() const noexcept { return state_ == State::InReasoning; }

private:
    enum class State {
        ExpectHeader,
        InReasoning,
        InContent,
        InToolCall,
    };

    void emit_utf8_safe(OutputChannel ch, std::string_view raw_bytes,
                        std::vector<OutputDelta>& deltas_out);
    void flush_utf8_pending(OutputChannel ch, std::vector<OutputDelta>& deltas_out);
    void parse_atem_buffer(bool message_complete);

    const MuseGlimmerFrontend& frontend_;
    bool raw_output_ = false;
    State state_     = State::ExpectHeader;
    ToolStringParamMap string_params_;
    DeclaredToolSet declared_tools_;
    bool enable_content_tool_capture_ = false;
    std::string header_buf_;
    std::string pending_utf8_;
    std::string tool_buf_;
    std::string tool_recipient_; // the `to=` recipient of the tool message being buffered
    std::string content_tool_buf_;      // ATEM markup emitted inside the content channel
    bool content_tool_capture_ = false; // capturing content-channel markup from first `<atem:` to drain
    std::string content_probe_;         // cross-token holdback while scanning for `<atem:`
    bool stopped_by_model_ = false; // the model ended the turn (EOS/EOT), not an output limit or a cancel
    std::string raw_trace_;      // the turn's raw text with special tokens (first 6,000 bytes), logged on an empty turn
    std::string content_;
    std::string reasoning_;
    std::vector<GeneratedToolCall> tool_calls_;
    ToolCallParseDiagnostics tool_diag_;
    std::uint32_t reasoning_tokens_ = 0;
};

} // namespace ninfer::targets::muse_glimmer
