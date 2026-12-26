#include "targets/muse_glimmer/muse_glimmer_frontend.h"
#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <iostream>
#include <string>
#include <vector>

namespace {

using Json = nlohmann::json;
using namespace ninfer;
using namespace ninfer::targets::muse_glimmer;

// Minimal valid Muse-Glimmer tokenizer.json covering all 256 raw bytes + special tokens.
std::string build_minimal_tokenizer_json() {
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

    Json vocab = Json::object();
    for (std::size_t i = 0; i < bs.size(); ++i) {
        const std::string piece = ninfer::text::unicode_internal::codepoint_to_utf8(cs[i]);
        vocab[piece]            = static_cast<int>(i);
    }

    Json added = Json::array({
        {{"id", 200000}, {"content", "<|begin_of_text|>"}, {"special", true}},
        {{"id", 200001}, {"content", "<|end_of_text|>"}, {"special", true}},
        {{"id", 200007}, {"content", "<|eom|>"}, {"special", true}},
        {{"id", 200008}, {"content", "<|eot|>"}, {"special", true}},
        {{"id", 200022}, {"content", "<|start|>"}, {"special", true}},
        {{"id", 200023}, {"content", "<|message|>"}, {"special", true}},
        {{"id", 200080}, {"content", "<|image_start|>"}, {"special", true}},
        {{"id", 200081}, {"content", "<|image_end|>"}, {"special", true}},
        {{"id", 200092}, {"content", "<|patch|>"}, {"special", true}},
    });

    Json root{
        {"model", {{"vocab", vocab}, {"merges", Json::array()}}},
        {"added_tokens", added},
    };
    return root.dump();
}

int fail(const std::string& msg) {
    std::cerr << "FAIL: " << msg << '\n';
    return 1;
}

std::vector<GeneratedToolCall> decode_turn(const MuseGlimmerFrontend& fe,
                                           std::string_view raw_assistant_turn,
                                           ToolStringParamMap string_params = {}) {
    const auto toks = fe.encode(raw_assistant_turn, /*parse_special_tokens=*/true);
    MuseStreamDecoder dec(fe, /*raw_output=*/false, /*starts_in_content=*/false,
                          std::move(string_params));
    std::vector<OutputDelta> deltas;
    for (TokenId tok : toks) {
        if (dec.push_token(tok, deltas)) { break; }
    }
    dec.finish(deltas);
    return dec.tool_calls();
}

} // namespace

int main() {
    MuseGlimmerFrontend fe(build_minimal_tokenizer_json());

    // 1. Capabilities include effort=high.
    {
        const auto caps = fe.prompt_capabilities();
        if (!caps.reasoning_effort.low || !caps.reasoning_effort.medium ||
            !caps.reasoning_effort.high || !caps.reasoning_effort.xhigh) {
            return fail("MuseGlimmerFrontend should advertise low/medium/high/xhigh effort");
        }
    }

    // 2. System prompt matches Meta's template: ATEM format, commentary recipient, key order, high=256.
    ToolStringParamMap prepared_string_params;
    {
        PromptInput input;
        input.options.enable_thinking  = true;
        input.options.reasoning_effort = ReasoningEffort::High;
        input.options.tool_jsons.push_back(
            R"({"type":"function","function":{"name":"convert_length","description":"Convert length units","parameters":{"type":"object","properties":{"z_year":{"type":"string"},"value":{"type":"number"},"a_unit":{"type":"string"}},"required":["z_year","value","a_unit"]}}})");
        ChatMessage user;
        user.role = ChatRole::User;
        MessagePart user_text;
        user_text.kind = MessagePartKind::Text;
        user_text.text = "How many kilometres are 26.2 miles?";
        user.parts.push_back(std::move(user_text));
        input.messages.push_back(std::move(user));

        const auto prepared        = fe.prepare(input);
        prepared_string_params     = prepared.string_params_by_tool;
        const std::string rendered = fe.decode(prepared.token_ids, /*skip_special=*/false);

        const std::vector<std::string> required_snippets = {
            "<atem:function_calls>",
            "<atem:invoke name=\"$FUNCTION_NAME\">",
            "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>",
            "String and scalar parameters should be specified as is",
            "Tool Use Constraints:\nYou can only invoke one tool call in a single message.",
            "Reasoning strength: 256.",
            "Use the appropriate recipient for each message:",
            "- \"commentary\": user-visible intermediate updates",
            "# Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., convert_length)\", \"user\".",
        };
        for (const auto& s : required_snippets) {
            if (rendered.find(s) == std::string::npos) {
                return fail("Rendered system prompt missing expected snippet: " + s);
            }
        }
        // Verify original key order in schema is preserved (`z_year` before `a_unit`).
        const auto pos_z = rendered.find("\"z_year\"");
        const auto pos_a = rendered.find("\"a_unit\"");
        if (pos_z == std::string::npos || pos_a == std::string::npos || pos_z >= pos_a) {
            return fail("Tool schema key order was not preserved");
        }
    }

    // 3. Standard ATEM tool call + schema-aware string typing ("2026" stays string, 26.2 is number).
    {
        const auto calls = decode_turn(
            fe,
            "<|start|>assistant to=convert_length<|message|>"
            "<atem:function_calls>\n"
            "<atem:invoke name=\"convert_length\">\n"
            "<atem:parameter name=\"z_year\">2026</atem:parameter>\n"
            "<atem:parameter name=\"a_unit\">kilometre</atem:parameter>\n"
            "<atem:parameter name=\"value\">26.2</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls><|eot|>",
            prepared_string_params);
        if (calls.size() != 1 || calls[0].name != "convert_length") {
            return fail("Standard ATEM tool call did not parse");
        }
        const Json args = Json::parse(calls[0].arguments_json);
        if (!args["z_year"].is_string() || args["z_year"] != "2026" ||
            args["a_unit"] != "kilometre" || !args["value"].is_number() || args["value"] != 26.2) {
            return fail("Schema-aware ATEM arguments mismatch: " + calls[0].arguments_json);
        }
    }

    // 4. Safety net: unwrap `{"name":"convert_length","parameters":{...}}` and `arguments`.
    {
        const auto calls = decode_turn(
            fe,
            "<|start|>assistant to=convert_length<|message|>"
            R"({"name":"convert_length","parameters":{"from_unit":"mile","to_unit":"kilometre","value":26.2}})"
            "<|eot|>");
        if (calls.size() != 1 || calls[0].name != "convert_length") {
            return fail("Wrapped parameters JSON tool call did not parse");
        }
        const Json args = Json::parse(calls[0].arguments_json);
        if (args.contains("parameters") || args["value"] != 26.2) {
            return fail("Wrapped parameters JSON was not unwrapped: " + calls[0].arguments_json);
        }
    }
    {
        const auto calls = decode_turn(
            fe,
            "<|start|>assistant to=convert_length<|message|>"
            R"({"arguments":{"from_unit":"fathom","to_unit":"metre","value":5},"name":"convert_length"})"
            "<|eot|>");
        if (calls.size() != 1 || calls[0].name != "convert_length") {
            return fail("Wrapped arguments JSON tool call did not parse");
        }
        const Json args = Json::parse(calls[0].arguments_json);
        if (args.contains("arguments") || args["value"] != 5) {
            return fail("Wrapped arguments JSON was not unwrapped: " + calls[0].arguments_json);
        }
    }
    {
        const auto calls = decode_turn(
            fe,
            "<|start|>assistant to=tool<|message|>"
            R"({"name":"convert_length","parameters":{"from_unit":"mile","to_unit":"kilometre","value":10}})"
            "<|eot|>");
        if (calls.size() != 1 || calls[0].name != "convert_length") {
            return fail("Wrapped JSON to=tool did not adopt inner name");
        }
    }
    {
        const auto calls = decode_turn(
            fe,
            "<|start|>assistant to=create_widget<|message|>"
            R"({"name":"my_widget","parameters":{"color":"red"}})"
            "<|eot|>");
        if (calls.size() != 1 || calls[0].name != "create_widget") {
            return fail("Non-wrapped tool call with name+parameters fields did not parse");
        }
        const Json args = Json::parse(calls[0].arguments_json);
        if (args["name"] != "my_widget" || args["parameters"]["color"] != "red") {
            return fail("False-positive unwrap occurred: " + calls[0].arguments_json);
        }
    }

    // 5. Long ATEM argument (60,000 chars) must not stack-overflow and must round-trip exactly.
    {
        const std::string huge(60000, 'x');
        const std::string turn =
            "<|start|>assistant to=write_file<|message|>"
            "<atem:function_calls>\n"
            "<atem:invoke name=\"write_file\">\n"
            "<atem:parameter name=\"content\">" +
            huge +
            "</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls><|eot|>";
        const auto calls = decode_turn(fe, turn);
        if (calls.size() != 1 || calls[0].name != "write_file") {
            return fail("60,000-char ATEM tool call did not parse");
        }
        const Json args = Json::parse(calls[0].arguments_json);
        if (args["content"].get<std::string>() != huge) {
            return fail("60,000-char ATEM argument content mismatch");
        }
    }

    // 6. Tool names starting with `user`, `self`, or `commentary` (e.g. `user_search`) are tool calls!
    {
        const auto calls = decode_turn(
            fe,
            "<|start|>assistant to=user_search<|message|>"
            "<atem:function_calls>\n"
            "<atem:invoke name=\"user_search\">\n"
            "<atem:parameter name=\"query\">alice</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls><|eot|>");
        if (calls.size() != 1 || calls[0].name != "user_search") {
            return fail("Tool named user_search was misrouted instead of parsed as tool call");
        }
        const Json args = Json::parse(calls[0].arguments_json);
        if (args["query"] != "alice") {
            return fail("user_search query argument mismatch");
        }
    }

    // 7. Cut UTF-8 multi-byte character inside a tool argument or content must NOT throw.
    {
        // Build a tool call whose parameter value contains a truncated 4-byte emoji (\xF0\x9F).
        std::string raw_bytes =
            "<|start|>assistant to=echo<|message|>"
            "<atem:function_calls>\n"
            "<atem:invoke name=\"echo\">\n"
            "<atem:parameter name=\"text\">hi \xF0\x9F</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls><|eot|>";
        // Feed special tokens + single-byte tokens directly so raw invalid UTF-8 reaches the decoder.
        MuseStreamDecoder dec(fe, /*raw_output=*/false, /*starts_in_content=*/false);
        std::vector<OutputDelta> deltas;
        const auto push_raw_ascii = [&](std::string_view s) {
            for (TokenId t : fe.encode(s, true)) { dec.push_token(t, deltas); }
        };
        push_raw_ascii(
            "<|start|>assistant to=echo<|message|><atem:function_calls>\n"
            "<atem:invoke name=\"echo\">\n<atem:parameter name=\"text\">hi ");
        // Feed raw bytes 0xF0, 0x9F (truncated emoji) via their single-byte vocab IDs:
        // Find single-byte IDs by encoding their ByteLevel codepoints or looking up via decode.
        int tok_f0 = -1, tok_9f = -1;
        for (int id = 0; id < 256; ++id) {
            const std::string b = fe.decode_token_bytes(id, false);
            if (b.size() == 1 && static_cast<unsigned char>(b[0]) == 0xF0) tok_f0 = id;
            if (b.size() == 1 && static_cast<unsigned char>(b[0]) == 0x9F) tok_9f = id;
        }
        if (tok_f0 < 0 || tok_9f < 0) { return fail("Could not find raw byte tokens 0xF0/0x9F"); }
        dec.push_token(tok_f0, deltas);
        dec.push_token(tok_9f, deltas);
        push_raw_ascii("</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>");
        dec.finish(deltas);
        if (dec.tool_calls().size() != 1) {
            return fail("Tool call with cut UTF-8 did not parse");
        }
        // Must be valid JSON and valid UTF-8 (dump must not throw).
        const Json parsed = Json::parse(dec.tool_calls()[0].arguments_json);
        (void)parsed.dump();
    }

    // 8. Output-limit truncation inside `key: value` or bare-parameter call must NOT emit a partial call.
    {
        // Truncated (no <|eot|> / <|eom|>) key: value call
        const auto cut_kv = decode_turn(
            fe,
            "<|start|>assistant to=edit_file<|message|>"
            "file_path: api.py\nline: 12");
        if (!cut_kv.empty()) {
            return fail("Truncated key: value tool call should not be emitted");
        }
        // Complete (<|eot|>) key: value call IS emitted
        const auto ok_kv = decode_turn(
            fe,
            "<|start|>assistant to=edit_file<|message|>"
            "file_path: api.py\nline: 12<|eot|>");
        if (ok_kv.size() != 1 || ok_kv[0].name != "edit_file") {
            return fail("Complete key: value tool call should be emitted");
        }
        // Truncated bare-parameter call (no <|eot|> / <|eom|>)
        const auto cut_bare = decode_turn(
            fe,
            "<|start|>assistant to=edit_file<|message|>"
            "<atem:parameter name=\"file_path\">api.py</atem:parameter>\n"
            "<atem:parameter name=\"content\">partial");
        if (!cut_bare.empty()) {
            return fail("Truncated bare-parameter tool call should not be emitted");
        }
        // Complete bare-parameter call IS emitted
        const auto ok_bare = decode_turn(
            fe,
            "<|start|>assistant to=edit_file<|message|>"
            "<atem:parameter name=\"file_path\">api.py</atem:parameter><|eot|>");
        if (ok_bare.size() != 1 || ok_bare[0].name != "edit_file") {
            return fail("Complete bare-parameter tool call should be emitted");
        }
    }

    std::cout << "muse_glimmer frontend tests passed\n";
    return 0;
}
