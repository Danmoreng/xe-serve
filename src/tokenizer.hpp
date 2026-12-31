// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include "thinking_budget.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct ChatToolCall {
    std::string id;
    std::string name;
    std::string arguments_json; // JSON object string, e.g. "{"city":"Madrid"}", in the key order the request carries
                                // (the client's, or the stored response's with previous_response_id);
                                // parse_message_tool_calls rejects anything else and maps a missing, null or blank
                                // value to "{}".
    std::string arguments_raw{};  // a string `arguments` as sent (chat messages, Responses input items), compacted
                                  // outside strings; only the O11y-1 Flash renderer reads it (its template passes
                                  // string arguments through as text). Empty for object arguments and for text that
                                  // is not strict JSON (raw control characters, invalid escapes, duplicate keys).
};

struct ChatContentPart {
    enum class Kind { Text, Image };
    Kind kind = Kind::Text;
    std::string text;
    int num_image_tokens = 0; // for Kind::Image: (grid_h / 2) * (grid_w / 2)
    int image_cols = 0;       // for Kind::Image: merged tokens per row (grid_w / 2); NemoChonk emits [IMG_BREAK] per row
};

struct ChatAssistantBlock {
    enum class Kind { Thinking, Text, ToolCall };
    Kind kind = Kind::Text;
    std::string text;       // Thinking/Text: exact block text
    int tool_index = -1;    // ToolCall: index into ChatMessage::tool_calls
};

struct ChatMessage {
    std::string role;
    std::string content;
    std::string reasoning = {};                // assistant turns only: rendered inside the template's reasoning block
    std::string tool_call_id = {};             // tool turns only: correlates with preceding assistant.tool_calls[].id
    std::vector<ChatToolCall> tool_calls = {}; // assistant turns only
    std::vector<ChatContentPart> parts = {};   // optional multimodal content parts (text + image placeholders)
    std::string name = {};                     // optional tool name (muse_glimmer tool turns)
    // Assistant content blocks in chronological order (Anthropic Messages / rich clients). When
    // non-empty, templates that preserve block order render these instead of collapsing reasoning,
    // text and tool calls into the legacy three fields.
    std::vector<ChatAssistantBlock> blocks = {};
};

struct ReasoningDelta {
    std::string reasoning;
    std::string content;
};

// Thinking-effort levels the chat templates can express (Qwen4: "Reasoning effort is set to <x>.").
enum class ThinkEffort { Off = 0, Low = 1, High = 2, XHigh = 3 };

inline const char* think_effort_name(ThinkEffort e) {
    switch (e) {
        case ThinkEffort::Off:   return "off";
        case ThinkEffort::Low:   return "low";
        case ThinkEffort::High:  return "high";
        case ThinkEffort::XHigh: return "xhigh";
    }
    return "high";
}

// Parses CLI/API reasoning-effort tier strings (off|none|low|minimal|medium|high|xhigh|max|ultra).
// Qwen4 native tiers are: off, low, high, xhigh (medium maps to high; minimal->low; max/ultra->xhigh).
inline bool parse_think_effort_str(const std::string& raw, ThinkEffort& out) {
    std::string k;
    k.reserve(raw.size());
    for (unsigned char c : raw) {
        if (c <= ' ') continue;
        k.push_back((c >= 'A' && c <= 'Z') ? char(c - 'A' + 'a') : char(c));
    }
    if (k == "off" || k == "none" || k == "false" || k == "0" || k == "disabled") { out = ThinkEffort::Off; return true; }
    if (k == "low" || k == "minimal") { out = ThinkEffort::Low; return true; }
    if (k == "high" || k == "medium") { out = ThinkEffort::High; return true; }
    if (k == "xhigh" || k == "max" || k == "ultra") { out = ThinkEffort::XHigh; return true; }
    return false;
}

// One family name per architecture, applied once where a checkpoint's model_type is read (detect_model_type).
// Templates, reasoning tags and engines know only these names.
inline std::string canonical_model_family(const std::string& model_type) {
    if (model_type == "gemma4_text" || model_type == "gemma4_unified" || model_type == "gemma4_unified_text") return "gemma4";
    if (model_type == "deepseek_v41_text") return "deepseek_v41";
    if (model_type == "glm5_next_text") return "glm5_next";
    if (model_type == "mistral5" || model_type == "mistral_large5" || model_type == "nemochonk_text") return "nemochonk";
    if (model_type == "muse_glimmer" || model_type == "muse_glimmer_text") return "muse_glimmer";
    if (model_type == "hy_v4_flash" || model_type == "hy_v4_flash_text") return "hy_v4_flash";
    if (model_type == "minicpmo" || model_type == "minicpmo55") return "minicpmo";
    return model_type;
}

// Where the prompt leaves the model's reasoning block (Tokenizer::prompt_reasoning).
enum class PromptReasoning {
    None,    // no reasoning block is open: the model may open one
    Open,    // the prompt opened the block (thinking on): generation starts as reasoning
    Closed,  // the prompt ends with an empty block it closed (thinking off): the turn's reasoning is over
    Unknown, // the prompt stops inside the open tag (Gemma-4 "<|channel>" without its "thought\n" header):
             // nothing can follow it exactly, so a thinking budget is refused
};

struct ChatTemplateOptions {
    bool add_generation_prompt = true;
    bool enable_thinking = true;
    ThinkEffort effort = ThinkEffort::High; // only meaningful while enable_thinking is true
    bool effort_explicit = false;           // true when request/CLI explicitly set reasoning_effort
    bool is_medium_effort = false;          // true when explicit reasoning_effort was "medium"
    int effort_numeric = 0;                 // deepseek_v41: optional integer effort in [1, 100]; 0 uses named effort
    bool preserve_thinking = true;          // Qwen4 / O11y-1 Flash: keep reasoning of every assistant turn
    std::vector<std::string> tools_json;    // canonical compact JSON strings for each OpenAI tool spec
    std::string tool_choice_mode;           // "", "auto", "none", "required", "function"
    std::string tool_choice_name;           // required when tool_choice_mode == "function"
    std::string current_date;               // muse_glimmer: optional YYYY-MM-DD for "Current date: ..."
};

// Muse Glimmer reasoning_effort tiers: low (8), medium (32), high (256), xhigh (512; default).
inline int muse_glimmer_reasoning_strength(const ChatTemplateOptions& opt) {
    if (!opt.enable_thinking || opt.effort == ThinkEffort::Off) return 8;
    if (!opt.effort_explicit) return 512; // default: xhigh
    if (opt.effort == ThinkEffort::Low) return 8;
    if (opt.effort == ThinkEffort::High && opt.is_medium_effort) return 32;
    if (opt.effort == ThinkEffort::High) return 256;
    return 512;
}

inline const char* muse_glimmer_reasoning_tier_name(const ChatTemplateOptions& opt) {
    if (!opt.enable_thinking || opt.effort == ThinkEffort::Off) return "low";
    if (!opt.effort_explicit) return "xhigh";
    if (opt.effort == ThinkEffort::Low) return "low";
    if (opt.effort == ThinkEffort::High && opt.is_medium_effort) return "medium";
    if (opt.effort == ThinkEffort::High) return "high";
    return "xhigh";
}

class Tokenizer {
    // One piece of a rendered chat prompt. `scaffold` text is template-owned and may contain
    // control tokens; request text (message content / reasoning) is encoded with special tokens
    // disabled so chat markup typed by a user can never become a control token.
    struct ChatSpan {
        std::string text;
        bool scaffold = false;
        int32_t direct_token = -1;
        int direct_count = 0;
        bool operator==(const ChatSpan&) const = default;
    };

public:
    // Only the rendered prefix can be shared. A new request may change earlier
    // spans through template options, tool ordering, or reasoning visibility.
    class ChatEncoding {
        friend class Tokenizer;
        const Tokenizer* owner_ = nullptr;
        std::vector<ChatSpan> spans_;
        std::vector<size_t> ends_;
        std::vector<int32_t> ids_;
    public:
        bool empty() const { return ids_.empty(); }
        size_t allocation_bytes() const {
            size_t bytes = spans_.capacity() * sizeof(ChatSpan) + ends_.capacity() * sizeof(size_t)
                         + ids_.capacity() * sizeof(int32_t);
            for (const auto& s : spans_) bytes += s.text.capacity() + 1;
            return bytes;
        }
    };
    struct ChatReuse {
        const ChatEncoding* previous = nullptr;
        ChatEncoding* capture = nullptr;
        size_t reused_tokens = 0;
        size_t capture_limit = SIZE_MAX;
    };

    enum class Mode {
        ByteLevelQwen2,
        ByteLevelGpt2,
        ByteLevelO200k,
        ByteLevelDeepseek,
        MetaspaceFirst,
        ReplaceSpace,
        TekkenV15,
    };

    bool load(const std::string& model_dir);
    bool is_loaded() const { return loaded_; }
    size_t vocab_size() const { return id_to_token_.size(); }
    Mode mode() const { return mode_; }
    // grafanalabs/o11y-1-flash chat_template.jinja (revision fa9d1604) that the C++ renderer reproduces.
    static constexpr const char* kO11yFlashChatTemplateSha256 =
        "3722d48a6c46eeafef1aeff9295620e5544325adb7d48b72dabedb0ca4f30ee9";
    bool is_o11y_flash_template() const { return is_o11y_flash_; }
    // Non-empty when the checkpoint's template carries the O11y-1 Flash markers but has another SHA-256.
    const std::string& o11y_template_unknown_sha256() const { return o11y_template_unknown_sha256_; }
    void set_o11y_flash_template(bool v) {
        is_o11y_flash_ = v;
        if (v) o11y_template_unknown_sha256_.clear();
    }
    // Qwen3.8-Flash-Next (qwen4_exp) chat_template.jinja that the C++ renderer reproduces.
    static constexpr const char* kQwen38FlashNextChatTemplateSha256 =
        "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041";
    bool is_qwen38_flash_template() const { return is_qwen38_flash_; }
    const std::string& qwen38_template_unknown_sha256() const { return qwen38_template_unknown_sha256_; }
    void set_qwen38_flash_template(bool v) {
        is_qwen38_flash_ = v;
        if (v) qwen38_template_unknown_sha256_.clear();
    }

    // Message roles a request may carry. Anything else is refused by the HTTP layer before it can
    // reach a template: the role name is spliced into control-token scaffolding.
    bool supports_tool_calling(const std::string& model_family) const;
    static bool is_supported_role(const std::string& role);

    std::vector<int32_t> encode(const std::string& text, bool add_bos = false, bool allow_special = true) const;
    std::vector<int32_t> encode_chat(
        const std::string& model_family,
        const std::vector<ChatMessage>& messages,
        const ChatTemplateOptions& opt, ChatReuse* reuse = nullptr) const;
    // Encodes `messages` once and also computes the exact token prefix length of the leading
    // `prefix_msg_count` messages (when `prefix_msg_count > 0 && prefix_msg_count < messages.size()`)
    // without re-tokenizing shared spans. Sets `*out_prefix_tokens = 0` when the prefix template does
    // not match an exact token prefix of the full rendered chat.
    std::vector<int32_t> encode_chat_with_prefix(
        const std::string& model_family,
        const std::vector<ChatMessage>& messages,
        const ChatTemplateOptions& opt,
        size_t prefix_msg_count,
        int* out_prefix_tokens, ChatReuse* reuse = nullptr) const;
    // Legacy convenience overload: thinking on at the default (high) effort, or off.
    std::vector<int32_t> encode_chat(
        const std::string& model_family,
        const std::vector<ChatMessage>& messages,
        bool add_generation_prompt,
        bool enable_thinking) const;
    // Reasoning state the final prompt ids leave the model in, read from the family's reasoning tags in those ids
    // (not from request flags). The single source for the reasoning splitter, the thinking budget and structured
    // output, on every entry point: chat, completions, Messages, Responses, the REPL and CLI prompts.
    // `tool_choice_prefill` is the request's chat_tool_choice_prefill: the template renders it right after the empty
    // block of a thinking-off prompt.
    PromptReasoning prompt_reasoning(const std::string& model_family, const std::vector<int32_t>& prompt_ids,
                                     const std::string& tool_choice_prefill = "") const;
    // The family's reasoning-block tokens in this vocabulary, for xe2::ThinkingBudget. Ids are -1 when the
    // tag is not a control token here (a Llama-3 vocabulary has no <think>), and then no budget applies.
    xe2::ReasoningBlock reasoning_block(const std::string& model_family) const;
    // Assistant prefix forced by tool_choice="required" / {"type":"function",...} when thinking is off.
    std::string chat_tool_choice_prefill(const std::string& model_family, const ChatTemplateOptions& opt) const;
    // Indices of the messages carrying image parts, in the order the template renders their
    // <|image_pad|> runs. Tool turns may be reordered to match assistant.tool_calls[].id, so this can
    // differ from request order; request images must be passed to the vision encoder in this order.
    std::vector<size_t> chat_image_message_order(const std::string& model_family,
                                                 const std::vector<ChatMessage>& messages,
                                                 const ChatTemplateOptions& opt) const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = true) const;
    std::string decode_token_raw(int32_t id, bool skip_special = false) const;
    // Zero-allocation O(1) view into the pre-decoded token byte arena (valid for the Tokenizer lifetime).
    std::string_view decode_token_bytes_view(int32_t id, bool skip_special = false) const;
    bool is_special_token(int32_t id) const;
    int32_t token_to_id(const std::string& tok) const;

    // Built-in chat templates matching HF apply_chat_template for all supported families
    std::string apply_chat_template(
        const std::string& model_family,
        const std::vector<ChatMessage>& messages,
        bool add_generation_prompt = true,
        bool enable_thinking = true) const;
    std::string apply_chat_template(
        const std::string& model_family,
        const std::vector<ChatMessage>& messages,
        const ChatTemplateOptions& opt) const;

    // Stateful UTF-8 streaming decoder (buffers incomplete multi-byte UTF-8 across tokens)
    class StreamDecoder {
    public:
        explicit StreamDecoder(const Tokenizer& tok, bool skip_special = true, bool strip_initial_space = true)
            : tok_(tok), skip_special_(skip_special), strip_initial_space_(strip_initial_space) {}
        std::string push(int32_t id);
        std::string finish();
        size_t buffered_bytes() const { return pending_bytes_.size(); }
    private:
        const Tokenizer& tok_;
        bool skip_special_ = true;
        bool strip_initial_space_ = true;
        bool first_emitted_ = false;
        std::string pending_bytes_;
    };

    // Stateful reasoning/content splitter for OpenAI chat completions. After a Closed prompt, a block
    // the model opens anyway is held back: reasoning if it closes, content if it never does.
    class ReasoningSplitter {
    public:
        explicit ReasoningSplitter(const std::string& model_family, PromptReasoning prompt);
        const std::string& start_tag() const { return start_tag_; }
        const std::string& end_tag() const { return end_tag_; }
        // Tool requests: this token (the <tool_call> special token) also ends an open reasoning block,
        // and is passed on as content so the tool-call parser sees it. -1 (default) = only end_tag().
        void set_tool_call_token(int32_t id) { tool_call_id_ = id; }
        // The id of the real close token. It always ends the reasoning block; a text-spelling of
        // the end tag directly after a backtick is a quote inside the reasoning and does not.
        void set_end_tag_token(int32_t id) { end_tag_id_ = id; }
        ReasoningDelta push(int32_t id, const std::string& decoded_piece, int token_units = 1);
        ReasoningDelta finish();
        size_t buffered_bytes() const { return hold_.size(); }
        // O(1) incremental count of generated reasoning tokens (excluding control tags and discarded empty blocks).
        int reasoning_tokens() const { return reasoning_tokens_; }
    private:
        ReasoningDelta push_gemma4(int32_t id, const std::string& decoded_piece, int token_units);
        ReasoningDelta push_muse_glimmer(int32_t id, const std::string& decoded_piece, int token_units);
        enum class MuseState { Header, BodySelf, BodyContent };
        std::string family_;
        bool in_thinking_ = false;
        bool seen_end_ = false;
        bool trim_nl_after_end_ = false;
        bool hold_block_ = false; // prompt closed reasoning: emit a model-opened block only once it closes
        MuseState muse_state_ = MuseState::Header;
        int32_t tool_call_id_ = -1;
        int32_t end_tag_id_ = -1;
        // Last character flushed into the reasoning: a quote right before a held partial tag has
        // already left hold_, so the quote guard must still see it when the tag completes at 0.
        char last_out_ = 0;
        bool ended_by_tool_call_ = false;
        int reasoning_tokens_ = 0;
        int held_reasoning_tokens_ = 0;
        std::string hold_;
        std::string end_tag_;
        std::string start_tag_;
    };

private:
    struct AddedToken {
        int32_t id = -1;
        std::string content;
        bool special = false;
        bool lstrip = false;
        bool rstrip = false;
    };

    struct MergeEntry {
        uint32_t rank = 0;
        int32_t merged_id = -1;
    };
    struct BpeWorkspace;

    bool loaded_ = false;
    Mode mode_ = Mode::ByteLevelQwen2;
    bool byte_fallback_ = false;
    bool strip_leading_space_ = false;
    bool gemma4_native_thinking_ = false;
    bool can_split_before_metaspace_ = false;
    bool is_o11y_flash_ = false;
    std::string o11y_template_unknown_sha256_;
    bool is_qwen38_flash_ = false;
    std::string qwen38_template_unknown_sha256_;
    int32_t bos_id_ = -1;

    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, int32_t> vocab_;
    std::unordered_map<uint64_t, MergeEntry> merges_; // (id_a << 32) | id_b -> {rank, merged_id}
    std::array<int32_t, 128> ascii_char_id_{};
    std::array<int32_t, 256> byte_level_id_{};
    std::array<int32_t, 256> byte_fallback_id_{};
    std::unordered_set<int32_t> special_ids_;
    std::vector<AddedToken> added_tokens_;
    std::array<std::vector<size_t>, 256> added_by_first_byte_;

    // Renders the template, then fails closed (std::invalid_argument) when a message carries image
    // parts the template did not render: every image must become exactly one <|image_pad|> run.
    void build_chat_spans(const std::string& model_family, const std::vector<ChatMessage>& messages,
                          const ChatTemplateOptions& opt, std::vector<ChatSpan>& spans) const;
    // `image_msgs` receives every message whose image parts were rendered as vision spans.
    void render_chat_spans(const std::string& model_family, const std::vector<ChatMessage>& messages,
                           const ChatTemplateOptions& opt, std::vector<ChatSpan>& spans,
                           std::vector<const ChatMessage*>& image_msgs) const;

    // GPT-2 ByteLevel tables
    std::array<std::string, 256> byte_to_utf8_;
    std::unordered_map<uint32_t, uint8_t> cp_to_byte_;
    std::array<int16_t, 512> cp_to_byte_lut_{}; // direct O(1) LUT for all GPT-2 byte-level codepoints (0..323)

    // Pre-decoded flat byte arena populated once at load() for O(1) zero-alloc token decoding & StreamDecoder.
    std::vector<uint8_t> is_special_vec_;
    std::vector<uint8_t> is_valid_utf8_vec_;
    std::string decoded_arena_;
    std::vector<uint32_t> decoded_offsets_;

    // Tekken v15 (tiktoken rank-based BPE) tables
    int32_t tekken_num_special_ = 0;
    std::unordered_map<std::string, uint32_t> tekken_rank_;
    std::array<int32_t, 256> tekken_byte_id_{};
    std::string tekken_default_effort_;
    std::vector<std::string> tekken_effort_values_;
    bool tekken_has_model_settings_ = false;

    bool load_tekken(const std::string& path);
    void init_byte_level_tables();
    void build_decode_cache();
    void run_bpe_nodes(BpeWorkspace& ws, std::vector<int32_t>& out) const;
    void bpe_encode_piece(std::string_view piece, BpeWorkspace& ws, std::vector<int32_t>& out) const;
    void bpe_encode_bytelevel_piece(std::string_view raw_piece, BpeWorkspace& ws, std::vector<int32_t>& out) const;
    void bpe_encode_tekken_piece(std::string_view raw_piece, BpeWorkspace& ws, std::vector<int32_t>& out) const;
    void encode_segment_bytelevel(std::string_view seg, BpeWorkspace& ws, std::vector<int32_t>& out) const;
    void encode_segment_tekken(std::string_view seg, BpeWorkspace& ws, std::vector<int32_t>& out) const;
    void encode_segment_metaspace(std::string_view seg, bool prepend_space, BpeWorkspace& ws, std::vector<int32_t>& out) const;
    // `scaffold_mask` (allow_special only): one byte per byte of `text`; an added token is matched only where every
    // byte it covers is non-zero, so request text inside a joined chat prompt never becomes a control token.
    void encode_into(std::string_view text, bool add_bos, bool allow_special, BpeWorkspace& ws, std::vector<int32_t>& out,
                     const std::vector<uint8_t>* scaffold_mask = nullptr) const;
    // Encodes the spans as one text (the way Hugging Face tokenizes a rendered template), added tokens matched only
    // inside scaffold spans. Used by templates whose span edges are not pre-tokenizer boundaries (deepseek_v41).
    void encode_spans_joined(const std::vector<ChatSpan>& spans, BpeWorkspace& ws, std::vector<int32_t>& out) const;
    std::string decode_token_bytes(int32_t id, bool skip_special) const;
};

namespace xe2 {

struct MuseAtemToolCall {
    int index = 0;
    std::string name;
    std::string arguments_json;
};

struct MuseAtemParseOut {
    std::string content;
    std::vector<MuseAtemToolCall> calls;
};

// Optional per-tool parameter type map: tool_name -> (param_name -> JSON Schema type string).
using MuseAtemSchemaMap = std::unordered_map<std::string, std::unordered_map<std::string, std::string>>;

// Parses one `<atem:function_calls>...</atem:function_calls>` inner body (one or more `<atem:invoke>` elements).
// Preserves parameter insertion order and exact string spacing per the official muse_glimmer template.
bool parse_muse_atem_block(std::string_view block_inner,
                           const MuseAtemSchemaMap* schemas,
                           std::vector<MuseAtemToolCall>& out_calls);

// Non-streaming parser: splits visible content and all `<atem:function_calls>...</atem:function_calls>` blocks.
MuseAtemParseOut parse_muse_atem_text(std::string_view text, const MuseAtemSchemaMap* schemas = nullptr);

// Streaming parser for Muse Glimmer `<atem:function_calls>` tool calls across arbitrary chunk boundaries.
class MuseAtemStreamParser {
public:
    explicit MuseAtemStreamParser(const MuseAtemSchemaMap* schemas = nullptr) : schemas_(schemas) {}
    MuseAtemParseOut push(const std::string& text);
    MuseAtemParseOut finish(bool length_limited = false);

private:
    const MuseAtemSchemaMap* schemas_ = nullptr;
    std::string hold_;
    bool in_block_ = false;
    int next_index_ = 0;
};

} // namespace xe2
