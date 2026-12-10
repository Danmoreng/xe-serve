// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// xe-core v2: XeBit checkpoint manifest, second generation (quantization_config.json).
//
// Generation 1 is the unversioned v0.12.x manifest. Generation 2 adds two keys:
//   * "manifest_schema": integer, written as 1 (kXeBitManifestSchema). Absent = generation-1
//     artifact (loads with a warning); any other value fails closed.
//   * "recipe_id": "<tier>/<16 hex>", content-addressed over every field that changes the packed
//     bytes, so two physically different checkpoints cannot share an id.
// Rules (TRACE_W0_FREE4 section 4.1, SPEC_W2 section 4.7):
//   * format_version is mandatory: a missing one is a hard error with a migration message.
//   * "tier" (legacy) and "xebit_tier" must agree when both are present.
//   * "algorithm" absent = "rtn"; unknown = error.
//   * a "quality" block whose nc2_rejected is false is refused (the gate never proved it can fail).
//
// Cold path only (load / quantize time): this header uses std::string and may allocate.
// Not wired into any loader yet; loaders adopt it in their own PRs.

#include "json_mini.hpp"
#include "sha256.hpp"

#include <cctype>
#include <cstdint>
#include <span>
#include <string>

namespace xe2::core {

inline constexpr int kXeBitManifestSchema = 1;

struct XeBitManifest {
    int manifest_schema = 0;  // 0 = key absent (generation-1 artifact)
    std::string quant_method;
    std::string layout;
    std::string format_version;
    std::string tier;
    std::string rotation;
    std::string algorithm = "rtn";
    int group_size = 0;
    int had_block = 0;
    int64_t had_seed = 0;
    std::string recipe_id;    // as read; empty = absent
    bool has_quality = false;
    bool nc2_rejected = false;
};

enum class XeManifestCode : uint8_t {
    Ok,
    LegacyNoSchema,  // loadable, warn once per load
    Malformed,
    UnsupportedSchema,
    MissingFormatVersion,
    TierMismatch,
    UnknownAlgorithm,
    RecipeMismatch,
    Nc2NotRejected,
};

struct XeManifestCheck {
    XeManifestCode code = XeManifestCode::Ok;
    std::string message;
    bool loadable() const noexcept { return code == XeManifestCode::Ok || code == XeManifestCode::LegacyNoSchema; }
};

inline bool xebit_known_algorithm(const std::string& a) { return a == "rtn" || a == "gptq_full_h_uncentered"; }

// Every field that changes packed bytes, in a fixed order.
inline std::string xebit_recipe_canonical(const XeBitManifest& m) {
    return "quant_method=" + m.quant_method + ";layout=" + m.layout + ";format_version=" + m.format_version +
           ";tier=" + m.tier + ";group_size=" + std::to_string(m.group_size) +
           ";had_block=" + std::to_string(m.had_block) + ";had_seed=" + std::to_string(m.had_seed) +
           ";rotation=" + m.rotation + ";algorithm=" + m.algorithm;
}

inline std::string xebit_recipe_id(const XeBitManifest& m) {
    const std::string canon = xebit_recipe_canonical(m);
    const auto digest = xe2::sha256_bytes(
        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(canon.data()), canon.size()));
    std::string tier = m.tier.empty() ? std::string("xebit") : m.tier;
    for (char& c : tier) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return tier + "/" + xe2::sha256_hex(digest).substr(0, 16);
}

// Parses the quantization_config object. Type errors set out->code = Malformed.
inline XeBitManifest xebit_manifest_from_json(const JsonVal& qc, XeManifestCheck* out) {
    XeBitManifest m;
    auto fail = [&](const std::string& msg) {
        if (out && out->code == XeManifestCode::Ok) *out = {XeManifestCode::Malformed, msg};
    };
    if (qc.type != JsonVal::Object) {
        fail("quantization_config is not a JSON object");
        return m;
    }
    auto str = [&](const char* key, std::string& dst) {
        if (!qc.has(key)) return false;
        const JsonVal& v = qc.at(key);
        if (v.type != JsonVal::String) fail(std::string("quantization_config.") + key + " must be a string");
        else dst = v.as_str();
        return true;
    };
    auto integer = [&](const char* key, int64_t& dst) {
        if (!qc.has(key)) return false;
        const JsonVal& v = qc.at(key);
        if (v.type != JsonVal::Number || !v.is_int) fail(std::string("quantization_config.") + key + " must be an integer");
        else dst = v.as_int();
        return true;
    };
    int64_t schema = 0, group = 0, had = 0;
    if (integer("manifest_schema", schema) && schema <= 0) fail("quantization_config.manifest_schema must be >= 1");
    m.manifest_schema = static_cast<int>(schema);
    str("quant_method", m.quant_method);
    str("layout", m.layout);
    str("format_version", m.format_version);
    str("rotation", m.rotation);
    str("algorithm", m.algorithm);
    str("recipe_id", m.recipe_id);
    std::string legacy_tier, xebit_tier;
    const bool has_legacy = str("tier", legacy_tier);
    const bool has_xebit = str("xebit_tier", xebit_tier);
    if (has_legacy && has_xebit && legacy_tier != xebit_tier && out && out->code == XeManifestCode::Ok)
        *out = {XeManifestCode::TierMismatch,
                "quantization_config: tier '" + legacy_tier + "' != xebit_tier '" + xebit_tier + "'"};
    m.tier = has_xebit ? xebit_tier : legacy_tier;
    integer("group_size", group);
    if (!integer("had_block", had)) integer("hadamard_block", had);
    integer("had_seed", m.had_seed);
    m.group_size = static_cast<int>(group);
    m.had_block = static_cast<int>(had);
    if (qc.has("quality")) {
        const JsonVal& q = qc.at("quality");
        m.has_quality = true;
        m.nc2_rejected = q.type == JsonVal::Object && q.has("nc2_rejected") && q.at("nc2_rejected").as_bool(false);
    }
    return m;
}

inline XeManifestCheck xebit_manifest_validate(const XeBitManifest& m) {
    if (m.manifest_schema != 0 && m.manifest_schema != kXeBitManifestSchema)
        return {XeManifestCode::UnsupportedSchema,
                "quantization_config.manifest_schema " + std::to_string(m.manifest_schema) +
                    " is newer than this xe-serve supports (" + std::to_string(kXeBitManifestSchema) + ")"};
    if (m.format_version.empty())
        return {XeManifestCode::MissingFormatVersion,
                "quantization_config has no format_version: re-quantize with the current tools/ quantizer "
                "or load it with xe-serve v0.12.x"};
    if (!xebit_known_algorithm(m.algorithm))
        return {XeManifestCode::UnknownAlgorithm, "unknown quantization algorithm '" + m.algorithm + "'"};
    if (m.has_quality && !m.nc2_rejected)
        return {XeManifestCode::Nc2NotRejected,
                "quantization_config.quality present but nc2_rejected is false: the quality gate never "
                "proved it rejects a known-bad artifact"};
    if (!m.recipe_id.empty() && m.recipe_id != xebit_recipe_id(m))
        return {XeManifestCode::RecipeMismatch,
                "quantization_config.recipe_id '" + m.recipe_id + "' does not match its fields ('" +
                    xebit_recipe_id(m) + "')"};
    if (m.manifest_schema == 0)
        return {XeManifestCode::LegacyNoSchema, "quantization_config has no manifest_schema (pre-v1.0.0 artifact)"};
    return {};
}

// Parse + validate in one call; a parse error wins over validation.
inline XeManifestCheck xebit_manifest_check(const JsonVal& qc, XeBitManifest* out = nullptr) {
    XeManifestCheck parse;
    XeBitManifest m = xebit_manifest_from_json(qc, &parse);
    if (out) *out = m;
    return parse.code != XeManifestCode::Ok ? parse : xebit_manifest_validate(m);
}

// Writer side: stable key order, writes the current schema and the computed recipe_id.
inline std::string xebit_manifest_to_json(const XeBitManifest& m) {
    std::string s = "{\"manifest_schema\":" + std::to_string(kXeBitManifestSchema);
    s += ",\"quant_method\":" + json_escape(m.quant_method);
    if (!m.layout.empty()) s += ",\"layout\":" + json_escape(m.layout);
    s += ",\"format_version\":" + json_escape(m.format_version);
    s += ",\"tier\":" + json_escape(m.tier) + ",\"xebit_tier\":" + json_escape(m.tier);
    s += ",\"group_size\":" + std::to_string(m.group_size);
    s += ",\"had_block\":" + std::to_string(m.had_block);
    s += ",\"had_seed\":" + std::to_string(m.had_seed);
    if (!m.rotation.empty()) s += ",\"rotation\":" + json_escape(m.rotation);
    s += ",\"algorithm\":" + json_escape(m.algorithm);
    s += ",\"recipe_id\":" + json_escape(xebit_recipe_id(m)) + "}";
    return s;
}

}  // namespace xe2::core
