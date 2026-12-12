// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "plan.hpp"
#include "geometry.hpp"
#include "convrot.hpp"
#include "proto_common.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <bit>
#include <fstream>
#include <future>
#include <set>
#ifdef XE_IMAGEGEN_OPENSSL
#include <openssl/evp.h>
#include <memory>
#endif
#include <stdexcept>

namespace xe2::imagegen {
namespace {

namespace fs = std::filesystem;
using proto::jv_bool;
using proto::jv_int;
using proto::jv_obj;
using proto::jv_str;
using Bytes = uint64_t;
constexpr Bytes MiB = 1ULL << 20;
constexpr Bytes max_bytes = 1ULL << 40; // bound each component and profile field before summing
constexpr Bytes align(Bytes n) { return (n + 4095) & ~Bytes{4095}; }

void require(bool ok, const std::string& reason) {
    if (!ok) throw std::runtime_error("Ideogram plan: " + reason);
}

void fields(const JsonVal& obj, std::initializer_list<const char*> names) {
    require(obj.type == JsonVal::Object, "expected object");
    for (auto key : names) require(obj.has(key), std::string("missing field ") + key);
    require(obj.obj.size() == names.size(), "unknown field");
}

Bytes number(const JsonVal& v, const std::string& key, Bytes lo = 1, Bytes hi = max_bytes) {
    require(v.type == JsonVal::Number && v.is_int && v.i64 >= 0 &&
            Bytes(v.i64) >= lo && Bytes(v.i64) <= hi, "invalid integer for " + key);
    return Bytes(v.i64);
}

struct Job {
    IdeogramGeometry shape;
    Bytes text, device, reserve, max_alloc;
};

Job parse_job(const JsonVal& request, const JsonVal& profile) {
    fields(request, {"width", "height", "text_rows"});
    fields(profile, {"device_bytes", "reserve_bytes", "max_alloc_bytes"});
    const auto width = number(request.at("width"), "width", 256, 8192);
    const auto height = number(request.at("height"), "height", 256, 8192);
    const auto device = number(profile.at("device_bytes"), "device_bytes");
    const auto text_rows = number(request.at("text_rows"), "text_rows");
    check_text_rows(text_rows);
    return {IdeogramGeometry(int(width), int(height)), text_rows, device,
            number(profile.at("reserve_bytes"), "reserve_bytes", 0, device),
            number(profile.at("max_alloc_bytes"), "max_alloc_bytes", 1, device)};
}

Bytes tensor_size(const std::string& name, const TensorSpec& t) {
    if (name == "bn.num_batches_tracked" && t.dtype == "I64" && t.shape.empty()) return 8;
    require(!name.empty() && (t.dtype == "BF16" || t.dtype == "F32" || t.dtype == "U8" || t.dtype == "I8"),
            "unsupported tensor/dtype " + name);
    Bytes bytes = t.dtype == "F32" ? 4 : t.dtype == "BF16" ? 2 : 1;
    for (auto dim : t.shape) {
        require(dim && dim <= max_bytes / bytes, "invalid or overflowing shape " + name);
        bytes *= dim;
    }
    return bytes;
}

// A ConvRot flag is required independently of the signed codes and shape.
void read_config(std::ifstream& input, const std::string& name, Bytes offset, TensorSpec& t) {
    require(t.shape.size() == 1 && t.shape[0] <= 4096, "invalid config size " + name);
    std::string encoded(t.shape[0], '\0');
    require(bool(input.seekg(offset).read(encoded.data(), encoded.size())), "short config " + name);
    if (name.ends_with(".comfy_attention.config")) {
        // Some blocks deliberately disable quantized attention with a padded [].
        const auto conf = JsonParser::parse_document(encoded, true);
        require(conf.type == JsonVal::Array && (conf.arr.empty() || (conf.arr.size() == 1 &&
                conf.arr.front().at("attention").as_str() == "comfy_kitchen_int8")), "unsupported attention metadata");
    } else {
        require(name.ends_with(".comfy_quant"), "unknown U8 tensor " + name);
        t.rotation_group = ConvRot::parse(encoded).group_size();
    }
}

// Parse only bounded headers. Strict document parsing also rejects duplicate
// keys within a shard, which would otherwise mask one of the tensor ranges.
void inspect_header(std::ifstream& input, const std::string& header, Bytes payload, Inventory& dst) {
    require(!header.empty() && header.front() == '{', "invalid safetensors header");
    const auto doc = JsonParser::parse_document(header, true);
    std::vector<std::pair<Bytes, Bytes>> spans;
    for (const auto& [name, entry] : doc.obj) {
        if (name == "__metadata__") {
            require(entry.type == JsonVal::Object, "invalid metadata");
            for (const auto& kv : entry.obj) require(kv.second.type == JsonVal::String, "invalid metadata value");
            continue;
        }
        fields(entry, {"shape", "dtype", "data_offsets"});
        const auto& shape = entry.at("shape");
        const auto& offsets = entry.at("data_offsets");
        require(shape.type == JsonVal::Array && offsets.type == JsonVal::Array &&
                offsets.arr.size() == 2, "invalid dimensions or offsets " + name);
        TensorSpec t{entry.at("dtype").as_str(), {}};
        for (const auto& dim : shape.arr) t.shape.push_back(number(dim, name));
        const auto start = number(offsets.arr[0], name, 0, payload);
        const auto end = number(offsets.arr[1], name, start, payload);
        require(end - start == tensor_size(name, t), "byte size mismatch " + name);
        if (t.dtype == "U8") read_config(input, name, 8 + header.size() + start, t);
        require(dst.emplace(name, std::move(t)).second, "duplicate tensor " + name);
        spans.emplace_back(start, end);
    }
    std::sort(spans.begin(), spans.end());
    Bytes offset = 0;
    for (const auto& [start, end] : spans) {
        require(start == offset, "overlap or gap in safetensors payload");
        offset = end;
    }
    require(!spans.empty() && offset == payload, "empty shard or unindexed bytes");
}

void inspect_shard(const fs::path& path, const JsonVal& file, Inventory& dst) {
    static_assert(std::endian::native == std::endian::little);
    const auto size = number(file.at("bytes"), "bytes", 9);
    const auto& digest = file.at("sha256").as_str();
    require(digest.size() == 64 && digest.find_first_not_of("0123456789abcdef") == std::string::npos,
            "expected lowercase SHA-256");
    require(fs::is_regular_file(path) && fs::file_size(path) == size, "shard size mismatch");
    std::ifstream input(path, std::ios::binary);
#ifdef XE_IMAGEGEN_OPENSSL
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> hash(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    require(hash && EVP_DigestInit_ex(hash.get(), EVP_sha256(), nullptr) == 1, "SHA-256 init");
#else
    Sha256 hash;
#endif
    auto read = [&](char* out, Bytes n) {
        require(bool(input.read(out, n)), "short shard read");
#ifdef XE_IMAGEGEN_OPENSSL
        require(EVP_DigestUpdate(hash.get(), out, n) == 1, "SHA-256 update");
#else
        hash.update({reinterpret_cast<const uint8_t*>(out), size_t(n)});
#endif
    };
    Bytes hlen{};
    read(reinterpret_cast<char*>(&hlen), 8);
    require(hlen <= size - 8 && hlen <= 8 * MiB, "bad header length");
    std::string header(hlen, '\0');
    read(header.data(), hlen);
    const auto payload = size - 8 - hlen;
    inspect_header(input, header, payload, dst);
    input.seekg(8 + hlen);
    std::vector<char> buf(MiB);
    for (Bytes i = 0; i < payload; i += MiB) read(buf.data(), std::min(MiB, payload - i));
#ifdef XE_IMAGEGEN_OPENSSL
    Sha256Digest actual{};
    require(EVP_DigestFinal_ex(hash.get(), actual.data(), nullptr) == 1, "SHA-256 final");
#else
    auto actual = hash.finish();
#endif
    require(input.peek() == std::char_traits<char>::eof() && sha256_hex(actual) == digest,
            "SHA-256 mismatch " + path.filename().string());
}

void check(const Inventory& inv, const std::string& name, std::vector<Bytes> dims, const std::string& dtype = "") {
    auto it = inv.find(name);
    require(it != inv.end() && it->second.shape == dims && (dtype.empty() || it->second.dtype == dtype),
            "missing or incompatible tensor " + name);
}

void check_quantized(const Inventory& inv, const std::string& name, const TensorSpec& spec) {
    require(name.ends_with(".weight") && spec.shape.size() == 2, "invalid INT8 matrix " + name);
    check(inv, name + "_scale", {spec.shape[0], 1}, "F32");
    const auto meta = inv.find(name.substr(0, name.size() - 6) + "comfy_quant");
    require(meta != inv.end() && meta->second.dtype == "U8", "missing quantization metadata " + name);
    const auto group = meta->second.rotation_group;
    require((group == 64 || group == 256) && spec.shape[1] % group == 0, "invalid ConvRot group " + name);
}

void validate_markers(const Components& w) {
    const bool quant = w.precision == "int8_convrot";
    require(quant || w.precision == "bf16", "unsupported precision");
    const std::string core = quant ? "I8" : "BF16";
    // Comfy exports may wrap the language model with a common prefix.
    std::string prefix;
    bool found = false;
    const std::string suffix = "layers.0.self_attn.q_proj.weight";
    for (const auto& [name, _] : w.encoder) {
        if (!name.ends_with(suffix)) continue;
        require(!found, "ambiguous encoder");
        prefix = name.substr(0, name.size() - suffix.size());
        found = true;
    }
    require(found, "missing Qwen3-VL encoder");
    check(w.encoder, prefix + "embed_tokens.weight", {151936,4096}, core);
    for (int i = 0; i < 36; ++i) {
        const auto p = prefix + "layers." + std::to_string(i) + ".";
        for (auto norm : {"self_attn.q_norm", "self_attn.k_norm"})
            check(w.encoder, p + norm + ".weight", {128});
        for (auto norm : {"input_layernorm", "post_attention_layernorm"})
            check(w.encoder, p + norm + ".weight", {4096});
        for (auto proj : {"q_proj", "o_proj"})
            check(w.encoder, p + "self_attn." + proj + ".weight", {4096,4096}, core);
        for (auto proj : {"k_proj", "v_proj"})
            check(w.encoder, p + "self_attn." + proj + ".weight", {1024,4096}, core);
        for (auto proj : {"gate_proj", "up_proj"})
            check(w.encoder, p + "mlp." + proj + ".weight", {12288,4096}, core);
        check(w.encoder, p + "mlp.down_proj.weight", {4096,12288}, core);
    }
    check(w.vae, "decoder.conv_in.weight", {512,32,3,3});
    check(w.vae, "decoder.conv_out.weight", {3,128,3,3});
    check(w.vae, "bn.running_mean", {128});
    check(w.vae, "bn.running_var", {128});

    // ComfyUI 35415ae, Ideogram4Transformer with reference support.
    const auto linear = [&](const std::string& name, Bytes out, Bytes in) {
        check(w.dit, name + ".weight", {out, in});
        check(w.dit, name + ".bias", {out});
    };
    linear("ref_latent_proj", 4608, 512);
    linear("llm_cond_proj", 4608, 53248);
    linear("input_proj", 4608, 128);
    linear("t_embedding.mlp_in", 4608, 4608);
    linear("t_embedding.mlp_out", 4608, 4608);
    linear("adaln_proj", 512, 4608);
    linear("final_layer.linear", 128, 4608);
    linear("final_layer.adaln_modulation", 4608, 512);
    check(w.dit, "llm_cond_norm.weight", {53248});
    check(w.dit, "reference_latent_indicator.weight", {2,4608});
    check(w.dit, "embed_image_indicator.weight", {2,4608});
    for (int i = 0; i < 34; ++i) {
        const auto p = "layers." + std::to_string(i) + ".";
        check(w.dit, p + "attention.qkv.weight", {13824,4608}, core);
        check(w.dit, p + "attention.o.weight", {4608,4608}, core);
        check(w.dit, p + "attention.norm_q.weight", {256});
        check(w.dit, p + "attention.norm_k.weight", {256});
        check(w.dit, p + "feed_forward.w1.weight", {12288,4608}, core);
        check(w.dit, p + "feed_forward.w2.weight", {4608,12288}, core);
        check(w.dit, p + "feed_forward.w3.weight", {12288,4608}, core);
        check(w.dit, p + "adaln_modulation.weight", {18432,512}, core);
        check(w.dit, p + "adaln_modulation.bias", {18432});
        if (quant) check(w.dit, p + "attention.comfy_attention.config", {37}, "U8");
        for (auto norm : {"attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2"})
            check(w.dit, p + norm + ".weight", {4608});
    }
    require(w.dit.size() == 19u + 34u * (quant ? 26u : 13u), "unexpected DiT tensors");
}

JsonVal account(const Job& job, const Components& weights, bool expand) {
    JsonVal components = jv_obj();
    std::multiset<Bytes> evictable;
    Bytes largest = 0;
    auto inventory = [&](const std::string& role, const Inventory& tensors) {
        Bytes raw = 0, allocated = 0, matrices = 0;
        for (const auto& [name, spec] : tensors) {
            require(spec.dtype != "I64" || role == "vae", "I64 only permitted for VAE batch statistics");
            if (spec.dtype == "I8" || spec.dtype == "U8")
                require(weights.precision == "int8_convrot" && role != "vae", "unexpected low-precision tensor " + name);
            if (spec.dtype == "I8") {
                check_quantized(tensors, name, spec);
                ++matrices;
            }
            const auto bytes = tensor_size(name, spec);
            raw += bytes;
            require(raw <= max_bytes, "component too large");
            // CPU-dequantized weights replace the matrix, scales and config.
            // No second packed copy is charged on the device.
            if (expand && (spec.dtype == "U8" || name.ends_with(".weight_scale"))) continue;
            const auto padded = align(expand && spec.dtype == "I8" ? 2 * bytes : bytes);
            allocated += padded;
            require(allocated <= max_bytes, "component too large");
            largest = std::max(largest, padded);
            if (role == "dit") evictable.insert(padded);
        }
        auto item = jv_obj();
        item.obj = {{"tensor_count", jv_int(tensors.size())}, {"payload_bytes", jv_int(raw)},
                    {"allocation_bytes", jv_int(allocated)}, {"convrot_matrices", jv_int(matrices)}};
        components.obj[role] = std::move(item);
        return allocated;
    };
    const auto encoder = inventory("encoder", weights.encoder);
    const auto dit = inventory("dit", weights.dit);
    const auto vae = inventory("vae", weights.vae);

    // Independent lifetimes. Conservative full component residency per phase.
    // Reserve covers driver overhead, encoder workspace, small scratch and metadata.
    const Bytes images = job.shape.image_rows();
    const Bytes rows = job.text + images;
    const Bytes pixels = images * 256;
    const Bytes taps = align(job.text * 53248 * 4);
    const Bytes prompt = align(job.text * 4608 * 2);
    const Bytes latent = align(job.shape.latent_elements() * 4);
    const Bytes hidden = align(rows * 4608 * 2);
    const Bytes qkv = align(rows * 3 * 4608 * 2);
    const Bytes frame = align(pixels * 256 * 2);
    const Bytes encode = job.reserve + encoder + taps;
    const Bytes prepare = job.reserve + dit + taps + prompt + latent;

    // The block replay keeps its input, normalized rows and output separate.
    // Reuse QKV for the 512-row FFN gate, up and down tiles.
    const Bytes tiles = 512 * (4608 + 2 * 12288) * 2;
    const Bytes arena = 3 * hidden + std::max(qkv, tiles);
    const Bytes scratch = arena + silu_table_bytes + 2 * latent + align(rows * 2048);
    const Bytes denoise = job.reserve + dit + prompt + scratch;
    const Bytes decode = job.reserve + silu_table_bytes + vae + prompt + latent + 3 * frame;
    largest = std::max({largest, taps, qkv, tiles, frame});

    // Keep prompt rows for another seed. Evict whole aligned weight allocations
    // only after step 12, preferring the smallest tensor that covers the deficit.
    Bytes retained = dit;
    while (retained && decode + retained > job.device) {
        auto it = evictable.lower_bound(decode + retained - job.device);
        if (it == evictable.end()) --it;
        retained -= *it;
        evictable.erase(it);
    }
    const Bytes peak = std::max({encode, prepare, denoise, decode + retained});
    std::string reason;
    if (largest > job.max_alloc) reason = "single_allocation";
    else if (encode > job.device) reason = "encode";
    else if (prepare > job.device) reason = "prepare";
    else if (denoise > job.device) reason = "denoise";
    else if (decode > job.device) reason = "decode";

    auto phases = jv_obj();
    phases.obj = {{"encode", jv_int(encode)}, {"prepare", jv_int(prepare)},
                  {"denoise", jv_int(denoise)}, {"decode", jv_int(decode + retained)}};
    auto report = jv_obj();
    report.obj = {{"storage", jv_str(expand ? "bf16_expanded" : "as_stored")}, {"components", std::move(components)},
                  {"image_rows", jv_int(images)}, {"packed_rows", jv_int(rows)},
                  {"tap_bytes", jv_int(taps)}, {"conditioning_bytes", jv_int(prompt)},
                  {"latent_bytes", jv_int(latent)}, {"denoise_scratch_bytes", jv_int(scratch)},
                  {"phase_bytes", std::move(phases)}, {"peak_device_bytes", jv_int(peak)},
                  {"largest_allocation_bytes", jv_int(largest)},
                  {"host_staging_bytes", jv_int(std::max(2 * (16 * MiB + 4096), pixels * 3))},
                  {"retained_dit_bytes", jv_int(retained)}, {"evicted_dit_bytes", jv_int(dit - retained)},
                  {"fits", jv_bool(reason.empty())}, {"limiting_phase", jv_str(reason)}};
    return report;
}

} // namespace

void verify_magic_weights(const fs::path& encoder, const fs::path& adapter) {
    auto verify = [](const fs::path& path, int64_t size, const char* sha) {
        auto file = jv_obj();
        file.obj = {{"bytes",jv_int(size)},{"sha256",jv_str(sha)}};
        Inventory inv;
        inspect_shard(path,file,inv);
    };
    verify(encoder,9350798360,"8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f");
    verify(adapter,840052936,"6619532aa6cd3ee869a5efeb7f808b35fbdf48c0e96e52bcba24fdcedf2670c0");
}

JsonVal estimate(const JsonVal& request, const JsonVal& profile, const Components& weights) {
    const auto job = parse_job(request, profile);
    validate_markers(weights);
    auto report = account(job, weights, false);
    if (weights.precision == "int8_convrot") report.obj["bf16_expanded"] = account(job, weights, true);
    report.obj["kind"] = jv_str("ideogram-4.6-dev-memory-estimate");
    report.obj["precision"] = jv_str(weights.precision);
    report.obj["request"] = request;
    report.obj["profile"] = profile;
    return report;
}

JsonVal plan(const fs::path& manifest) {
    require(fs::is_regular_file(manifest), "manifest must be a regular file");
    auto size = fs::file_size(manifest);
    require(size && size <= MiB, "bad manifest size");
    std::ifstream input(manifest, std::ios::binary);
    std::string text(size, '\0');
    require(bool(input.read(text.data(), size)) && input.peek() == std::char_traits<char>::eof(), "manifest read");
    const auto doc = JsonParser::parse_document(text, true);
    fields(doc, {"version", "model_type", "layout", "precision", "components", "request", "profile"});
    number(doc.at("version"), "version", 1, 1);
    const auto& precision = doc.at("precision").as_str();
    require(doc.at("model_type").as_str() == "ideogram-4.6-dev" && doc.at("layout").as_str() == "comfy"
            && (precision == "bf16" || precision == "int8_convrot"), "expected Ideogram 4.6 Dev Comfy BF16 or INT8 ConvRot");
    parse_job(doc.at("request"), doc.at("profile")); // reject bad geometry before reading large shards
    const auto& files = doc.at("components");
    fields(files, {"encoder", "dit", "vae"});
    if (precision == "int8_convrot") {
        // ideogram-ai/Ideogram-4.6-dev-Comfy at d93b2476272e07ca999f8931ed950b7d8691c2ac.
        const auto pin = [&](const char* role, Bytes bytes, const char* sha) {
            const auto& shards = files.at(role).arr;
            require(shards.size() == 1 && number(shards.front().at("bytes"), "bytes") == bytes
                    && shards.front().at("sha256").as_str() == sha, std::string("wrong official INT8 component ") + role);
        };
        pin("encoder", 9350798360, "8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f");
        pin("dit", 9588217306, "065b12b2ccd96cf7a79a89d8bb8bd932e7fd756b24ed249c980d1a712042d5af");
        pin("vae", 336211292, "868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3");
    }
    const auto root = fs::canonical(manifest).parent_path();
    std::set<fs::path> paths;
    // Resolve every path, including cross-component duplicates, before
    // starting I/O. Only one component is hashed per worker. No persistent
    // cache can hide a file that changed between sessions.
    using Shards = std::vector<std::pair<fs::path, const JsonVal*>>;
    auto resolve = [&](const std::string& role) {
        Shards shards;
        const auto& list = files.at(role);
        require(list.type == JsonVal::Array && !list.arr.empty(), "missing shards " + role);
        for (const auto& file : list.arr) {
            fields(file, {"path", "bytes", "sha256"});
            const auto& name = file.at("path").as_str();
            require(!name.empty() && name.find('\0') == std::string::npos && fs::path(name).is_relative(),
                    "expected relative shard path");
            const auto path = fs::canonical(root / name);
            const auto relative = path.lexically_relative(root);
            require(!relative.empty() && *relative.begin() != ".." && paths.insert(path).second,
                    "duplicate shard or outside manifest root");
            shards.emplace_back(path,&file);
        }
        return shards;
    };
    auto inspect = [](const Shards& shards) {
        Inventory tensors;
        for (const auto& [path,file] : shards) inspect_shard(path,*file,tensors);
        return tensors;
    };
    const auto encoder = resolve("encoder"), dit = resolve("dit"), vae = resolve("vae");
    auto text_check = std::async(std::launch::async,inspect,std::cref(encoder));
    auto image_tensors = inspect(dit);
    auto report = estimate(doc.at("request"), doc.at("profile"),
                           {text_check.get(),std::move(image_tensors),inspect(vae),precision});
    const auto digest = sha256_bytes({reinterpret_cast<const uint8_t*>(text.data()), text.size()});
    report.obj["manifest_sha256"] = jv_str(sha256_hex(digest));
    return report;
}

} // namespace xe2::imagegen
