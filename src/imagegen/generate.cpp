// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "request.hpp"
#include "decoder.hpp"
#include "magic.hpp"
#include "edit.hpp"
#include "plan.hpp"
#include "predict.hpp"
#include "prompt.hpp"
#include "sha256.hpp"
#include <iostream>
#include <iomanip>
#include <optional>
#include <map>
#include <sstream>

namespace xe2::imagegen {
namespace {
namespace fs = std::filesystem;
using Tokens = std::vector<int64_t>;
using Latent = std::vector<float>;

std::string hash_bytes(const void* ptr, size_t count) {
    Sha256 sha;
    sha.update({static_cast<const uint8_t*>(ptr), count});
    return sha256_hex(sha.finish());
}

std::string input_path(const Request& r, const fs::path& p) {
    return (r.base.empty() || p.is_absolute() != r.base.is_absolute()
            ? p : p.lexically_relative(r.base)).string();
}

// Fingerprint each reference, initial image and mask during preflight.
// Jobs and paths alone do not identify images replaced in-place.
std::string image_digests(const std::vector<Request>& jobs) {
    std::map<std::string,std::string> files;
    for (const auto& job : jobs) {
        auto record = [&](const fs::path& p) {
            if (p.empty()) return;
            const auto key = input_path(job,p);
            if (files.contains(key)) return;
            std::ifstream in(p,std::ios::binary);
            Sha256 hash;
            std::array<uint8_t,65536> buf;
            while (in.read(reinterpret_cast<char*>(buf.data()),buf.size()) || in.gcount())
                hash.update({buf.data(),size_t(in.gcount())});
            check(in.eof() && !in.bad(),"cannot read input image for SHA-256");
            files.emplace(key,sha256_hex(hash.finish()));
        };
        for (const auto& image : job.reference) record(image);
        record(job.init);
        record(job.mask);
        record(job.noise_mask);
    }
    std::string result = "{";
    for (const auto& [key,hash] : files) {
        if (result.size()>1) result += ',';
        result += json_escape(key) + ":" + json_escape(hash);
    }
    return result + "}";
}

struct Format {
    std::array<float,128> scale, shift;
    explicit Format(const fs::path& path) {
        const auto data = read_input(path/"ideogram46-format.f32");
        check(data.size() == 1024 && hash_bytes(data.data(),data.size()) ==
              "8630d5371e6931f94f21b8ca9f5e5b248fa00571354ae04f6408bfc1e32cd2fb",
              "unexpected latent normalization, see tools/imagegen/prepare.py");
        std::memcpy(scale.data(),data.data(),512);
        std::memcpy(shift.data(),data.data()+512,512);
    }
};

// Check the largest actual job of each kind. All rows share one model set,
// one VAE arena and at most two live conditionings (positive and negative).
struct Workspace {
    int pixels = 0, rows = image_rows, refs = 0, evaluations = 0, branches = 1;
    uint64_t expected = 0;
    Weights* encoder_cache = nullptr;
    void include(Request& r) {
        auto& o = r.sampling;
        int ref_count = 0;
        auto inspect = [&](const fs::path& path, bool init) {
            const auto im = load_image(path);
            int w = im.width/16*16, h = im.height/16*16;
            if (r.auto_size && (init || (!ref_count && r.init.empty()))) {
                o.width = init ? w : w/32*32;
                o.height = init ? h : h/32*32;
            }
            if (!init) {
                (void)IdeogramGeometry(w,h);
                ref_count += ((w+31)/32)*((h+31)/32);
                pixels = std::max(pixels,w*h);
            }
        };
        if (!r.init.empty()) inspect(r.init,true);
        for (const auto& path : r.reference) inspect(path,false);
        if (!r.noise_mask.empty()) (void)load_image(r.noise_mask);
        if (!r.mask.empty()) (void)load_image(r.mask);
        if (r.auto_size) r.schedule = make_sampling_plan(o);
        const auto shape = IdeogramGeometry(o.width,o.height);
        pixels = std::max(pixels,o.width*o.height);
        rows = std::max(rows,int(shape.image_rows())+ref_count+2048);
        refs = std::max(refs,ref_count);
        evaluations = std::max(evaluations,int(r.schedule.eval_sigmas.size()));
        if (r.evaluates_negative()) branches = 2;
        check(refs <= 20480 && pixels <= 2048*2048 && evaluations <= 600, "image workspace too large");
    }
    void admit(const JsonVal& profile, const JsonVal& expanded) {
        const uint64_t frame = uint64_t(pixels)*512;
        const uint64_t qkv = uint64_t(rows)*hidden*6;
        const uint64_t mods = uint64_t(evaluations)*hidden*layers*8;
        const uint64_t taps = 2048ULL*53248*4;
        const uint64_t largest = std::max({frame,qkv,mods,taps,uint64_t(16384*9*512*2)});
        const uint64_t weights = expanded.at("retained_dit_bytes").i64 + expanded.at("evicted_dit_bytes").i64;
        // Allow both directions of the VAE, its im2col tile, staging, partial
        // spatial sums, long-caption and noise workspaces, and rotary tables.
        expected = profile.at("reserve_bytes").i64 + weights + silu_table_bytes + 3*frame + uint64_t(rows)*hidden*10 +
                   2*taps + 640ULL*1024*1024 + branches*(mods+uint64_t(refs+2048)*hidden*2+rows*1024ULL);
        check(largest <= uint64_t(profile.at("max_alloc_bytes").i64) &&
              expected <= uint64_t(profile.at("device_bytes").i64), "dynamic request exceeds device memory profile");
    }
};

struct EncodedImages {
    Image first;
    ReferenceTokens refs;
    Latent init, mask;
    void prepare(const Request& r, Decoder& decoder, SafetensorsStore& vae, const Format& fmt,
                 LastVaeInput& cache) {
        const auto& o = r.sampling;
        auto encode_one = [&](const Image& image) {
            auto mean = decoder.encode_rgb(image.rgb,image.width,image.height);
            return pack_vae(mean,vae,fmt.scale,fmt.shift,image.width,image.height);
        };
        for (const auto& file : r.reference) {
            auto im = load_image(file);
            auto crop = center_crop(im);
            const auto& z = cache.get(crop,encode_one);
            refs.append(z,crop.width,crop.height);
            if (file == r.init && crop.width == o.width && crop.height == o.height) init = z;
            if (first.rgb.empty()) first = std::move(im);
        }
        if (!r.init.empty() && init.empty()) {
            auto image = load_image(r.init);
            if (first.rgb.empty() && r.use_snapback) first = image;
            if (image.width/16*16 == o.width && image.height/16*16 == o.height)
                init = cache.get(center_crop(image),encode_one);
            else init = cache.get(resize_image(image,o.height,o.width),encode_one);
        }
        if (!r.noise_mask.empty()) {
            auto image = load_image(r.noise_mask);
            mask = image_mask(resize_image(image,o.height/16,o.width/16,Resize::Bilinear),r.channel).values;
        }
    }
};

struct Context {
    Tokens ids;
    std::string encoder_mode;
    Condition cond{};
    Latent sigmas;
    std::vector<uint16_t> ref_features;
    int prefix = 0;
    void* rope = nullptr;
    std::vector<IdeogramGeometry::Position> previous_positions;
    double encoder_ms = 0, setup_ms = 0;

    bool time_reused = false;
    void drop_caption(Device& gpu) {
        if (cond.caption) gpu.l0_.free_device(cond.caption,prefix*hidden*2);
        cond.caption = nullptr;
        ids.clear();
        ref_features.clear();
    }
    void drop_time(Device& gpu) {
        if (!cond.mods) return;
        gpu.l0_.free_device(cond.mods,sigmas.size()*layers*4*hidden*2);
        gpu.l0_.free_device(cond.last,sigmas.size()*hidden*2);
        cond.mods = cond.last = nullptr;
        sigmas.clear();
    }
    void clear(Device& gpu) {
        drop_caption(gpu);
        drop_time(gpu);
    }
    bool prepare(Device& gpu, const Workspace& ws, const SafetensorsStore& encoder,
                 const SafetensorsStore& dit, const Tokens& tokens, const ReferenceTokens& refs,
                 const Request& r) {
        const auto& o = r.sampling;
        const auto shape = IdeogramGeometry(o.width,o.height);
        const int length = int(tokens.size()) - (refs.rows() ? 3 : 0);
        check_text_rows(length);
        const bool reuse = ids == tokens && encoder_mode == r.encoder_mode &&
                           prefix == length+refs.rows() && ref_features == refs.features;
        time_reused = sigmas == r.schedule.eval_sigmas;
        check(length+refs.rows()+shape.image_rows() <= size_t(ws.rows), "reference size changed during admission");
        const auto start = Clock::now();
        encoder_ms = 0;
        // A solver change can alter both the number and order of calls
        // without changing text features. A prompt change leaves the time
        // MLP independent. Only invalidate the projection that actually changed.
        if (!time_reused) {
            drop_time(gpu);
            sigmas = r.schedule.eval_sigmas;
        }
        Latent features;
        if (!reuse) {
            drop_caption(gpu);
            ids = tokens;
            encoder_mode = r.encoder_mode;
            ref_features = refs.features;
            prefix = length+refs.rows();
            // The text model is causal. Dropping the assistant suffix before
            // encoding produces the same remaining features as slicing after.
            features = encode(gpu,encoder,std::span(ids).first(length),ws.encoder_cache,encoder_mode);
            encoder_ms = elapsed_ms(start);
        }
        if (!reuse || !time_reused)
            cond = condition(gpu,dit,nullptr,nullptr,sigmas,features,refs.features,cond);
        auto& runtime = gpu.l0_;
        if (!rope) rope = runtime.alloc_device(size_t(ws.rows)*1024);
        auto pos = positions(shape,length,refs);
        if (pos == previous_positions) {
            setup_ms = elapsed_ms(start)-encoder_ms;
            return reuse;
        }
        Latent table;
        table.reserve(pos.size()*256);
        for (const auto& p : pos)
            for (int i = 0; i < 128; ++i) {
                const auto [c,s] = rotary(p,i);
                table.push_back(c);
                table.push_back(s);
            }
        L0Runtime::DmaUnwindGuard guard(runtime);
        runtime.h2d(rope,table.data(),table.size()*4);
        runtime.sync();
        previous_positions = std::move(pos);
        setup_ms = elapsed_ms(start)-encoder_ms;
        return reuse;
    }
};

// Euler uses a device-side update. All other solvers consume the same raw
// velocities with FP32 host-side integration. No per-step weight streaming.
struct Solver {
    Device& gpu;
    void *x, *v;
    Solver(Device& device, const Workspace& ws) : gpu(device) {
        x = gpu.l0_.alloc_device(ws.pixels*2);
        v = gpu.l0_.alloc_device(ws.pixels*2);
    }
    Latent run(const Resident& weights, const SafetensorsStore& dit, Request& job, const EncodedImages& images,
               Context& positive, Context& negative, const Latent& draw, uint64_t& uploads) {
        auto& runtime = gpu.l0_;
        const auto& p = job.schedule;
        const size_t n = draw.size(), bytes = n*4;
        const int rows = int(n/128);
        const auto noise = pack_comfy(draw,rows);
        const auto& init = images.init;
        Latent z(n);
        for (size_t j = 0; j < n; ++j)
            z[j] = p.sigmas[0]*noise[j] + (init.empty() ? 0.f : (1-p.sigmas[0])*init[j]);
        Predict predict(gpu,weights);
        auto evaluate = [&](const Context& ctx, size_t index) {
            predict.run(ctx.cond,int(index),ctx.prefix,rows,ctx.rope,x,v);
        };
        if (p.sampler == "euler" && !job.needs_negative() && images.mask.empty()) {
            L0Runtime::DmaUnwindGuard guard(runtime);
            runtime.h2d(x,z.data(),bytes);
            const auto before = runtime.image_h2d_bytes_;
            for (size_t i = 0; i < p.eval_sigmas.size(); ++i) {
                evaluate(positive,i);
                predict.advance(int(n),x,v,p.sigmas[i],p.sigmas[i+1]);
                runtime.sync();
            }
            uploads = runtime.image_h2d_bytes_-before;
            check(!uploads, "unexpected Euler loop uploads");
            runtime.d2h(z.data(),x,bytes);
            runtime.sync();
            return z;
        }
        const auto before = runtime.image_h2d_bytes_;
        Latent masked, uncond, inpaint_noise;
        if (!images.mask.empty() && p.sampler == "ddim")
            inpaint_noise = pack_comfy(imagegen::noise(job.seed+1,n),rows);
        const auto& preserved_noise = inpaint_noise.empty() ? noise : inpaint_noise;
        if (!images.mask.empty()) masked.resize(n);
        if (job.needs_negative()) uncond.resize(n);
        auto evaluate_pair = [&](size_t i, float s, std::span<const float> input, std::span<float> out) {
            if (!masked.empty()) {
                for (size_t j = 0; j < n; ++j) {
                    const float m = images.mask[j/128];
                    masked[j] = m*input[j] + (1-m)*(s*preserved_noise[j]+(1-s)*init[j]);
                }
            }
            L0Runtime::DmaUnwindGuard guard(runtime);
            runtime.h2d(x,masked.empty() ? input.data() : masked.data(),bytes);
            runtime.sync();
            evaluate(positive,i);
            runtime.d2h(out.data(),v,bytes);
            if (job.evaluates_negative()) {
                evaluate(negative,i);
                runtime.d2h(uncond.data(),v,bytes);
            }
            runtime.sync();
            if (job.unit_cfg_fallback())
                std::copy(out.begin(),out.end(),uncond.begin());
            else if (!uncond.empty())
                for (size_t j = 0; j < n; ++j)
                    out[j] = uncond[j]+job.cfg*(out[j]-uncond[j]);
            if (!masked.empty())
                for (size_t j = 0; j < n; ++j) {
                    const float m = images.mask[j/128];
                    const float denoised = m*(masked[j]+s*out[j]) + (1-m)*init[j];
                    out[j] = (denoised-input[j])/s;
                    if (!uncond.empty())
                        uncond[j] = (masked[j]+s*uncond[j]-input[j])/s;
                }
        };
        if (p.sampler == "dpm_adaptive") {
            Latent actual;
            integrate_adaptive(p,z,[&](size_t i, std::span<const float> trial,
                                        std::span<const float> input, std::span<float> out) {
                if (i && i%3 == 0) {
                    auto update = [&](Context& ctx) {
                        check(ctx.sigmas.size() == 3,"adaptive trial needs three modulations");
                        condition(gpu,dit,nullptr,nullptr,trial,{},{},ctx.cond,true);
                        ctx.sigmas.assign(trial.begin(),trial.end());
                    };
                    update(positive);
                    if (job.needs_negative()) update(negative);
                }
                actual.push_back(trial[i%3]);
                evaluate_pair(i%3,trial[i%3],input,out);
            });
            job.schedule.eval_sigmas = std::move(actual);
        } else {
            integrate(p,z,job.seed,[&](size_t i, std::span<const float> input, std::span<float> out) {
                evaluate_pair(i,p.eval_sigmas[i],input,out);
            },{},[&](size_t, std::span<const float>, std::span<float> out) {
                check(uncond.size()==out.size(),"missing CFG++ prediction");
                std::copy(uncond.begin(),uncond.end(),out.begin());
            });
        }
        uploads = runtime.image_h2d_bytes_-before;
        return z;
    }
};

template<typename T>
std::string array(const std::vector<T>& values) {
    std::ostringstream stream;
    stream << '[' << std::setprecision(10);
    for (size_t i = 0; i < values.size(); ++i) stream << (i?",":"") << values[i];
    return stream.str()+"]";
}

std::string describe(const Request& r, const Tokens& ids, const Tokens& negative, const Latent& draw) {
    const auto& o = r.sampling;
    constexpr std::array channels{"alpha","red","green","blue"};
    auto path = [&](const fs::path& p) {
        if (p.empty()) return std::string("null");
        return json_escape(input_path(r,p));
    };
    std::ostringstream s;
    s << std::setprecision(10) << std::boolalpha
      << "\"name\":" << json_escape(r.name) << ",\"prompt\":" << json_escape(r.prompt)
      << ",\"seed\":" << r.seed << ",\"negative\":" << json_escape(r.negative)
      << ",\"encoder_mode\":" << json_escape(r.encoder_mode)
      << ",\"width\":" << o.width << ",\"height\":" << o.height
      << ",\"scheduler\":" << json_escape(o.scheduler) << ",\"sampler\":" << json_escape(o.sampler)
      << ",\"steps\":" << (o.scheduler == "custom" ? o.sigmas.size()-1 : o.steps)
      << ",\"mu\":" << o.mu << ",\"std\":" << o.std << ",\"alpha\":" << o.alpha
      << ",\"cfg\":" << r.cfg << ",\"denoise\":" << o.denoise << ",\"eta\":" << o.eta
      << ",\"step_rng\":" << json_escape(o.sampler.starts_with("dpmpp_") && o.sampler.find("sde")!=std::string::npos
                ? (o.sampler.ends_with("_gpu") ? "brownian_philox_b70" : "brownian_mt19937") : "philox_b70")
      << ",\"s_noise\":" << o.s_noise << ",\"init\":" << path(r.init)
      << ",\"mask\":" << path(r.mask) << ",\"noise_mask\":" << path(r.noise_mask)
      << ",\"mask_channel\":" << json_escape(channels.at(size_t(r.channel)))
      << ",\"snapback\":" << r.use_snapback << ",\"change_threshold\":" << r.snap.change_threshold
      << ",\"blur\":" << r.snap.blur << ",\"feather\":" << r.snap.feather
      << ",\"shade_match\":" << r.snap.shade_match << ",\"reference\":[";
    for (size_t i = 0; i < r.reference.size(); ++i) s << (i?",":"") << path(r.reference[i]);
    s << "],\"token_ids\":" << array(ids)
      << ",\"negative_token_ids\":" << (negative.empty()?"null":array(negative))
      << ",\"noise_sha256\":" << json_escape(hash_bytes(draw.data(),draw.size()*4))
      << ",\"sigmas\":" << array(r.schedule.sigmas) << ",\"eval_sigmas\":" << array(r.schedule.eval_sigmas);
    if (!r.mode.empty()) s << ",\"render_mode\":" << json_escape(r.mode);
    if (!r.magic_lora.empty())
        s << ",\"original_prompt\":" << json_escape(r.original_prompt)
          << ",\"magic_seed\":" << r.magic.seed;
    return s.str();
}

void write(const fs::path& path, const std::string& data) {
    std::ofstream out(path);
    out << data << '\n';
    out.close();
    check(bool(out),"failed to write report");
}

std::string rgb_hash(const Image& image) {
    std::vector<uint8_t> rgb(image.rgb.size());
    std::transform(image.rgb.begin(),image.rgb.end(),rgb.begin(),[](float x){ return uint8_t(255.f*x); });
    return hash_bytes(rgb.data(),rgb.size());
}
} // namespace

int generate(const fs::path& manifest, const std::string& kernels, const fs::path& output,
             std::vector<Request> jobs, const std::string& jobs_hash, bool preview) {
    const auto begin = Clock::now();
    check(!jobs.empty(), "missing image jobs");
    const auto& mode = jobs.front().mode;
    const bool speed = mode == "speed";
    bool qkv_int8 = speed;
    // Explicit mode wins over the older QKV-only experiment.
    if (!preview) {
        check_output(output);
        if (const auto* legacy = std::getenv("XE_IMAGEGEN_QKV_INT8"); legacy && mode.empty()) {
            check(std::string_view(legacy) == "0" || std::string_view(legacy) == "1",
                  "XE_IMAGEGEN_QKV_INT8 must be 0 or 1");
            qkv_int8 = *legacy == '1';
        }
    }
    const char* cache_dir = speed ? std::getenv("XE_IMAGEGEN_PACKED_CACHE") : nullptr;
    check(!cache_dir || *cache_dir, "expected a private packed cache directory");
    const auto base = fs::canonical(manifest).parent_path();
    const auto manifest_text = read_input(manifest);
    const auto doc = JsonParser::parse_document(manifest_text,true);
    const Format format(base/"tokenizer");
    Workspace ws;
    for (auto& job : jobs) ws.include(job);
    const auto input_hashes = preview ? "{}" : image_digests(jobs);
    const auto tokenizer_start = Clock::now();
    PromptTokenizer tokenizer(base/"tokenizer");
    const double tokenizer_ms = elapsed_ms(tokenizer_start);
    auto tokens = [&](const std::string& prompt) {
        auto ids = tokenizer.tokenize(prompt);
        check(std::find(ids.begin(),ids.end(),151643) == ids.end(),"padding markers in raw templates are unsupported");
        return ids;
    };
    bool created = false;
    double rewrite_ms = 0;
    for (size_t i = 0; i < jobs.size(); ++i) {
        auto& job = jobs[i];
        if (!job.magic_lora.empty()) {
            check(!preview,"inspect is CPU-only. Use magic followed by inspect --prompt-file");
            if (!created) {
                check(fs::create_directories(output),"cannot create run directory");
                created = true;
            }
            job.magic.width = job.sampling.width;
            job.magic.height = job.sampling.height;
            const auto start = Clock::now();
            job.prompt = expand_prompt(manifest,kernels,job.magic_lora,output/("magic-"+std::to_string(i)),job.magic);
            rewrite_ms += elapsed_ms(start);
        }
        auto ids = tokens(job.prompt);
        // Long prompts amortize the split-BF16 encoder. Preserve explicit
        // encoder selection and the FP32 reduction order in Quality.
        if (speed && !job.explicit_encoder && ids.size() >= 128) job.encoder_mode = "xmx";
        auto negative = !job.needs_negative() ? Tokens{} : tokens(job.negative);
        if (!job.reference.empty())
            check(ids.size()>3 && (negative.empty() || negative.size()>3),"reference conditioning requires a text prefix");
        if (preview)
            std::cout << '{' << describe(job,ids,negative,noise(job.seed,
                IdeogramGeometry(job.sampling.width,job.sampling.height).latent_elements())) << "}\n";
    }
    if (preview) return 0;
    const auto inventory = plan(manifest);
    check(inventory.at("manifest_sha256").as_str() == hash_bytes(manifest_text.data(),manifest_text.size()),
          "manifest changed during preflight");
    check(inventory.at("precision").as_str() == "int8_convrot","requires INT8 ConvRot checkpoints");
    ws.admit(doc.at("profile"), inventory.at("bf16_expanded"));
    if (!created) check(fs::create_directories(output),"cannot create run directory");
    const double preflight_ms = elapsed_ms(begin)-rewrite_ms;
    const auto device_start = Clock::now();
    Device gpu(ws.rows,kernels);
    // Captured fixture paths consume raw BF16 modulators. Live conditioning
    // can compute the row-independent tanh/offset once per channel and step.
    gpu.prepared_mods = true;
    auto& runtime = gpu.l0_;
    check(runtime.device_id_ == 0xe223 && runtime.total_vram_bytes_ >= ws.expected,"requires an admitted B70");
    // This is a process-wide precision choice. The conservative BF16
    // admission profile stays in force, including the encoder cache check.
    if (qkv_int8) {
        auto tiers = runtime.load_module(kernels, "qwen4_i8_tiers");
        gpu.qkv_quant = runtime.get_kernel(gpu.image, "id46_qkv_quant");
        gpu.qkv_prefill = runtime.get_kernel(tiers, "qwen4_i8_row_w8a8_prefill");
        if (speed) {
            gpu.gu_w8 = runtime.get_kernel(gpu.image, "id46_gu_w8");
            gpu.down_quant = runtime.get_kernel(gpu.image, "id46_down_quant");
            if (gpu.norm_bridge && !std::getenv("XE_IMAGEGEN_NO_QUANT_FUSION"))
                gpu.norm_quant = runtime.get_kernel(gpu.image, "id46_norm_quant");
            if (gpu.shared_attention && !std::getenv("XE_IMAGEGEN_NO_FAST_ATTN"))
                gpu.speed_attention = runtime.get_kernel(gpu.image, "id46_attention_speed");
        }
    }
    // Retain only the 36 INT8 language blocks for a multi-image session.
    // 6,951,997,152 bytes including metadata at the pinned revision.
    constexpr uint64_t cache_budget = 7000000000;
    Weights encoder_cache;
    const auto limit = std::min<uint64_t>(runtime.total_vram_bytes_,doc.at("profile").at("device_bytes").i64);
    if (jobs.size() > 1 && ws.expected+cache_budget <= limit && !std::getenv("XE_IMAGEGEN_STREAM_ENCODER")) {
        ws.encoder_cache = &encoder_cache;
        ws.expected += cache_budget;
    }
    Solver solver(gpu,ws);
    const double device_ms = elapsed_ms(device_start);
    SafetensorsStore encoder,dit,vae;
    auto open = [&](SafetensorsStore& store, const char* key) {
        const auto& parts = doc.at("components").at(key).arr;
        check(parts.size() == 1,"expected one checkpoint per component");
        store.open_file((base/parts[0].at("path").as_str()).string());
    };
    std::optional<PackedCache> cache;
    if (cache_dir) cache.emplace(cache_dir,doc.at("components").at("dit").arr.at(0).at("sha256").as_str());
    std::optional<Resident> weights;
    std::optional<Decoder> decoder;
    Context positive,negative;
    LastVaeInput vae_input;
    std::ostringstream report;
    const auto* render_mode = speed ? "speed" : qkv_int8 ? "qkv_only" : "quality";
    const auto* precision = speed ? "int8_convrot_dit_w8a8" : gpu.qkv_prefill ? "int8_convrot_qkv_w8a8_other_bf16" : "int8_convrot_to_bf16";
    report << std::setprecision(10) << "{\"mode\":\"generate\",\"device\":" << json_escape(runtime.device_name_)
           << ",\"render_mode\":" << json_escape(render_mode)
           << ",\"precision\":" << json_escape(precision) << ",\"manifest_sha256\":" << json_escape(inventory.at("manifest_sha256").as_str())
           << ",\"jobs_sha256\":" << json_escape(jobs_hash) << ",\"preflight_ms\":" << preflight_ms
           << ",\"magic_prompt_ms\":" << rewrite_ms << ",\"device_setup_ms\":" << device_ms << ",\"tokenizer_load_ms\":" << tokenizer_ms
           << ",\"input_image_sha256\":" << input_hashes
           << ",\"encoder_resident\":" << std::boolalpha << (ws.encoder_cache != nullptr)
           << ",\"budget_including_reserve\":" << ws.expected << ",\"results\":[";
    for (size_t index = 0; index < jobs.size(); ++index) {
        auto& job = jobs[index];
        const auto& o = job.sampling;
        const auto stem = std::to_string(index)+"-"+job.name;
        const auto start = Clock::now();
        const auto cached_before = gpu.stream.cached_bytes();
        runtime.image_peak_bytes_ = runtime.alloc_device_bytes_.load();
        const auto up = runtime.image_h2d_bytes_, down = runtime.image_d2h_bytes_;
        auto ids = tokens(job.prompt);
        auto neg = job.needs_negative() ? tokens(job.negative) : Tokens{};
        const auto draw = noise(job.seed,IdeogramGeometry(o.width,o.height).latent_elements());
        const auto input_ms = elapsed_ms(start);
        if (!index) {
            open(encoder,"encoder");
            open(dit,"dit");
            open(vae,"vae");
            decoder.emplace(gpu,vae,ws.pixels);
        }
        const auto encode_start = Clock::now();
        EncodedImages images;
        const auto old_hits = vae_input.hits;
        images.prepare(job,*decoder,vae,format,vae_input);
        const auto vae_ms = elapsed_ms(encode_start);
        const bool reuse = positive.prepare(gpu,ws,encoder,dit,ids,images.refs,job);
        if (job.evaluates_negative()) negative.prepare(gpu,ws,encoder,dit,neg,images.refs,job);
        else negative.clear(gpu);
        const auto load = Clock::now();
        if (!weights) {
            weights.emplace(gpu,dit,nullptr,cache ? &*cache : nullptr);
            if (gpu.qkv_prefill) {
                // Both allocations are smaller than the admitted QKV arena.
                // Allocate only after the compressed weights have replaced the
                // BF16 copies. All 34 layers and both branches reuse this pair.
                constexpr uint64_t saved = uint64_t(layers)*3*hidden*(hidden-sizeof(float));
                const size_t stride = speed ? ffn : hidden;
                check(uint64_t(ws.rows)*(stride+sizeof(float)) <= saved, "INT8 scratch exceeds budget");
                gpu.activation_codes = runtime.alloc_device(size_t(ws.rows)*stride);
                gpu.activation_scales = runtime.alloc_device(size_t(ws.rows)*sizeof(float));
            }
        }
        const auto load_ms = elapsed_ms(load);
        const auto sample = Clock::now();
        uint64_t loop_uploads = 0;
        auto z = solver.run(*weights,dit,job,images,positive,negative,draw,loop_uploads);
        const auto denoise_ms = elapsed_ms(sample);
        const auto decode = Clock::now();
        auto pixels = decoder->decode(unpack_vae(z,vae,format.scale,format.shift,o.width,o.height),o.width,o.height);
        auto image = decoder_image(pixels,o.height,o.width);
        const auto decode_ms = elapsed_ms(decode);
        const auto post = Clock::now();
        if (job.use_snapback) {
            Mask mask;
            if (job.save_raw) save_png(output/(stem+"-raw.png"),image);
            if (!job.mask.empty()) mask = image_mask(load_image(job.mask),job.channel);
            image = snapback(image,images.first,job.snap,job.mask.empty() ? nullptr : &mask);
        }
        const auto post_ms = elapsed_ms(post);
        const auto png = Clock::now();
        save_png(output/(stem+".png"),image);
        const auto through_png_s = elapsed_ms(start)/1000;
        const auto png_ms = elapsed_ms(png);
        std::ostringstream row;
        row << '{' << describe(job,ids,neg,draw) << std::boolalpha << std::setprecision(10)
            << ",\"png\":" << json_escape(stem+".png") << ",\"rgb_sha256\":" << json_escape(rgb_hash(image))
            << ",\"conditioning_reused\":" << reuse << ",\"timestep_reused\":" << positive.time_reused
            << ",\"reference_rows\":" << images.refs.rows() << ",\"vae_cache_hits\":" << vae_input.hits-old_hits
            << ",\"unit_cfg_fallback\":" << job.unit_cfg_fallback()
            << ",\"denoiser_calls\":" << job.schedule.eval_sigmas.size()*(!job.evaluates_negative() ? 1 : 2)
            << ",\"input_ms\":" << input_ms << ",\"image_encoder_ms\":" << vae_ms
            << ",\"encoder_ms\":" << positive.encoder_ms+(!job.evaluates_negative() ? 0 : negative.encoder_ms)
            << ",\"conditioning_ms\":" << positive.setup_ms+(!job.evaluates_negative() ? 0 : negative.setup_ms)
            << ",\"dit_load_ms\":" << load_ms << ",\"denoise_ms\":" << denoise_ms
            << ",\"decode_ms\":" << decode_ms << ",\"post_ms\":" << post_ms << ",\"png_ms\":" << png_ms
            << ",\"through_png_s\":" << through_png_s << ",\"in_loop_upload_bytes\":" << loop_uploads
            << ",\"packed_dit\":" << gpu.packed << ",\"shared_attention\":" << gpu.use_shared_attention(gpu.rows)
            << ",\"fused_ffn\":" << bool(gpu.gu_w8 || gpu.packed_swiglu) << ",\"fused_norm\":" << bool(gpu.norm_bridge) << ",\"block_rope\":" << gpu.block_rope
            << ",\"qkv_int8\":" << bool(gpu.qkv_prefill) << ",\"ffn_int8\":" << speed
            << ",\"silu_table\":" << bool(gpu.silu_values)
            << ",\"norm_quant\":" << bool(gpu.norm_quant)
            << ",\"fast_attention\":" << bool(gpu.speed_attention && gpu.use_shared_attention(gpu.rows))
            << ",\"fast_attention_positive\":" << bool(gpu.speed_attention &&
                gpu.use_shared_attention(positive.prefix + int(draw.size()/128)))
            << ",\"fast_attention_negative\":" << bool(gpu.speed_attention && job.evaluates_negative() &&
                gpu.use_shared_attention(negative.prefix + int(draw.size()/128)))
            << ",\"packed_cache_hits\":" << (!index && cache ? cache->hits() : 0)
            << ",\"packed_cache_misses\":" << (!index && cache ? cache->misses() : 0)
            << ",\"encoder_panels\":" << (gpu.encoder_panels && job.encoder_mode == "tiled")
            << ",\"cached_upload_bytes\":" << gpu.stream.cached_bytes()-cached_before
            << ",\"peak_device_bytes\":" << runtime.image_peak_bytes_
            << ",\"h2d_bytes\":" << runtime.image_h2d_bytes_-up << ",\"d2h_bytes\":" << runtime.image_d2h_bytes_-down << '}';
        write(output/(stem+".json"),row.str());
        std::cout << row.str() << std::endl;
        report << (index?",":"") << row.str();
    }
    report << "],\"complete\":true,\"session_s\":" << elapsed_ms(begin)/1000 << '}';
    write(output/"report.json",report.str());
    return 0;
}
} // namespace xe2::imagegen
