// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "condition.hpp"
#include "decoder.hpp"
#include "pixels.hpp"
#include "predict.hpp"
#include "plan.hpp"
#include "sha256.hpp"
#include "trajectory.hpp"
#include <iostream>
#include <iomanip>
#include <sstream>
#include <memory>
#include <optional>

namespace xe2::imagegen {
namespace {

namespace fs = std::filesystem;
JsonVal read_json(const fs::path& path) {
    const auto size = fs::file_size(path);
    check(size && size <= (1U << 20), "invalid report or manifest size");
    std::string data(size, ' ');
    std::ifstream input(path, std::ios::binary);
    check(bool(input.read(data.data(), size)), "could not read JSON");
    return JsonParser::parse_document(data, true);
}

void verify_file(const fs::path& file, const JsonVal& hashes) {
    std::ifstream stream(file, std::ios::binary);
    check(stream && fs::file_size(file) < (1ULL << 30), "invalid capture size");
    Sha256 sha;
    std::vector<uint8_t> buf(1 << 20);
    while (stream.read(reinterpret_cast<char*>(buf.data()), buf.size()) || stream.gcount())
        sha.update({buf.data(), size_t(stream.gcount())});
    check(stream.eof() && sha256_hex(sha.finish()) == hashes.at(file.filename().string()).as_str(),
          "capture SHA-256 mismatch");
}

JsonVal admit(const fs::path& manifest, const fs::path& output) {
    check_output(output);
    const auto budget = plan(manifest);
    check(budget.at("precision").as_str() == "int8_convrot" && budget.at("bf16_expanded").at("fits").as_bool()
          && budget.at("request").at("width").i64 == 1024 && budget.at("request").at("height").i64 == 1024
          && budget.at("request").at("text_rows").i64 == text_rows, "need admitted 1024-square INT8 ConvRot plan");
    check(!budget.at("bf16_expanded").at("evicted_dit_bytes").i64,
          "runner requires simultaneous DiT and decoder residency");
    return budget;
}

std::vector<float> sample(Device& gpu, const Resident& weights, const Condition& cond,
                          void* rope, void* latent, void* v, std::span<const float> sigma,
                          double& denoise_ms, std::array<double, steps>& elapsed) {
    auto& l0_ = gpu.l0_;
    Predict predict(gpu, weights);
    const auto begin = Clock::now();
    const auto staged = l0_.image_h2d_bytes_;
    for (int i = 0; i < steps; ++i) {
        const auto start = Clock::now();
        predict.run(cond, i, text_rows, image_rows, rope, latent, v);
        predict.advance(elements, latent, v, sigma[i], sigma[i+1]);
        l0_.sync();
        elapsed[i] = elapsed_ms(start);
    }
    denoise_ms = elapsed_ms(begin);
    check(staged == l0_.image_h2d_bytes_, "unexpected upload during denoising");
    std::vector<float> result(elements);
    L0Runtime::DmaUnwindGuard result_guard(l0_);
    l0_.d2h(result.data(), latent, latent_bytes);
    l0_.sync();
    return result;
}

} // namespace

// An imported-conditioning trajectory. Encoder, caption projection, the
// timestep MLP and decoder are explicitly outside this experiment.
int denoise(const fs::path& manifest, const fs::path& capture, const std::string& kernels,
            const fs::path& output) {
    const auto validation_start = Clock::now();
    const auto budget = admit(manifest, output);
    const auto doc = read_json(manifest);
    const auto report = read_json(capture/"report.json");
    check(report.at("complete").as_bool() && report.at("mode").as_str() == "capture"
          && report.at("manifest_sha256").as_str() == budget.at("manifest_sha256").as_str()
          && report.at("results").arr.size() == 1 && report.at("results").arr[0].at("seed").i64 == 42,
          "expected matching complete seed-42 capture");
    for (const auto* file : {"block0.safetensors","reference.safetensors"})
        verify_file(capture/file, report.at("sha256"));
    BlockFixture f(capture/"block0.safetensors");
    check(!f.synthetic && f.rows == image_rows + text_rows, "need real compact reference");
    SafetensorsStore refs, source;
    refs.open_file((capture/"reference.safetensors").string());
    const auto& dit = doc.at("components").at("dit").arr.at(0);
    source.open_file((fs::canonical(manifest).parent_path()/dit.at("path").as_str()).string());
    const auto sigma = view<float>(tensor(refs,"sigmas","F32",{13}));
    validate_sigmas(sigma);
    auto packed = [&](const std::string& key) {
        return pack_comfy(view<float>(tensor(refs, key, "F32", {1,128,64,64})));
    };
    auto initial = packed("noise");
    for (float& x : initial) x *= sigma.front();
    check(initial == packed("latent_00"), "initial latent differs from ComfyUI noise scaling");
    const auto& modulation = tensor(refs, "modulation", "BF16", {steps,layers,4,hidden});
    const auto& final_mod = tensor(refs, "final_modulation", "BF16", {steps,hidden});
    check(!std::memcmp(modulation.data, f.store.get("block0_mod").data, 4*hidden*2),
          "inconsistent block modulation");
    const double validation_ms = elapsed_ms(validation_start);
    const auto load = Clock::now();
    Device gpu(f.rows, kernels);
    auto& l0_ = gpu.l0_;
    check(l0_.device_id_ == 0xe223 && l0_.total_vram_bytes_ >= uint64_t(budget.at("bf16_expanded").at("peak_device_bytes").i64),
          "expected dedicated B70 with sufficient memory");
    Resident weights(gpu, source, &f);
    const auto weight_bytes = gpu.transferred;
    auto* mods = static_cast<uint16_t*>(gpu.upload(refs, modulation));
    auto* last = static_cast<uint16_t*>(gpu.upload(refs, final_mod));
    auto* rope = gpu.upload(f.store, f.store.get("rope"));
    auto text = f.store.get("block0_input");
    text.nbytes = text_rows*hidden*2;
    auto* caption = gpu.upload(f.store, text);
    auto* latent = l0_.alloc_device(latent_bytes);
    auto* v = l0_.alloc_device(latent_bytes);
    L0Runtime::DmaUnwindGuard guard(l0_);
    l0_.h2d(latent, initial.data(), latent_bytes);
    l0_.sync();
    gpu.transferred += latent_bytes;
    const auto staged = l0_.image_h2d_bytes_;
    const double load_ms = elapsed_ms(load);
    double denoise_ms;
    std::array<double, steps> elapsed{};
    const auto result = sample(gpu, weights, {mods,last,caption}, rope, latent, v, sigma, denoise_ms, elapsed);
    const auto error = relative_error(result, packed("final_latent"));
    check(fs::create_directories(output), "could not create run directory");
    std::ofstream out(output/"latent.f32", std::ios::binary);
    out.write(reinterpret_cast<const char*>(result.data()), latent_bytes);
    out.close();
    check(bool(out), "latent write failed");
    std::ostringstream json;
    json << std::setprecision(10)
         << "{\"mode\":\"imported_conditioning\",\"device\":" << json_escape(l0_.device_name_)
         << ",\"precision\":\"int8_convrot_to_bf16\",\"manifest_sha256\":"
         << json_escape(budget.at("manifest_sha256").as_str())
         << ",\"reference_sha256\":" << json_escape(report.at("sha256").at("reference.safetensors").as_str())
         << ",\"seed\":42,\"layers\":34,\"steps\":12,\"weight_upload_bytes\":" << weight_bytes
         << ",\"total_upload_bytes\":" << gpu.transferred << ",\"in_loop_upload_bytes\":" << l0_.image_h2d_bytes_-staged
         << ",\"resident_device_bytes\":" << l0_.alloc_device_bytes_.load()
         << ",\"conversion_sample_max_relative_l2\":" << weights.conversion_error
         << ",\"final_latent_relative_l2\":" << error << ",\"validation_ms\":" << validation_ms
         << ",\"load_ms\":" << load_ms << ",\"denoise_ms\":" << denoise_ms << ",\"step_ms\":[";
    for (int i = 0; i < steps; ++i) json << (i ? "," : "") << elapsed[i];
    json << "]}\n";
    std::ofstream receipt(output/"report.json");
    receipt << json.str();
    receipt.close();
    check(bool(receipt), "failed to save run report");
    std::cout << json.str();
    return 0;
}

namespace {
struct Case {
    const char* name;
    int seed;
    bool green, reuse;
};
constexpr Case cases[] = {
    {"cold_models",42,false,false}, {"new_seed",43,false,true},
    {"changed_caption",43,true,false}, {"new_seed",44,true,true},
    {"changed_caption",44,false,false}
};

std::vector<float> make_rope() {
    std::vector<float> table;
    table.reserve((image_rows + text_rows)*256);
    for (const auto& pos : IdeogramGeometry(1024,1024).positions(text_rows))
        for (int i = 0; i < 128; ++i) {
            const auto [c,s] = rotary(pos,i);
            table.push_back(c);
            table.push_back(s);
        }
    return table;
}

void write_text(const fs::path& file, const std::string& content) {
    std::ofstream out(file);
    out << content << '\n';
    out.close();
    check(bool(out), "failed to save image run report");
}
} // namespace

// The timed path consumes a model-free inputs pack. The optional capture
// supplies comparison targets only and is never read by render or bench.
int render(const fs::path& manifest, const fs::path& inputs, const std::string& kernels,
           const fs::path& output, const fs::path& capture, bool benchmark) {
    const auto start = Clock::now();
    const auto budget = admit(manifest, output);
    const auto doc = read_json(manifest);
    const auto report = read_json(inputs/"report.json");
    check(report.at("complete").as_bool() && report.at("mode").as_str() == "inputs"
          && report.at("precision").as_str() == "int8_convrot"
          && report.at("comfy_revision").as_str() == "35415aed11de69d5aee991790e29648e3dabfacd",
          "expected complete model-free INT8 input bundle");
    verify_file(inputs/"inputs.safetensors", report.at("sha256"));
    SafetensorsStore input, source, encoder, vae, refs;
    input.open_file((inputs/"inputs.safetensors").string());
    const auto sigma = view<float>(tensor(input,"sigmas","F32",{13}));
    for (const auto* key : {"token_ids","token_ids_green"}) {
        const auto ids = view<int64_t>(tensor(input,key,"I64",{text_rows}));
        const auto& expected = report.at(key).arr;
        check(expected.size() == ids.size(), "wrong text length");
        for (size_t j = 0; j < ids.size(); ++j)
            check(expected[j].is_int && ids[j] == expected[j].i64, "mismatched token IDs");
    }
    for (const auto* key : {"noise","noise_43","noise_44"}) {
        const auto noise = tensor(input,key,"F32",{1,128,64,64});
        Sha256 hash;
        hash.update({noise.data,noise.nbytes});
        check(sha256_hex(hash.finish()) == report.at(std::string(key)+"_sha256").as_str(),
              "wrong frozen noise bytes");
    }
    validate_sigmas(sigma);
    const auto scale = view<float>(tensor(input,"scale","F32",{128}));
    const auto shift = view<float>(tensor(input,"shift","F32",{128}));
    std::unique_ptr<BlockFixture> fixture;
    if (!capture.empty()) {
        const auto ref = read_json(capture/"report.json");
        check(ref.at("complete").as_bool() && ref.at("mode").as_str() == "capture"
              && ref.at("manifest_sha256").as_str() == budget.at("manifest_sha256").as_str()
              && ref.at("sha256").at("graph.json").as_str() == report.at("sha256").at("graph.json").as_str(),
              "wrong capture or graph");
        for (const auto* file : {"block0.safetensors","reference.safetensors"})
            verify_file(capture/file, ref.at("sha256"));
        fixture = std::make_unique<BlockFixture>(capture/"block0.safetensors");
        check(!fixture->synthetic && fixture->rows == image_rows + text_rows, "unexpected block fixture");
        refs.open_file((capture/"reference.safetensors").string());
        for (const auto* key : {"noise","token_ids","sigmas"}) {
            const auto& a = input.get(key);
            const auto& b = refs.get(key);
            check(a.dtype == b.dtype && a.shape == b.shape && a.nbytes == b.nbytes &&
                  !std::memcmp(a.data,b.data,a.nbytes), "mismatched capture inputs");
        }
    }
    auto open = [&](SafetensorsStore& store, const char* key) {
        const auto& files = doc.at("components").at(key).arr;
        check(files.size() == 1, "runner expects one file per component");
        store.open_file((fs::canonical(manifest).parent_path()/files[0].at("path").as_str()).string());
    };
    check(fs::create_directories(output), "cannot create new output directory");
    const auto validation_ms = elapsed_ms(start);
    const auto setup = Clock::now();
    Device gpu(image_rows + text_rows, kernels);
    auto& l0_ = gpu.l0_;
    check(l0_.device_id_ == 0xe223 && l0_.total_vram_bytes_ >= uint64_t(budget.at("bf16_expanded").at("peak_device_bytes").i64),
          "expected dedicated B70 with sufficient memory");
    const double device_ms = elapsed_ms(setup);
    std::optional<Decoder> decoder;
    std::optional<Resident> weights;
    Condition cond{};
    void *rope = nullptr, *latent = nullptr, *v = nullptr;
    std::ostringstream json;
    json << std::setprecision(10) << "{\"mode\":\"" << (fixture ? "validate" : benchmark ? "bench" : "render")
         << "\",\"device\":" << json_escape(l0_.device_name_) << ",\"layers\":34,\"steps\":12"
         << ",\"manifest_sha256\":" << json_escape(budget.at("manifest_sha256").as_str())
         << ",\"inputs_sha256\":" << json_escape(report.at("sha256").at("inputs.safetensors").as_str())
         << ",\"preflight_ms\":" << validation_ms << ",\"device_setup_ms\":" << device_ms
         << ",\"results\":[";
    bool passed = true;
    uint64_t session_peak = 0;
    auto finish_phase = [&] {
        const auto peak = l0_.image_peak_bytes_;
        session_peak = std::max(session_peak, peak);
        l0_.image_peak_bytes_ = l0_.alloc_device_bytes_.load();
        return peak;
    };
    for (int index = 0; index < (benchmark ? int(std::size(cases)) : 1); ++index) {
        const auto [label,seed,green,reuse] = cases[index];
        const auto stem = std::to_string(index) + "-" + label;
        const auto run = Clock::now();
        const auto before = l0_.image_h2d_bytes_, before_read = l0_.image_d2h_bytes_;
        double encoder_ms = 0, condition_ms = 0, encoder_error = 0;
        uint64_t encoder_bytes = 0, encoder_peak = 0, project_peak = 0;
        if (!reuse) {
            if (index == 0) {
                open(encoder,"encoder");
                open(source,"dit");
            } else {
                l0_.free_device(cond.caption, text_rows*hidden*2);
                l0_.free_device(cond.mods, steps*layers*4*hidden*2);
                l0_.free_device(cond.last, steps*hidden*2);
            }
            const auto ids = view<int64_t>(tensor(input,green?"token_ids_green":"token_ids","I64",{text_rows}));
            auto features = encode(gpu, encoder, ids);
            encoder_bytes = l0_.image_h2d_bytes_ - before;
            encoder_ms = elapsed_ms(run);
            encoder_peak = finish_phase();
            const auto project = Clock::now();
            if (fixture) encoder_error = relative_error(features,
                view<float>(tensor(refs,"conditioning","F32",{1,text_rows,53248})));
            cond = condition(gpu,source,fixture ? &refs : nullptr,fixture.get(),sigma,features);
            condition_ms = elapsed_ms(project);
            project_peak = finish_phase();
        }
        const auto prepared = l0_.image_h2d_bytes_;
        const auto load = Clock::now();
        if (!weights) {
            weights.emplace(gpu,source,fixture.get());
            const auto table = make_rope();
            rope = l0_.alloc_device(table.size()*4);
            L0Runtime::DmaUnwindGuard guard(l0_);
            l0_.h2d(rope,table.data(),table.size()*4);
            l0_.sync();
            latent = l0_.alloc_device(latent_bytes);
            v = l0_.alloc_device(latent_bytes);
        }
        const auto dit_bytes = l0_.image_h2d_bytes_ - prepared;
        const auto load_ms = elapsed_ms(load);
        const auto load_peak = finish_phase();
        auto noise = pack_comfy(view<float>(tensor(input, seed == 42 ? "noise" : "noise_"+std::to_string(seed),
                                                   "F32",{1,128,64,64})));
        for (float& x : noise) x *= sigma.front();
        L0Runtime::DmaUnwindGuard guard(l0_);
        l0_.h2d(latent,noise.data(),latent_bytes);
        l0_.sync();
        std::array<double,steps> step_ms{};
        double denoise_ms;
        const auto staged = l0_.image_h2d_bytes_;
        const auto result = sample(gpu,*weights,cond,rope,latent,v,sigma,denoise_ms,step_ms);
        const auto loop_bytes = l0_.image_h2d_bytes_ - staged;
        const auto denoise_peak = finish_phase();
        const auto decode = Clock::now();
        if (!decoder) {
            open(vae,"vae");
            decoder.emplace(gpu,vae);
        }
        const auto pixels = decoder->decode(unpack_vae(result,vae,scale,shift));
        const auto decode_ms = elapsed_ms(decode);
        const auto decode_peak = finish_phase();
        const auto png = Clock::now();
        save_png(output/(stem+".png"),pixels);
        const auto through_png = elapsed_ms(run);
        const auto png_ms = elapsed_ms(png);
        const auto uploads = l0_.image_h2d_bytes_ - before;
        check(!reuse || uploads == latent_bytes + elements*2,
              "same-caption run uploaded more than noise and decoder input");
        Sha256 digest;
        const auto bytes = rgb8(pixels);
        digest.update(bytes);
        std::ostringstream row;
        row << std::setprecision(10) << "{\"case\":" << json_escape(label)
            << ",\"seed\":" << seed << ",\"circle\":\"" << (green ? "green" : "orange")
            << "\",\"png\":" << json_escape(stem+".png") << ",\"rgb_sha256\":" << json_escape(sha256_hex(digest.finish()))
            << ",\"encoder_ms\":" << encoder_ms << ",\"conditioning_ms\":" << condition_ms
            << ",\"dit_load_ms\":" << load_ms << ",\"denoise_ms\":" << denoise_ms
            << ",\"decode_ms\":" << decode_ms << ",\"png_ms\":" << png_ms
            << ",\"through_png_s\":" << through_png/1000 << ",\"h2d_bytes\":" << uploads
            << ",\"d2h_bytes\":" << l0_.image_d2h_bytes_-before_read
            << ",\"encoder_upload_bytes\":" << encoder_bytes << ",\"dit_load_bytes\":" << dit_bytes
            << ",\"in_loop_upload_bytes\":" << loop_bytes << ",\"peak_device_bytes\":" << session_peak
            << ",\"phase_peak_bytes\":{\"encoder\":" << encoder_peak << ",\"conditioning\":" << project_peak
            << ",\"dit_load\":" << load_peak << ",\"denoise\":" << denoise_peak << ",\"decode\":" << decode_peak
            << "},\"step_ms\":[";
        for (int i = 0; i < steps; ++i) row << (i?",":"") << step_ms[i];
        row << "]";
        if (fixture) {
            auto target = pack_comfy(view<float>(tensor(refs,"final_latent","F32",{1,128,64,64})));
            const auto latent_error = relative_error(result,target);
            const auto frozen = decoder->decode(unpack_vae(target,vae,scale,shift));
            save_png(output/"decoder-only.png",frozen);
            auto ref_rgb = view<uint16_t>(tensor(refs,"preclamp_rgb","BF16",{1,3,1024,1024}));
            std::vector<uint16_t> reference(frozen.size());
            for (size_t i = 0; i < reference.size(); ++i)
                reference[i] = ref_rgb[(i%3)*1024*1024+i/3];
            const auto decoder_error = compare(frozen,reference).relative_l2;
            row << ",\"relative_l2\":{\"taps\":" << encoder_error << ",\"caption\":" << cond.caption_error
                << ",\"modulation\":" << cond.mod_error << ",\"final_modulation\":" << cond.final_error
                << ",\"converted_sample_max\":" << weights->conversion_error << ",\"final_latent\":" << latent_error
                << ",\"decoder_on_reference\":" << decoder_error << "}";
            // Diagnostic component checks. Image quality is evaluated separately.
            passed = encoder_error < 0.01 && cond.caption_error < 0.02 && cond.mod_error < 0.02 &&
                     cond.final_error < 0.02 && decoder_error < 0.05 && latent_error < 0.25;
        }
        row << "}";
        write_text(output/(stem+".json"),row.str());
        std::cout << row.str() << std::endl;
        json << (index ? "," : "") << row.str();
    }
    json << "],\"complete\":true";
    if (fixture) json << ",\"component_checks_passed\":" << std::boolalpha << passed;
    json << "}";
    write_text(output/"report.json", json.str());
    return passed ? 0 : 3;
}

} // namespace xe2::imagegen
