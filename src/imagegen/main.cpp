// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "block.hpp"
#include "device.hpp"
#include "plan.hpp"
#include "request.hpp"
#include "magic.hpp"
#include <charconv>
#include <chrono>
#include <iostream>
#include <iomanip>

namespace xe2::imagegen {

// The immediate and recorded lists both execute in order. All inputs,
// including the original residual, survive a replay without another upload.
static int run_block(BlockFixture& f, const std::string& dir, int repeats, bool replay) {
    const int n = f.rows, d = hidden;
    Device device(n, dir);
    auto& l0_ = device.l0_;
    Weights dev;
    const auto start = Clock::now();
    for (auto& [name, t] : f.store.tensors()) {
        if (name == "positions" || name == "block0_output") continue;
        if (device.packed && name.ends_with(".weight") && t.shape.size() == 2) {
            const int rows = int(t.shape[0]), k = int(t.shape[1]);
            const auto* src = reinterpret_cast<const uint16_t*>(t.data);
            std::vector<uint16_t> panel(t.nbytes / 2);
            for (int r = 0; r < rows; ++r)
                for (int c = 0; c < k; ++c) panel[packed_offset(r,c,k)] = src[r*k+c];
            L0Runtime::DmaUnwindGuard guard(l0_);
            dev[name] = l0_.alloc_device(t.nbytes);
            l0_.h2d(dev[name], panel.data(), t.nbytes);
            l0_.sync();
            device.transferred += t.nbytes;
        } else dev[name] = device.upload(f.store, t);
    }
    // Build the SiLU table before recording. Otherwise every graph
    // replay would repeat this one-time setup inside the timed block.
    if (device.packed_swiglu) device.silu_table();
    l0_.sync();
    const double staging = elapsed_ms(start);
    auto dispatch = [&] {
        device.block(dev, dev.at("block0_input"), dev.at("block0_mod"), dev.at("rope"));
    };
    ze_command_list_handle_t graph = nullptr;
    if (replay) {
        graph = l0_.begin_record();
        try { dispatch(); l0_.end_record(graph); }
        catch (...) { l0_.abort_record(); throw; }
    }
    auto execute = [&] {
        if (graph) { l0_.submit_recorded(graph); l0_.sync_queue(); }
        else { dispatch(); l0_.sync(); }
    };
    execute();
    if (l0_.ts_enabled_) {
        if (replay) throw std::invalid_argument("timestamp profiling requires immediate mode");
        l0_.ts_begin();
        auto t = Clock::now();
        execute();
        l0_.ts_dump("ideogram46", elapsed_ms(t));
    }
    std::vector<double> times;
    for (int i = 0; i < repeats; ++i) {
        const auto t = Clock::now();
        execute();
        times.push_back(elapsed_ms(t));
    }
    std::vector<uint16_t> result(n*d);
    L0Runtime::DmaUnwindGuard guard(l0_);
    l0_.d2h(result.data(), device.h, result.size()*2);
    l0_.sync();
    const auto& expected = f.store.get("block0_output");
    const auto metrics = compare(result, {reinterpret_cast<const uint16_t*>(expected.data), result.size()});
    std::cout << std::boolalpha << std::setprecision(10)
              << "{\"device\":" << json_escape(l0_.device_name_) << ",\"arch\":" << json_escape(l0_.arch_tag_)
              << ",\"rows\":" << n << ",\"synthetic\":" << f.synthetic << ",\"replay\":" << replay
              << ",\"device_allocated_bytes\":" << l0_.alloc_device_bytes_.load()
              << ",\"upload_bytes\":" << device.transferred << ",\"stage_ms\":" << staging
              << ",\"relative_l2\":" << metrics.relative_l2 << ",\"cosine\":" << metrics.cosine
              << ",\"max_abs\":" << metrics.max_abs << ",\"different\":" << metrics.different
              << ",\"pass\":" << metrics.passes() << ",\"samples_ms\":[";
    for (size_t i = 0; i < times.size(); ++i) std::cout << (i ? "," : "") << times[i];
    std::sort(times.begin(), times.end());
    std::cout << "],\"median_ms\":" << (times[repeats/2] + times[(repeats-1)/2])/2 << "}\n";
    return metrics.passes() ? 0 : 3;
}

} // namespace xe2::imagegen

int main(int argc, char** argv) try {
    using namespace xe2::imagegen;
    const std::string cmd = argc > 1 ? argv[1] : "";
    if (cmd == "options" && argc == 2) {
        std::cout << "Samplers";
        for (auto name : sampler_names) std::cout << ' ' << name;
        std::cout << "\nSchedulers";
        for (auto name : scheduler_names) std::cout << ' ' << name;
        std::cout << "\nText encoder modes tiled reference xmx\nGeneration modes quality (default) speed\n";
        return 0;
    }
    if (cmd == "structured" && argc == 3) {
        std::cout << structured_prompt(JsonParser::parse_document(read_input(argv[2]),true));
        return 0;
    }
    if (cmd == "magic" && argc >= 8)
        return magic(argv[2],argv[3],argv[4],argv[5],argc-6,argv+6);
    if (cmd == "snapback" && argc >= 5)
        return postprocess(argv[2],argv[3],argv[4],argc-5,argv+5);
    if ((cmd == "generate" && argc >= 7) || (cmd == "inspect" && argc >= 5)) {
        const bool preview = cmd == "inspect";
        const int offset = preview ? 3 : 5;
        std::string jobs_hash;
        auto jobs = read_requests(argc-offset,argv+offset,jobs_hash);
        return generate(argv[2], preview?"":argv[3], preview?"":argv[4], std::move(jobs),jobs_hash,preview);
    }
    if (cmd == "plan" && argc == 3) {
        auto result = plan(argv[2]);
        std::cout << json_stringify(result) << '\n';
        return result.at("fits").as_bool() ? 0 : 2;
    }
    if (cmd == "render" && argc == 6)
        return render(argv[2], argv[3], argv[4], argv[5], {}, false);
    if (cmd == "bench" && argc == 6)
        return render(argv[2], argv[3], argv[4], argv[5], {}, true);
    if (cmd == "validate" && argc == 7)
        return render(argv[2], argv[3], argv[4], argv[5], argv[6], false);
    if (cmd == "denoise" && argc == 6)
        return denoise(argv[2], argv[3], argv[4], argv[5]);
    if (cmd == "block" && (argc == 5 || (argc == 6 && std::string(argv[5]) == "--replay"))) {
        int count = 0;
        const auto end = argv[4] + std::strlen(argv[4]);
        auto [p, ec] = std::from_chars(argv[4], end, count);
        if (p != end || ec != std::errc{} || count < 1 || count > 100)
            throw std::invalid_argument("expected 1..100 repeats");
        BlockFixture fixture(argv[2]);
        return run_block(fixture, argv[3], count, argc == 6);
    }
    std::cerr << "usage: xe-imagegen generate MANIFEST KERNEL_DIR NEW_DIR --prompt TEXT [--mode quality|speed] [--seed N] [--width W --height H]\n"
                 "       xe-imagegen generate MANIFEST KERNEL_DIR NEW_DIR --jobs FILE.json [--mode quality|speed]\n"
                 "       xe-imagegen inspect MANIFEST --prompt-file TEXT_FILE [--sampler NAME --scheduler NAME --steps N]\n"
                 "       xe-imagegen magic MANIFEST KERNEL_DIR LORA NEW_DIR --prompt TEXT [--image FILE]\n"
                 "       xe-imagegen snapback EDIT.png REFERENCE.png NEW.png [--mask FILE --mask-channel red]\n"
                 "       xe-imagegen structured SPEC.json | options\n"
                 "       xe-imagegen plan MANIFEST.json\n"
                 "       xe-imagegen render|bench MANIFEST.json INPUTS_DIR KERNEL_DIR NEW_DIR\n"
                 "       xe-imagegen validate MANIFEST.json INPUTS_DIR KERNEL_DIR NEW_DIR CAPTURE_DIR\n"
                 "       xe-imagegen denoise MANIFEST.json CAPTURE_DIR KERNEL_DIR NEW_DIR\n"
                 "       xe-imagegen block BLOCK.safetensors KERNEL_DIR REPEATS [--replay]\n";
    return 1;
} catch (const std::exception& e) {
    std::cerr << "xe-imagegen: " << e.what() << '\n';
    return 1;
}
