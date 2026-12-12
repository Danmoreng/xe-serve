// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "imagegen/request.hpp"
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace {
using namespace xe2::imagegen;
void require(bool ok) {
    if (!ok) throw std::runtime_error("request parsing regression");
}
Request parse(const std::string& object) {
    return parse_request(JsonParser::parse_document(object,true),"jobs");
}
void reject(const std::string& object) {
    try { (void)parse(object); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("invalid job accepted: "+object);
}
} // namespace

int main() try {
    auto single = parse(R"({"prompt":"雨","seed":"18446744073709551615"})");
    require(single.encoder_mode == "tiled" && single.mode.empty());
    require(parse(R"({"prompt":"x","mode":"speed"})").mode == "speed");
    require(parse(R"({"prompt":"x","mode":"quality"})").mode == "quality");
    reject(R"({"prompt":"x","mode":"fast"})");
    reject(R"({"prompt":"x","mode":null})");
    reject(R"({"prompt":"x","mode":""})");
    {
        char mode[] = "--mode", speed[] = "speed", prompt[] = "--prompt";
        char* args[] = {mode, speed, prompt, mode};
        std::string hash;
        auto rows = read_requests(4,args,hash);
        require(rows.size()==1 && rows[0].mode=="speed" && rows[0].prompt=="--mode");
    }
    require(parse(R"({"prompt":"x","encoder_mode":"xmx"})").encoder_mode == "xmx");
    require(parse(R"({"prompt":"x","encoder_mode":"reference"})").encoder_mode == "reference");
    reject(R"({"prompt":"x","encoder_mode":"unknown"})");
    require(single.seed == std::numeric_limits<uint64_t>::max() && single.prompt=="雨" &&
            single.schedule.sigmas.size() == 13 && !single.needs_negative());
    const auto batch = parse_jobs(R"([
        {"prompt":"The year 18446744073709551616","seed":9223372036854775807},
        {"prompt":"cover","seed":9223372036854775809,"magic_seed":18446744073709551615,"magic_lora":"a"},
        {"prompt":"tea","seed":18446744073709551615}
    ])","jobs");
    require(batch.size()==3 && batch[0].seed==9223372036854775807ULL &&
            batch[1].seed==9223372036854775809ULL && batch[1].magic.seed==18446744073709551615ULL &&
            batch[2].seed==single.seed);
    for (const auto* bad : {R"([{"prompt":"x","mode":"quality"},{"prompt":"y","mode":"speed"}])",
                            R"([{"prompt":"x","mode":"speed"},{"prompt":"y"}])",
                            R"([{"prompt":"x","seed":18446744073709551616}])",
                            R"([{"prompt":"x","seed":9223372036854775808,"seed":7}])",
                            R"([{"prompt":"x","seed":9.223372036854776e18}])"}) {
        bool rejected = false;
        try { (void)parse_jobs(bad,"jobs"); }
        catch (const std::exception&) { rejected = true; }
        require(rejected);
    }
    auto dual = parse(R"({"prompt":"edit","reference":["x.png","y.png"],"mask":"z.png","mask_channel":"green",
                            "snapback":true,"shade_match":false,"cfg":2.5,"negative":"blue"})");
    require(dual.reference.size()==2 && dual.reference[1]=="jobs/y.png" && dual.mask=="jobs/z.png" &&
            dual.use_snapback && !dual.snap.shade_match && dual.channel==MaskChannel::Green && dual.needs_negative());
    auto guided = parse(R"({"prompt":"tea","sampler":"euler_cfg_pp","negative":"coffee"})");
    require(guided.needs_negative() && guided.evaluates_negative());
    auto history = parse(R"({"prompt":"tea","sampler":"cfgpp_ud10_ab","negative":"coffee"})");
    require(history.needs_negative() && history.unit_cfg_fallback() && !history.evaluates_negative());
    history.cfg = 1.5f;
    require(history.evaluates_negative() && !history.unit_cfg_fallback());
    auto custom = parse(R"({"prompt":"","scheduler":"custom","sigmas":[0.9,0.3,0],"sampler":"heun"})");
    require(custom.schedule.eval_sigmas.size()==3);
    auto layout = parse(R"({"structured":{"background":"yellow","elements":[{"type":"text","text":"T","bbox":[100,100,900,900]}]}})");
    require(layout.prompt.find("yellow")!=std::string::npos);
    reject(R"({"prompt":"hi","unknown":12})");
    reject(R"({"prompt":"hi","seed":-1})");
    reject(R"({"prompt":"hi","seed":18446744073709551616})");
    reject(R"({"prompt":"hi","seed":"18446744073709551616"})");
    reject(R"({"prompt":"hi","seed":12.5})");
    reject(R"({"prompt":"hi","name":"../out"})");
    reject(R"({"prompt":"hi","prompt":"there"})");
    reject(R"({"prompt":4})");
    reject(R"({"prompt":"hi","structured":{}})");
    reject(R"({"prompt":"hi","width":257})");
    reject(R"({"prompt":"hi","negative":"ignored"})");
    reject(R"({"prompt":"hi","snapback":true})");
    reject(R"({"prompt":"hi","noise_mask":"x"})");
    reject(R"({"prompt":"hi","mask":"x"})");
    reject(R"({"prompt":"hi","scheduler":"custom","sigmas":[1,0.5]})");
    reject(R"({"steps":12})");
    std::puts("PASS image CLI jobs, edit controls, seeds and malformed inputs");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
