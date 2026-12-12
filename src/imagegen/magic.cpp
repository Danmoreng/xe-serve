// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "magic.hpp"
#include "magic_vision.hpp"
#include "magic_prompt.hpp"
#include "condition.hpp"
#include "prompt.hpp"
#include "request.hpp"
#include "plan.hpp"
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <utility>

namespace xe2::imagegen {
namespace {
namespace fs = std::filesystem;
constexpr int width = 4096, kv = 1024, inner = 12288, vocab = 151936, depth = 36;
constexpr int chunk = 512;
using Ids = std::vector<int64_t>;
using Position = IdeogramGeometry::Position;
using Vec = std::vector<float>;

// Run the language model with the BF16 adapter folded into dequantized
// weights. This avoids requantizing the sum and keeps adapter work outside
// the token loop. It can change the next-token choice versus Comfy's
// stochastic INT8 repacking, even for greedy decoding.
struct Language {
    Device& gpu;
    L0Runtime& l0_;
    const SafetensorsStore& encoder;
    Weights weights;
    ze_kernel_handle_t cvt, cast, add, gemv, rms, rope, attention, swiglu;
    float *state, *x, *q, *gate, *up, *angles, *logits;
    std::array<float*,depth> keys{},values{};
    int capacity = 0;
    Language(Device& device, const SafetensorsStore& source, const SafetensorsStore& adapter,
             const std::string& kernels)
        : gpu(device), l0_(gpu.l0_), encoder(source) {
        cvt = l0_.get_kernel(gpu.image,"id46_convrot");
        cast = l0_.get_kernel(gpu.image,"id46_magic_cast");
        add = l0_.get_kernel(gpu.image,"id46_magic_add");
        gemv = l0_.get_kernel(gpu.image,"id46_magic_linear");
        rms = l0_.get_kernel(gpu.image,"id46_enc_rms");
        rope = l0_.get_kernel(gpu.image,"id46_enc_rope");
        attention = l0_.get_kernel(gpu.image,"id46_enc_attention");
        swiglu = l0_.get_kernel(gpu.image,"id46_enc_swiglu");
        auto transpose = l0_.get_kernel(gpu.image,"id46_magic_transpose");
        auto vision = l0_.load_module(kernels,"qwen4_vision");
        auto merge = l0_.get_kernel(vision,"vis_gemm_bf16_bias");

        // Reuse the image workspaces as disjoint staging panels. Even the
        // language head is converted in bounded panels below maxMemAllocSize.
        constexpr int panel = inner*width;
        auto* codes = reinterpret_cast<int8_t*>(gpu.qkv);
        auto* scales = reinterpret_cast<float*>(codes+panel);
        auto* zeros = reinterpret_cast<uint16_t*>(scales+vocab);
        Vec empty(inner);
        L0Runtime::DmaUnwindGuard guard(l0_);
        l0_.h2d(zeros,empty.data(),inner*2);
        l0_.sync();
        auto linear = [&](const std::string& name, int n, int k, bool patch = true) {
            const auto& sc = tensor(encoder,name+".weight_scale","F32",{n,1});
            const auto& src = tensor(encoder,name+".weight","I8",{n,k});
            auto* dst = static_cast<uint16_t*>(l0_.alloc_device(size_t(2)*n*k));
            weights[name] = dst;
            gpu.upload(encoder,sc,scales);
            for (int first = 0; first < n; first += panel/k) {
                const int rows = std::min(n-first,panel/k);
                auto part = src;
                part.file_off += size_t(first)*k;
                part.data += size_t(first)*k;
                part.nbytes = size_t(rows)*k;
                gpu.upload(encoder,part,codes);
                l0_.launch(cvt,k/256,rows,1,16,1,1,codes,scales+first,dst+size_t(first)*k,k);
            }
            if (!patch) return;
            const auto path = "text_encoders.transformer."+name+".";
            const auto& alpha = tensor(adapter,path+"alpha","F32",{});
            check(view<float>(alpha)[0] == 32.f,"unexpected Magic Prompt adapter alpha");
            auto* a = gpu.a;
            auto* at = a+inner*128;
            auto* b = gpu.h;
            gpu.upload(adapter,tensor(adapter,path+"lora_A.weight","BF16",{128,k}),a);
            gpu.upload(adapter,tensor(adapter,path+"lora_B.weight","BF16",{n,128}),b);
            l0_.launch(transpose,k*128/256,1,1,256,1,1,a,at,k);
            l0_.launch(merge,k/64,n/64,1,128,1,1,b,at,zeros,dst,n,k,128,3);
        };
        auto gain = [&](const std::string& name, int size) {
            weights[name] = gpu.upload(encoder,tensor(encoder,name+".weight","BF16",{size}));
        };
        for (int i = 0; i < depth; ++i) {
            const auto p = "model.layers."+std::to_string(i)+".";
            gain(p+"input_layernorm",width);
            gain(p+"post_attention_layernorm",width);
            gain(p+"self_attn.q_norm",128);
            gain(p+"self_attn.k_norm",128);
            linear(p+"self_attn.q_proj",width,width);
            linear(p+"self_attn.k_proj",kv,width);
            linear(p+"self_attn.v_proj",kv,width);
            linear(p+"self_attn.o_proj",width,width);
            linear(p+"mlp.gate_proj",inner,width);
            linear(p+"mlp.up_proj",inner,width);
            linear(p+"mlp.down_proj",width,inner);
        }
        gain("model.norm",width);
        linear("lm_head",vocab,width,false);
        l0_.sync();
        // Float activations, BF16 XMX panels, permanent KV pages by layer.
        state = reinterpret_cast<float*>(gpu.qkv);
        x = state + width*chunk;
        q = x + width*chunk;
        gate = q + width*chunk;
        up = gate + inner*chunk;
        angles = up + inner*chunk;
        logits = angles + 128*chunk;
        static_assert(4*((3*width+2*inner+128)*chunk+vocab) < 6*image_rows*hidden);
        static_assert(inner*chunk < image_rows*hidden);
    }

    void reserve(int n) {
        check(n <= magic_detail::context_limit,"Magic Prompt context exceeds 32768 tokens");
        if (n <= capacity) return;
        // Only grow between independent conversations. Old KV contents
        // are never used by the next pass.
        for (int i = 0; i < depth; ++i) {
            if (capacity) l0_.free_device(keys[i],size_t(capacity)*kv*8);
            keys[i] = static_cast<float*>(l0_.alloc_device(size_t(n)*kv*8));
            values[i] = keys[i]+n*kv;
        }
        capacity = n;
    }

    void project(const std::string& name, float* input, float* output, int n, int k, int rows) {
        auto* w = weights.at(name);
        if (rows == 1) {
            l0_.launch(gemv,n/4,1,1,64,1,1,input,w,output,k,int(output==state));
            return;
        }
        l0_.launch(cast,rows*k/256,1,1,256,1,1,input,gpu.a,0);
        if (gpu.use_wide && rows >= 128)
            l0_.launch(gpu.wide,n/256,(rows+255)/256,1,512,1,1,gpu.a,w,gpu.h,rows,n,k,8);
        else l0_.launch(gpu.mm,n/64,(rows+63)/64,1,128,1,1,gpu.a,w,gpu.h,rows,n,k);
        l0_.launch(cast,rows*n/256,1,1,256,1,1,output,gpu.h,output==state?2:1);
    }

    struct Token {
        int64_t id;
        Position pos;
        const VisionInput* vision = nullptr;
        int patch = 0;
    };

    // Embeddings for one bounded chunk. Image positions consume one KV
    // slot per merged patch, but advance the text coordinate only by
    // max(grid_height, grid_width), including across chunk boundaries.
    Vec forward(std::span<const Token> sequence, int past, bool need_logits) {
        const int rows = int(sequence.size());
        check(rows > 0 && rows <= chunk && past+rows <= capacity,"invalid Magic Prompt prefill");
        const auto& embedding = tensor(encoder,"model.embed_tokens.weight","I8",{vocab,width});
        const auto s = view<float>(tensor(encoder,"model.embed_tokens.weight_scale","F32",{vocab,1}));
        Vec factors(rows),table(rows*128);
        std::vector<uint8_t> selected(rows*width);
        for (int j = 0; j < rows; ++j) {
            const auto& t = sequence[j];
            check(t.id >= 0 && t.id < vocab,"invalid Magic Prompt token");
            std::memcpy(selected.data()+j*width,embedding.data+t.id*width,width);
            factors[j] = s[t.id];
            for (int i = 0; i < 64; ++i) {
                const auto [c,sine] = qwen_rotary(t.pos,i);
                table[j*128+2*i] = c;
                table[j*128+2*i+1] = sine;
            }
        }
        auto* scale = reinterpret_cast<float*>(gpu.a+chunk*width);
        L0Runtime::DmaUnwindGuard guard(l0_);
        l0_.h2d(gpu.a,selected.data(),selected.size());
        l0_.h2d(scale,factors.data(),rows*4);
        l0_.h2d(angles,table.data(),table.size()*4);
        l0_.sync();
        l0_.launch(cvt,width/256,rows,1,16,1,1,gpu.a,scale,gpu.h,width);
        l0_.launch(cast,rows*width/256,1,1,256,1,1,state,gpu.h,1);
        auto inject = [&](int layer) {
            for (int i = 0; i < rows;) {
                const auto& t = sequence[i];
                if (!t.vision) { ++i; continue; }
                int end = i+1;
                while (end < rows && sequence[end].vision == t.vision) ++end;
                const auto& values = layer < 0 ? t.vision->main : t.vision->deep.at(layer);
                check(values.size() >= size_t(t.patch+end-i)*width,"invalid vision feature buffer");
                const int count = (end-i)*width;
                if (layer < 0) {
                    l0_.h2d(state+i*width,values.data()+t.patch*width,count*4);
                    l0_.sync();
                } else {
                    l0_.h2d(gpu.a,values.data()+t.patch*width,count*4);
                    l0_.sync();
                    l0_.launch(add,count/256,1,1,256,1,1,state+i*width,gpu.a);
                }
                i = end;
            }
        };
        inject(-1);
        for (int layer = 0; layer < depth; ++layer) {
            const auto p = "model.layers."+std::to_string(layer)+".";
            const auto attn = p+"self_attn.";
            auto* k = keys[layer] + past*kv;
            auto* v = values[layer] + past*kv;
            l0_.launch(rms,rows,1,1,256,1,1,state,weights.at(p+"input_layernorm"),x);
            project(attn+"q_proj",x,q,width,width,rows);
            project(attn+"k_proj",x,k,kv,width,rows);
            project(attn+"v_proj",x,v,kv,width,rows);
            l0_.launch(rope,32,rows,1,16,1,1,q,weights.at(attn+"q_norm"),angles);
            l0_.launch(rope,8,rows,1,16,1,1,k,weights.at(attn+"k_norm"),angles);
            l0_.launch(attention,32,rows,1,16,1,1,q,keys[layer],values[layer],x,past);
            project(attn+"o_proj",x,state,width,width,rows);
            l0_.launch(rms,rows,1,1,256,1,1,state,weights.at(p+"post_attention_layernorm"),x);
            project(p+"mlp.gate_proj",x,gate,inner,width,rows);
            project(p+"mlp.up_proj",x,up,inner,width,rows);
            l0_.launch(swiglu,rows*inner/256,1,1,256,1,1,gate,up);
            project(p+"mlp.down_proj",gate,state,width,inner,rows);
            if (layer < 3) inject(layer);
        }
        if (!need_logits) { l0_.sync(); return {}; }
        l0_.launch(rms,1,1,1,256,1,1,state+(rows-1)*width,weights.at("model.norm"),x);
        project("lm_head",x,logits,vocab,width,1);
        Vec scores(vocab);
        L0Runtime::DmaUnwindGuard readback(l0_);
        l0_.d2h(scores.data(),logits,scores.size()*4);
        l0_.sync();
        return scores;
    }

    int choose(const Vec& scores, const MagicOptions& options, std::mt19937_64& gen) {
        for (float v : scores) check(std::isfinite(v),"nonfinite Magic Prompt logits");
        if (options.temperature == 0)
            return int(std::max_element(scores.begin(),scores.end())-scores.begin());
        std::vector<int> idx(vocab);
        std::iota(idx.begin(),idx.end(),0);
        const int count = options.top_k ? options.top_k : vocab;
        std::partial_sort(idx.begin(),idx.begin()+count,idx.end(),[&](int a,int b) {
            return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
        });
        std::vector<double> p;
        double total = 0;
        for (int i = 0; i < count; ++i) {
            total += std::exp((scores[idx[i]]-scores[idx.front()])/options.temperature);
            p.push_back(total);
        }
        const auto last = std::lower_bound(p.begin(),p.end(),options.top_p*total);
        const double draw = std::generate_canonical<double,53>(gen) * *last;
        return idx[std::lower_bound(p.begin(),last,draw)-p.begin()];
    }

    struct Answer {
        Ids ids;
        size_t prefill;
    };

    Answer complete(const Ids& ids, const std::vector<VisionInput>& vision, const MagicOptions& options) {
        std::vector<Token> tokens;
        size_t image = 0;
        int pos = 0;
        for (const auto id : ids) {
            if (id == 151655 && image < vision.size()) {
                const auto& entry = vision[image++];
                for (int y = 0; y < entry.height; ++y)
                    for (int x = 0; x < entry.width; ++x)
                        tokens.push_back({id,{pos,pos+y,pos+x},&entry,y*entry.width+x});
                pos += std::max(entry.height,entry.width);
            } else {
                tokens.push_back({id,{pos,pos,pos}});
                ++pos;
            }
        }
        check(image == vision.size(),"missing Magic Prompt reference placeholder");
        reserve(magic_detail::context_capacity(tokens.size(),options.max_length));
        int past = 0;
        Vec scores;
        while (past < int(tokens.size())) {
            const int n = std::min(int(tokens.size())-past,chunk);
            scores = forward(std::span(tokens).subspan(past,n),past,past+n == int(tokens.size()));
            past += n;
        }
        std::mt19937_64 rng(options.seed);
        Ids result;
        for (int i = 0; i < options.max_length; ++i) {
            const int next = choose(scores,options,rng);
            if (!magic_detail::emit_token(next,past)) break;
            result.push_back(next);
            if (i+1 == options.max_length) break;
            Token token{next,{pos,pos,pos}};
            scores = forward({&token,1},past,true);
            ++past;
            ++pos;
        }
        return {std::move(result),tokens.size()};
    }
};

void save(const fs::path& path, const std::string& data) {
    std::ofstream out(path,std::ios::binary);
    out.write(data.data(),data.size());
    out.close();
    check(bool(out),"Magic Prompt output failed");
}
} // namespace

std::string expand_prompt(const fs::path& manifest, const std::string& kernels, const fs::path& lora,
                          const fs::path& output, const MagicOptions& options) {
    const auto start = Clock::now();
    check_output(output);
    const auto doc = JsonParser::parse_document(read_input(manifest),true);
    const auto dir = fs::canonical(manifest).parent_path();
    const auto& files = doc.at("components").at("encoder").arr;
    check(doc.at("precision").as_str()=="int8_convrot" && files.size()==1,"Magic Prompt needs INT8 Qwen3-VL");
    const auto path = dir / files[0].at("path").as_str();
    verify_magic_weights(path,lora);
    PromptTokenizer tokenizer(dir/"tokenizer");
    SafetensorsStore encoder,adapter;
    encoder.open_file(path.string());
    adapter.open_file(lora.string());
    const auto setup = Clock::now();
    Device gpu(image_rows,kernels);
    check(gpu.l0_.device_id_ == 0xe223 && gpu.l0_.total_vram_bytes_ >= (29ULL<<30),"Magic Prompt requires B70");
    auto references = magic_vision(gpu,encoder,adapter,kernels,options.images);
    const auto& images = references.dimensions;
    const auto language = Clock::now();
    Language model(gpu,encoder,adapter,kernels);
    const auto loaded = Clock::now();
    check(fs::create_directories(output),"cannot create Magic Prompt run directory");
    std::ostringstream passes;
    int pass = 0;
    auto caption = magic_caption(dir/"tokenizer",options,images,[&](const std::string& raw) {
        const auto begin = Clock::now();
        auto ids = tokenizer.encode_raw(raw);
        auto result = model.complete(ids,references.features,options);
        const auto text = tokenizer.decode(result.ids);
        save(output/("pass-"+std::to_string(pass)+".txt"),text);
        const auto stop = int(result.ids.size()) == options.max_length ? "max_length" : "eos";
        passes << (pass?",":"") << "{\"tokens\":" << result.ids.size() << ",\"prefill_tokens\":" << result.prefill
               << ",\"kv_capacity\":" << model.capacity << ",\"stop\":\"" << stop << "\",\"ms\":" << elapsed_ms(begin) << '}';
        ++pass;
        std::cerr << "Magic Prompt pass " << pass << " produced " << result.ids.size() << " tokens\n";
        return text;
    });
    const auto rendered = tokenizer.tokenize(caption);
    save(output/"caption.json",caption);
    std::ostringstream report;
    report << "{\"mode\":\"native_magic\",\"complete\":true,\"seed\":" << options.seed
           << ",\"temperature\":" << options.temperature << ",\"top_p\":" << options.top_p
           << ",\"top_k\":" << options.top_k << ",\"max_length\":" << options.max_length
           << ",\"patches\":252,\"vision_patches\":" << (images.empty()?0:116)
           << ",\"references\":" << images.size() << ",\"caption_tokens\":" << rendered.size()
           << ",\"setup_and_vision_ms\":" << std::chrono::duration<double,std::milli>(language-setup).count()
           << ",\"load_ms\":" << std::chrono::duration<double,std::milli>(loaded-language).count()
           << ",\"passes\":[" << passes.str() << "],\"total_ms\":" << elapsed_ms(start)
           << ",\"peak_device_bytes\":" << gpu.l0_.image_peak_bytes_ << '}';
    save(output/"report.json",report.str());
    return caption;
}

int magic(const fs::path& manifest, const std::string& kernels, const fs::path& lora,
          const fs::path& output, int count, char** args) {
    const auto caption = expand_prompt(manifest,kernels,lora,output,magic_options(count,args));
    std::cout << caption << '\n';
    return 0;
}
} // namespace xe2::imagegen
