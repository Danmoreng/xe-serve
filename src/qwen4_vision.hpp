#pragma once
// Native Qwen4 Vision Encoder (qwen4_moe_vision: 27L ViT + 2x2 Spatial Merger)
// and Interleaved 3D M-RoPE Position Planner for xe-serve.

#include "l0_runtime.hpp"
#include "safetensors.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace xe2 {

struct Qwen4VisionConfig {
    int depth = 27;
    int hidden_size = 1152;
    int intermediate_size = 4304;
    int num_heads = 16;
    int head_dim = 72;
    int in_channels = 3;
    int patch_size = 16;
    int spatial_merge_size = 2;
    int temporal_patch_size = 2;
    int out_hidden_size = 2048;
    int num_position_embeddings = 2304; // 48 x 48
    int pos_grid_side = 48;
    float layernorm_eps = 1e-6f;
    double rope_theta = 10000.0;

    // Preprocessor defaults matching Qwen2VLImageProcessorFast / preprocessor_config.json
    // Default max_pixels safely caps single-image VRAM at ~2048x2048 (4096 merged tokens);
    // override up to 16777216 via XE_VISION_MAX_PIXELS.
    int min_pixels = 65536;          // 256 * 256
    int max_pixels = 2048 * 2048;    // 4194304

    // Qwen4 multimodal special token IDs
    int32_t vision_start_token_id = 248053;
    int32_t vision_end_token_id   = 248054;
    int32_t image_token_id        = 248056;
    int32_t video_token_id        = 248057;
};

struct Qwen4MRoPEPlan {
    std::vector<int32_t> pos_t;
    std::vector<int32_t> pos_h;
    std::vector<int32_t> pos_w;
    int32_t mrope_delta = 0;
};

// One encoded image ready to scatter into a Qwen4 prompt.
struct Qwen4ImageInput {
    int grid_h = 0;
    int grid_w = 0;
    int num_tokens = 0; // (grid_h / 2) * (grid_w / 2)
    uint64_t content_hash = 0;
    std::vector<uint16_t> embeds_bf16; // [num_tokens * 2048] BF16
};

// Prompt-level multimodal attachment passed into Qwen4Engine / Qwen4TPGroup.
struct Qwen4VisionContext {
    // One entry per image occurrence in prompt_ids:
    // prompt_pos is the starting token index of the <|image_pad|> run,
    // num_tokens == embeds_bf16.size() / 2048.
    struct Span {
        int prompt_pos = 0;
        int num_tokens = 0;
        const uint16_t* embeds_bf16 = nullptr;
    };
    std::vector<Span> spans;
    std::vector<int32_t> pos_t; // [prompt_len]
    std::vector<int32_t> pos_h; // [prompt_len]
    std::vector<int32_t> pos_w; // [prompt_len]
    int32_t mrope_delta = 0;

    bool active() const { return !spans.empty() || !pos_t.empty() || mrope_delta != 0; }
};

namespace vision {

// Utility BF16 <-> FP32 round-to-nearest-even (matches OpenCL kernels & PyTorch).
uint16_t f32_to_bf16_host(float f);
float bf16_to_f32_host(uint16_t b);

uint64_t hash_bytes_fnv1a64(const uint8_t* data, size_t len);

// Strict RFC 4648 base64 decoder (skips ASCII whitespace).
bool decode_base64(const std::string& b64, std::vector<uint8_t>& out, std::string& err);

// Parses `data:image/<subtype>;base64,<payload>` into raw image bytes.
// Rejects remote URLs (http/https/file) cleanly to prevent SSRF.
bool parse_image_data_uri(const std::string& url, std::vector<uint8_t>& out_bytes, std::string& err);

// Decodes PNG / JPEG / BMP / GIF / TGA / PNM bytes into tightly packed RGB uint8 [H * W * 3].
bool decode_image_rgb(const uint8_t* bytes, size_t len, int& out_w, int& out_h,
                      std::vector<uint8_t>& out_rgb, std::string& err);

// Exact Qwen2VLImageProcessorFast smart_resize (dimensions divisible by factor = patch_size * merge_size).
bool smart_resize(int height, int width, int factor, int min_pixels, int max_pixels,
                  int& out_h, int& out_w, std::string& err);

// Keys bicubic (a=-0.75) RGB resize with antialiasing on downsample (matches torchvision BICUBIC).
void resize_rgb_bicubic(const uint8_t* src, int src_w, int src_h,
                        int dst_w, int dst_h, std::vector<uint8_t>& dst);

// Normalizes RGB ((px/255 - 0.5)/0.5) and packs [grid_h*grid_w, 1536] BF16 patches
// in exact 2x2 spatial-merge block-major order (bh, bw, mh, mw) and (C=3, T=2, py=16, px=16).
void build_vision_patches_bf16(const uint8_t* rgb, int h, int w, const Qwen4VisionConfig& cfg,
                               int& out_grid_h, int& out_grid_w,
                               std::vector<uint16_t>& out_patches_bf16,
                               std::vector<float>* out_patches_f32 = nullptr);

// Computes exact interleaved 3D M-RoPE (T, H, W) positions and mrope_delta matching
// Qwen3_5Model.get_rope_index. Fails closed if image_grids_hw does not match <|image_pad|> runs.
bool compute_mrope_positions(const std::vector<int32_t>& prompt_ids,
                             const std::vector<std::pair<int, int>>& image_grids_hw,
                             Qwen4MRoPEPlan& out_plan,
                             std::string& err,
                             int32_t image_token_id = 248056,
                             int spatial_merge_size = 2);

// Resolves vision weights path: returns explicit_vision_path if provided (failing closed if missing),
// else auto-discovers model.visual.* inside model_dir or model_dir/qwen4_vision.safetensors.
std::string discover_vision_weights_path(const std::string& model_dir,
                                         const std::string& explicit_vision_path);

// Opens a vision weights file or directory into a SafetensorsStore.
void open_vision_safetensors(SafetensorsStore& st, const std::string& vision_path);

// Fail-closed validation of all 333 BF16 model.visual.* tensors and exact shapes.
bool validate_vision_safetensors(const SafetensorsStore& st, const Qwen4VisionConfig& cfg, std::string& err);

// Loads vision_config overrides from <dir>/config.json if present.
void load_vision_config_from_dir(const std::string& dir, Qwen4VisionConfig& cfg);

} // namespace vision

class Qwen4VisionEncoder {
public:
    Qwen4VisionConfig cfg_;

    Qwen4VisionEncoder(L0Runtime& l0,
                       const std::string& kernel_dir,
                       const std::string& vision_path,
                       const std::string& model_dir = "");
    ~Qwen4VisionEncoder();

    Qwen4VisionEncoder(const Qwen4VisionEncoder&) = delete;
    Qwen4VisionEncoder& operator=(const Qwen4VisionEncoder&) = delete;

    // Decodes raw image bytes (PNG/JPEG/etc.), smart-resizes, patchifies, runs 27L ViT + merger on GPU.
    bool encode_image(const uint8_t* bytes, size_t len,
                      int& out_grid_h, int& out_grid_w,
                      std::vector<uint16_t>& out_embeds_bf16,
                      std::string& err);

    // Runs 27L ViT + merger directly on pre-built [grid_h*grid_w, 1536] BF16 patches.
    // Optional debug outputs receive post-pos_embed and post-block0 FP32 activations when non-null.
    void encode_patches(const uint16_t* patches_bf16, int grid_h, int grid_w,
                        std::vector<uint16_t>& out_embeds_bf16,
                        std::vector<float>* dbg_after_pe = nullptr,
                        std::vector<float>* dbg_after_b0 = nullptr);

    // Computes pre-encode smart-resize dimensions & merged token count without running GPU.
    bool probe_image_tokens(const uint8_t* bytes, size_t len,
                            int& out_grid_h, int& out_grid_w, int& out_num_tokens,
                            std::string& err) const;

private:
    struct BlockWeights {
        void* norm1_w = nullptr;
        void* norm1_b = nullptr;
        void* qkv_w   = nullptr;
        void* qkv_b   = nullptr;
        void* proj_w  = nullptr;
        void* proj_b  = nullptr;
        void* norm2_w = nullptr;
        void* norm2_b = nullptr;
        void* fc1_w   = nullptr;
        void* fc1_b   = nullptr;
        void* fc2_w   = nullptr;
        void* fc2_b   = nullptr;
    };

    L0Runtime& l0_;
    ze_module_handle_t mod_vis_ = nullptr;
    ze_kernel_handle_t k_pos_add_ = nullptr;
    ze_kernel_handle_t k_ln_ = nullptr;
    ze_kernel_handle_t k_gemm_ = nullptr;
    ze_kernel_handle_t k_act_add_ = nullptr;
    ze_kernel_handle_t k_rope_2d_ = nullptr;
    ze_kernel_handle_t k_sdpa_ = nullptr;

    // Device weights (~852 MiB total BF16)
    void* d_patch_w_ = nullptr;
    void* d_patch_b_ = nullptr;
    void* d_pos_emb_ = nullptr;
    std::vector<BlockWeights> blocks_;
    void* d_merger_norm_w_ = nullptr;
    void* d_merger_norm_b_ = nullptr;
    void* d_merger_fc1_w_  = nullptr;
    void* d_merger_fc1_b_  = nullptr;
    void* d_merger_fc2_w_  = nullptr;
    void* d_merger_fc2_b_  = nullptr;
    void* d_inv_freq_      = nullptr; // [18] FP32

    // Lazily grown scratch buffers
    int scratch_cap_patches_ = 0;
    void* d_patches_    = nullptr;
    void* d_hidden_     = nullptr;
    void* d_norm_       = nullptr;
    void* d_qkv_        = nullptr;
    void* d_q_          = nullptr;
    void* d_k_          = nullptr;
    void* d_v_          = nullptr;
    void* d_attn_out_   = nullptr;
    void* d_proj_out_   = nullptr;
    void* d_mlp_mid_    = nullptr;
    void* d_merger_mid_ = nullptr;
    void* d_merger_out_ = nullptr;
    std::vector<void*> weight_allocs_;
    std::vector<void*> scratch_allocs_;

    void* upload_bf16_tensor(const SafetensorsStore& st, const std::string& name);
    void ensure_scratch(int n_patches);
    void free_scratch();
    void launch_gemm(void* A, void* W, void* bias, void* Y, int M, int N, int K);
};

} // namespace xe2
