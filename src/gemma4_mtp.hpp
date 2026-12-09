// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "gemma4_model.hpp"

#include <array>
#include <string>

namespace xe2 {

// Single-position MTP for the official Gemma 4 E4B Assistant.
class Gemma4MtpDrafter {
public:
    Gemma4MtpDrafter(Gemma4Engine& target, const std::string& model_dir);
    static constexpr int max_draft() { return 7; }
    // The target's final normalized hidden state lives in d_norm_ until the next target forward.
    void set_target_hidden_row(int row) { target_hidden_row_ = row; }
    void propose(int token, int anchor_pos, int count, int* out);

private:
    struct Layer {
        const Gemma4LayerWeights* owner = nullptr;
        void* input_norm = nullptr;
        void* q_proj = nullptr;
        void* q_norm = nullptr;
        void* o_proj = nullptr;
        void* post_attention_norm = nullptr;
        void* pre_ffn_norm = nullptr;
        void* gate_up = nullptr;
        void* down = nullptr;
        void* post_ffn_norm = nullptr;
        void* scalar = nullptr;
    };

    Gemma4Engine& target_;
    L0Runtime& l0_;
    std::array<Layer, 4> layers_{};
    int target_hidden_row_ = 0;
    float eps_ = 1e-6f;

    void* pre_projection_ = nullptr;
    void* post_projection_ = nullptr;
    void* final_norm_ = nullptr;
    void* centroids_ = nullptr;
    void* embedding_ = nullptr;
    void* ordering_ = nullptr;

    ze_kernel_handle_t k_centroids_ = nullptr;
    ze_kernel_handle_t k_ordered_argmax_ = nullptr;

    int* h_token_ = nullptr;
    int* h_positions_ = nullptr;
    void* d_token_ = nullptr;
    void* d_positions_ = nullptr;
    void* d_input_ = nullptr;
    void* d_hidden_ = nullptr;
    void* d_norm_ = nullptr;
    void* d_linear_ = nullptr;
    void* d_q_ = nullptr;
    void* d_attn_ = nullptr;
    void* d_mlp_activation_ = nullptr;
    void* d_centroid_scores_ = nullptr;
    void* d_cluster_values_ = nullptr;
    void* d_cluster_ids_ = nullptr;
    void* d_top_values_ = nullptr;
    void* d_top_ids_ = nullptr;
    void* d_wg_max_ = nullptr;
    void* d_wg_ids_ = nullptr;

    void project(void* input, void* weight, void* output, int K, int N);
    // Copies the target state and runs `count` draft steps (no host sync inside).
    void enqueue_propose(int bucket, int row, int count);
};

} // namespace xe2
