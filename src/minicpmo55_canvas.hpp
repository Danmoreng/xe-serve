// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

struct MiniCPMO55RowPos {
    int kv = 0; // Physical KV/text cursor (always increments +1 per row, drives GDN conv ring)
    int t = 0;  // Interleaved M-RoPE T coordinate
    int h = 0;  // Interleaved M-RoPE H coordinate
    int w = 0;  // Interleaved M-RoPE W coordinate
};

struct MiniCPMO55VisionGrid {
    int input_w = 0;
    int input_h = 0;
    int resized_w = 0;
    int resized_h = 0;
    int patch_h = 0;
    int patch_w = 0;
    int out_h = 0;
    int out_w = 0;
    bool downsample_16x = true;

    int num_patches() const { return patch_h * patch_w; }
    int num_vision_rows() const { return out_h * out_w; }
};

// Exact MiniCPM-o 5.5 unsliced aspect-preserving vision grid (Appendix D.1).
// Matches OpenBMB processing_minicpmo.py (int truncation before ensure_divide rounding):
//   448x448   -> patch 32x32 -> out 8x8  (64 rows)
//   1130x1000 -> target 475x421 -> out 8x8  (64 rows)
//   1280x720  -> patch 24x44 -> out 6x11 (66 rows)
//   640x480   -> patch 28x36 -> out 7x9  (63 rows)
//   720x1280  -> patch 44x24 -> out 11x6 (66 rows)
inline MiniCPMO55VisionGrid compute_minicpmo55_vision_grid(int width, int height,
                                                           int scale_resolution = 448,
                                                           int patch_size = 14,
                                                           bool downsample_16x = true) {
    if (width <= 0 || height <= 0 || width > 16384 || height > 16384) {
        throw std::invalid_argument("MiniCPM-o 5.5 vision: invalid image dimensions " +
                                    std::to_string(width) + "x" + std::to_string(height));
    }
    const int merge_factor = downsample_16x ? 4 : 2;
    const int step_px = patch_size * merge_factor; // 56 for 16x, 28 for 4x
    const double area = static_cast<double>(scale_resolution) * static_cast<double>(scale_resolution);
    const double ratio = static_cast<double>(width) / static_cast<double>(height);
    const int target_h_px = std::max(1, static_cast<int>(std::sqrt(area / ratio)));
    const int target_w_px = std::max(1, static_cast<int>(static_cast<double>(target_h_px) * ratio));

    // Match Python round() (round half to even) on target_px / step_px.
    auto round_half_even = [](double x) -> int {
        const double fl = std::floor(x);
        const double frac = x - fl;
        if (frac < 0.5) return static_cast<int>(fl);
        if (frac > 0.5) return static_cast<int>(fl) + 1;
        const int n = static_cast<int>(fl);
        return (n & 1) ? (n + 1) : n;
    };

    MiniCPMO55VisionGrid g;
    g.input_w = width;
    g.input_h = height;
    g.downsample_16x = downsample_16x;
    g.out_h = std::max(1, round_half_even(static_cast<double>(target_h_px) / static_cast<double>(step_px)));
    g.out_w = std::max(1, round_half_even(static_cast<double>(target_w_px) / static_cast<double>(step_px)));
    g.patch_h = g.out_h * merge_factor;
    g.patch_w = g.out_w * merge_factor;
    g.resized_h = g.patch_h * patch_size;
    g.resized_w = g.patch_w * patch_size;
    return g;
}

// Authoritative canvas M-RoPE position tracker (Appendix C.1, oracle: mrope_canvas.py CanvasStreamPositions).
// Separates physical KV/GDN row index `kv_cursor` from rotary canvas cursor `canvas_cursor`.
class CanvasStreamPositions {
public:
    struct Snapshot {
        int kv_cursor = 0;
        int canvas_cursor = 0;
    };

    int kv_cursor() const { return kv_cursor_; }
    int canvas_cursor() const { return canvas_cursor_; }

    void reset(int kv = 0, int canvas = 0) {
        kv_cursor_ = kv;
        canvas_cursor_ = canvas;
    }

    Snapshot snapshot() const { return {kv_cursor_, canvas_cursor_}; }
    void restore(const Snapshot& s) {
        kv_cursor_ = s.kv_cursor;
        canvas_cursor_ = s.canvas_cursor;
    }

    // Ordinary text, control marker, slot boundary, or audio row outside an image group:
    //   (p, p, p), then kv += 1, p += 1.
    MiniCPMO55RowPos next_scalar() {
        const MiniCPMO55RowPos pos{kv_cursor_, canvas_cursor_, canvas_cursor_, canvas_cursor_};
        ++kv_cursor_;
        ++canvas_cursor_;
        return pos;
    }

    void append_scalar_run(int count, std::vector<MiniCPMO55RowPos>& out) {
        if (count < 0) throw std::invalid_argument("CanvasStreamPositions: negative scalar run");
        out.reserve(out.size() + static_cast<size_t>(count));
        for (int i = 0; i < count; ++i) out.push_back(next_scalar());
    }

    // Unsliced image group: <image>, out_h * out_w vision embeddings in row-major (r, c), </image>.
    //   <image> : (p, max(p-1, 0), max(p-1, 0))
    //   (r, c)  : (p, p + r, p + c)
    //   </image>: (p, p + out_h, p + out_w), then p = p + max(out_h, out_w) + 1.
    void append_unsliced_image_group(int out_h, int out_w, std::vector<MiniCPMO55RowPos>& out) {
        if (out_h <= 0 || out_w <= 0) {
            throw std::invalid_argument("CanvasStreamPositions: image grid must be positive");
        }
        const int p = canvas_cursor_;
        const int prev = std::max(p - 1, 0);
        out.reserve(out.size() + static_cast<size_t>(out_h * out_w + 2));

        // Image start token
        out.push_back(MiniCPMO55RowPos{kv_cursor_++, p, prev, prev});
        // Image patch rows in row-major spatial order
        for (int r = 0; r < out_h; ++r) {
            for (int c = 0; c < out_w; ++c) {
                out.push_back(MiniCPMO55RowPos{kv_cursor_++, p, p + r, p + c});
            }
        }
        // Image end token
        out.push_back(MiniCPMO55RowPos{kv_cursor_++, p, p + out_h, p + out_w});
        canvas_cursor_ = p + std::max(out_h, out_w) + 1;
    }

private:
    int kv_cursor_ = 0;
    int canvas_cursor_ = 0;
};

// Streaming 16 kHz Whisper-medium rolling mel front-end & cache boundary tracker (Appendix D.2).
// Faithfully implements:
// - 560-zero initial startup pad on first microphone block (tracked independently of unit counter!)
// - Hop-160 alignment: initial 16,560 -> 16,480 consumed + 80 real sample carry
// - 400-sample Hann STFT, hop 160, power spectrum, last-frame drop, 80 mel bins, log10(max(x, 1e-10))
// - < 5s retained waveform clip to -10.0; >= 5s clip to (window_max - 8.0); scale (log_spec + 4.0) / 4.0
// - 30s sliding window trigger: drop 10s (160,000 samples / 1,000 frames) with hop alignment, advance base_T
// - Whisper 1500-pos reset rule: cached_positions + ceil(mel_frames / 2) >= 1500 (resets at 1450 + 52)
// - Full snapshot/restore for pre-unit rollback
class MiniCPMO55RollingMel {
public:
    static constexpr int kSampleRate = 16000;
    static constexpr int kNfft = 400;
    static constexpr int kHop = 160;
    static constexpr int kNumMelBins = 80;
    static constexpr int kInitZeroPad = 560;         // 35 ms startup pad -> 16,560 -> 16,480 + 80 carry
    static constexpr int kNormSwitchSamples = 80000; // 5 seconds at 16 kHz
    static constexpr int kWindowMaxSamples = 480000; // 30 seconds at 16 kHz
    static constexpr int kWindowDropSamples = 160000;// 10 seconds dropped on 30s slide
    static constexpr int kMaxWhisperPos = 1500;
    static constexpr int kCnnRedundancyFrames = 2;   // 20 ms left/right CNN context

    struct ChunkOutput {
        std::vector<float> mel_80xT;  // [80, num_mel_frames] row-major (bin-major)
        int num_mel_frames = 0;       // 102 on initial 1s block, 104 on subsequent 1s blocks
        int left_trim_cnn = 0;        // 0 on initial, 1 on subsequent (2 mel frames -> 1 stride-2 CNN frame)
        int right_trim_cnn = 1;       // 1 right CNN frame (2 mel frames -> 1 stride-2 CNN frame)
        int valid_cnn_frames = 0;     // 50 useful Whisper states per full 1s unit -> 10 pooled LLM rows
        int global_frame_start = 0;   // stable global mel frame index
        bool triggered_5s_norm = false;
        bool triggered_30s_slide = false;
        bool whisper_cache_reset = false;
        int whisper_cached_pos_after = 0;
    };

    struct Snapshot {
        std::vector<float> carry_samples;
        std::vector<float> rolling_pcm;
        int64_t base_frame = 0;
        int64_t emitted_frames = 0;
        int mic_block_count = 0;
        int whisper_cached_pos = 0;
        bool norm_dynamic = false;
    };

    MiniCPMO55RollingMel() {
        init_hann_window();
        init_mel_filterbank();
    }

    void reset() {
        carry_samples_.clear();
        rolling_pcm_.clear();
        base_frame_ = 0;
        emitted_frames_ = 0;
        mic_block_count_ = 0;
        whisper_cached_pos_ = 0;
        norm_dynamic_ = false;
    }

    Snapshot snapshot() const {
        return {carry_samples_, rolling_pcm_, base_frame_, emitted_frames_,
                mic_block_count_, whisper_cached_pos_, norm_dynamic_};
    }

    void restore(const Snapshot& s) {
        carry_samples_ = s.carry_samples;
        rolling_pcm_ = s.rolling_pcm;
        base_frame_ = s.base_frame;
        emitted_frames_ = s.emitted_frames;
        mic_block_count_ = s.mic_block_count;
        whisper_cached_pos_ = s.whisper_cached_pos;
        norm_dynamic_ = s.norm_dynamic;
    }

    int mic_block_count() const { return mic_block_count_; }
    int carry_size() const { return static_cast<int>(carry_samples_.size()); }
    int64_t base_frame() const { return base_frame_; }
    int64_t emitted_frames() const { return emitted_frames_; }
    int whisper_cached_pos() const { return whisper_cached_pos_; }
    bool norm_dynamic() const { return norm_dynamic_; }

    // Process one microphone PCM chunk (normally 16,000 finite float32 samples at 16 kHz).
    ChunkOutput push_pcm(const float* samples, int num_samples) {
        if (!samples || num_samples <= 0) {
            throw std::invalid_argument("MiniCPMO55RollingMel: empty PCM chunk");
        }
        for (int i = 0; i < num_samples; ++i) {
            if (!std::isfinite(samples[i])) {
                throw std::invalid_argument("MiniCPMO55RollingMel: non-finite PCM sample at index " +
                                            std::to_string(i));
            }
        }

        const bool is_first_mic = (mic_block_count_ == 0);
        std::vector<float> incoming;
        incoming.reserve(carry_samples_.size() + static_cast<size_t>(num_samples) +
                         (is_first_mic ? kInitZeroPad : 0));
        if (is_first_mic) {
            incoming.insert(incoming.end(), kInitZeroPad, 0.0f);
        } else if (!carry_samples_.empty()) {
            incoming.insert(incoming.end(), carry_samples_.begin(), carry_samples_.end());
        }
        incoming.insert(incoming.end(), samples, samples + num_samples);

        // Align down to 160-sample hop: first 1s block (16,560) consumes 16,480 and carries 80 real samples.
        const int aligned = (static_cast<int>(incoming.size()) / kHop) * kHop;
        if (aligned < kNfft) {
            throw std::invalid_argument("MiniCPMO55RollingMel: insufficient samples for one STFT hop");
        }
        carry_samples_.assign(incoming.begin() + aligned, incoming.end());

        ChunkOutput out;
        // Append consumed samples to the rolling waveform window; trigger 30s -> drop 10s slide before extraction.
        rolling_pcm_.insert(rolling_pcm_.end(), incoming.begin(), incoming.begin() + aligned);
        if (static_cast<int>(rolling_pcm_.size()) >= kWindowMaxSamples) {
            rolling_pcm_.erase(rolling_pcm_.begin(), rolling_pcm_.begin() + kWindowDropSamples);
            base_frame_ += (kWindowDropSamples / kHop);
            out.triggered_30s_slide = true;
        }
        if (!norm_dynamic_ && static_cast<int>(rolling_pcm_.size()) >= kNormSwitchSamples) {
            norm_dynamic_ = true;
            out.triggered_5s_norm = true;
        }

        // Compute log-mel spectrogram over the retained rolling window (center-padded Hann STFT, drop last frame).
        // Initial 16,480 samples -> 103 STFT frames: 100 stable + 2 right CNN redundancy + 1 right STFT margin
        // (160 + 80 carried = 240 samples >= n_fft/2=200 so emitted frames never touch right reflection padding).
        const int total_frames = static_cast<int>(rolling_pcm_.size()) / kHop;
        const int stable_end_global = static_cast<int>(base_frame_) + total_frames - kCnnRedundancyFrames - 1;
        const int new_stable_frames = std::max(0, stable_end_global - static_cast<int>(emitted_frames_));

        // Window to emit for Whisper CNN:
        // Initial block: [0 .. 102) -> 102 mel frames (0 left extra, 2 right extra) -> 51 CNN -> trim 1 right = 50
        // Subsequent:    [emitted - 2 .. emitted + 100 + 2) -> 104 mel frames (2 left, 2 right) -> 52 CNN -> trim 1+1 = 50
        const int left_extra = is_first_mic ? 0 : kCnnRedundancyFrames;
        const int right_extra = kCnnRedundancyFrames;
        const int emit_global_start = static_cast<int>(emitted_frames_) - left_extra;
        const int emit_local_start = std::max(0, emit_global_start - static_cast<int>(base_frame_));
        const int emit_frames = std::min(total_frames - emit_local_start,
                                         new_stable_frames + left_extra + right_extra);
        if (emit_frames <= 0) {
            throw std::runtime_error("MiniCPMO55RollingMel: zero mel frames emitted");
        }

        std::vector<float> full_mel = compute_log_mel(rolling_pcm_, total_frames, norm_dynamic_);
        out.mel_80xT.resize(static_cast<size_t>(kNumMelBins) * static_cast<size_t>(emit_frames));
        for (int b = 0; b < kNumMelBins; ++b) {
            for (int t = 0; t < emit_frames; ++t) {
                out.mel_80xT[static_cast<size_t>(b) * static_cast<size_t>(emit_frames) + static_cast<size_t>(t)] =
                    full_mel[static_cast<size_t>(b) * static_cast<size_t>(total_frames) +
                             static_cast<size_t>(emit_local_start + t)];
            }
        }
        out.num_mel_frames = emit_frames;
        out.left_trim_cnn = left_extra / 2;
        out.right_trim_cnn = right_extra / 2;
        const int pre_trim_cnn = (emit_frames + 1) / 2; // ceil(mel_frames / 2)
        out.valid_cnn_frames = std::max(0, pre_trim_cnn - out.left_trim_cnn - out.right_trim_cnn);
        out.global_frame_start = static_cast<int>(emitted_frames_);

        // Whisper position-limit reset check uses PRE-TRIM CNN length (Appendix D.2 item 4):
        // Reset when cached_positions + ceil(mel_frames / 2) >= 1500.
        if (whisper_cached_pos_ + pre_trim_cnn >= kMaxWhisperPos) {
            whisper_cached_pos_ = 0;
            out.whisper_cache_reset = true;
        }
        whisper_cached_pos_ += out.valid_cnn_frames;
        out.whisper_cached_pos_after = whisper_cached_pos_;

        emitted_frames_ = stable_end_global;
        ++mic_block_count_;
        return out;
    }

private:
    std::array<float, kNfft> hann_{};
    std::vector<float> mel_fb_; // [kNumMelBins, kNfft/2 + 1]
    std::vector<float> carry_samples_;
    std::vector<float> rolling_pcm_;
    int64_t base_frame_ = 0;
    int64_t emitted_frames_ = 0;
    int mic_block_count_ = 0;
    int whisper_cached_pos_ = 0;
    bool norm_dynamic_ = false;

    void init_hann_window() {
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        for (int i = 0; i < kNfft; ++i) {
            hann_[static_cast<size_t>(i)] = static_cast<float>(0.5 * (1.0 - std::cos(kTwoPi * i / kNfft)));
        }
    }

    // Slaney-normalized 80-bin Whisper mel filterbank (0..8000 Hz at 16 kHz, 201 FFT bins).
    void init_mel_filterbank() {
        constexpr int n_freqs = kNfft / 2 + 1; // 201
        mel_fb_.assign(static_cast<size_t>(kNumMelBins) * static_cast<size_t>(n_freqs), 0.0f);
        auto hz_to_mel = [](double hz) {
            constexpr double f_sp = 200.0 / 3.0;
            constexpr double min_log_hz = 1000.0;
            constexpr double min_log_mel = min_log_hz / f_sp;
            constexpr double logstep = 0.06875177742094912; // ln(6.4) / 27
            return (hz >= min_log_hz) ? (min_log_mel + std::log(hz / min_log_hz) / logstep) : (hz / f_sp);
        };
        auto mel_to_hz = [](double mel) {
            constexpr double f_sp = 200.0 / 3.0;
            constexpr double min_log_hz = 1000.0;
            constexpr double min_log_mel = min_log_hz / f_sp;
            constexpr double logstep = 0.06875177742094912;
            return (mel >= min_log_mel) ? (min_log_hz * std::exp(logstep * (mel - min_log_mel))) : (mel * f_sp);
        };
        const double m_min = hz_to_mel(0.0);
        const double m_max = hz_to_mel(kSampleRate / 2.0);
        std::array<double, kNumMelBins + 2> f_pts{};
        for (int i = 0; i < kNumMelBins + 2; ++i) {
            f_pts[static_cast<size_t>(i)] = mel_to_hz(m_min + (m_max - m_min) * i / (kNumMelBins + 1));
        }
        for (int b = 0; b < kNumMelBins; ++b) {
            const double f0 = f_pts[static_cast<size_t>(b)];
            const double f1 = f_pts[static_cast<size_t>(b + 1)];
            const double f2 = f_pts[static_cast<size_t>(b + 2)];
            const double enorm = 2.0 / std::max(1e-12, f2 - f0);
            for (int k = 0; k < n_freqs; ++k) {
                const double fk = (static_cast<double>(k) * kSampleRate) / kNfft;
                double w = 0.0;
                if (fk >= f0 && fk <= f1) {
                    w = (fk - f0) / std::max(1e-12, f1 - f0);
                } else if (fk > f1 && fk <= f2) {
                    w = (f2 - fk) / std::max(1e-12, f2 - f1);
                }
                mel_fb_[static_cast<size_t>(b) * static_cast<size_t>(n_freqs) + static_cast<size_t>(k)] =
                    static_cast<float>(w * enorm);
            }
        }
    }

    std::vector<float> compute_log_mel(const std::vector<float>& pcm, int num_frames, bool dynamic_clip) const {
        constexpr int n_freqs = kNfft / 2 + 1;
        constexpr int pad = kNfft / 2;
        constexpr double kTwoPi = 6.283185307179586476925286766559;

        const int n_pcm = static_cast<int>(pcm.size());
        auto sample_reflect = [&](int idx) -> float {
            if (n_pcm <= 1) return n_pcm == 1 ? pcm[0] : 0.0f;
            while (idx < 0 || idx >= n_pcm) {
                if (idx < 0) idx = -idx;
                if (idx >= n_pcm) idx = 2 * n_pcm - 2 - idx;
            }
            return pcm[static_cast<size_t>(idx)];
        };

        std::vector<float> log_mel(static_cast<size_t>(kNumMelBins) * static_cast<size_t>(num_frames), -10.0f);
        std::array<float, n_freqs> power{};
        std::array<float, kNfft> frame{};
        float max_val = -1e30f;

        // Exact 400-point (16 x 25) Cooley-Tukey FFT over 201 positive frequencies.
        // Matches naive 400-point DFT to <1e-12 while cutting block-29 compute ~10x.
        std::array<double, 16> c16{}, s16{};
        for (int k = 0; k < 16; ++k) {
            const double a = kTwoPi * static_cast<double>(k) / 16.0;
            c16[static_cast<size_t>(k)] = std::cos(a);
            s16[static_cast<size_t>(k)] = std::sin(a);
        }
        std::array<double, 25> c25{}, s25{};
        for (int k = 0; k < 25; ++k) {
            const double a = kTwoPi * static_cast<double>(k) / 25.0;
            c25[static_cast<size_t>(k)] = std::cos(a);
            s25[static_cast<size_t>(k)] = std::sin(a);
        }
        std::array<double, kNfft> c400{}, s400{};
        for (int k = 0; k < kNfft; ++k) {
            const double a = kTwoPi * static_cast<double>(k) / static_cast<double>(kNfft);
            c400[static_cast<size_t>(k)] = std::cos(a);
            s400[static_cast<size_t>(k)] = std::sin(a);
        }
        std::array<double, kNfft> tmp_re{}, tmp_im{};

        for (int t = 0; t < num_frames; ++t) {
            const int center = t * kHop;
            for (int n = 0; n < kNfft; ++n) {
                frame[static_cast<size_t>(n)] = sample_reflect(center - pad + n) * hann_[static_cast<size_t>(n)];
            }
            // Stage 1: 16 DFTs of length 25 (stride 16) with twiddle factor W_400^(n1 * k2).
            for (int n1 = 0; n1 < 16; ++n1) {
                for (int k2 = 0; k2 < 25; ++k2) {
                    double re = 0.0, im = 0.0;
                    for (int n2 = 0; n2 < 25; ++n2) {
                        const double x = static_cast<double>(frame[static_cast<size_t>(n1 + 16 * n2)]);
                        const int idx = (n2 * k2) % 25;
                        re += x * c25[static_cast<size_t>(idx)];
                        im -= x * s25[static_cast<size_t>(idx)];
                    }
                    const int tw = (n1 * k2) % kNfft;
                    const double cr = c400[static_cast<size_t>(tw)];
                    const double sr = s400[static_cast<size_t>(tw)];
                    tmp_re[static_cast<size_t>(k2 * 16 + n1)] = re * cr + im * sr;
                    tmp_im[static_cast<size_t>(k2 * 16 + n1)] = im * cr - re * sr;
                }
            }
            // Stage 2: 25 DFTs of length 16 to produce X[k = k2 + 25*k1] for k in [0, 200].
            for (int k = 0; k < n_freqs; ++k) {
                const int k2 = k % 25;
                const int k1 = k / 25;
                double re = 0.0, im = 0.0;
                const double* tr = tmp_re.data() + static_cast<size_t>(k2 * 16);
                const double* ti = tmp_im.data() + static_cast<size_t>(k2 * 16);
                for (int n1 = 0; n1 < 16; ++n1) {
                    const int idx = (n1 * k1) & 15;
                    const double cr = c16[static_cast<size_t>(idx)];
                    const double sr = s16[static_cast<size_t>(idx)];
                    re += tr[n1] * cr + ti[n1] * sr;
                    im += ti[n1] * cr - tr[n1] * sr;
                }
                power[static_cast<size_t>(k)] = static_cast<float>(re * re + im * im);
            }
            for (int b = 0; b < kNumMelBins; ++b) {
                const float* fb = mel_fb_.data() + static_cast<size_t>(b) * static_cast<size_t>(n_freqs);
                float acc = 0.0f;
                for (int k = 0; k < n_freqs; ++k) acc += fb[k] * power[static_cast<size_t>(k)];
                const float lv = std::log10(std::max(acc, 1e-10f));
                log_mel[static_cast<size_t>(b) * static_cast<size_t>(num_frames) + static_cast<size_t>(t)] = lv;
                if (lv > max_val) max_val = lv;
            }
        }

        const float floor_val = dynamic_clip ? (max_val - 8.0f) : -10.0f;
        for (float& v : log_mel) {
            v = (std::max(v, floor_val) + 4.0f) * 0.25f;
        }
        return log_mel;
    }
};

// Pure-CPU Whisper streaming chunk geometry & KV-reset planner shared by MiniCPMO55AudioEncoder and CPU tests.
// Matches OpenBMB modeling_minicpmo.py:
//   1. Pre-trim Conv2 length = ceil(mel_frames / 2) governs the 1500-pos reset threshold.
//   2. Post-Conv2 trim removes left_trim_cnn + right_trim_cnn redundant CNN boundary frames.
//   3. Positional embeddings & Whisper KV cache advance by valid_cnn_frames (50 per 1s block).
//   4. AvgPool1d(pool_step, stride=pool_step) uses floor division -> 10 LLM rows per 1s block.
struct MiniCPMO55WhisperChunkPlan {
    int pre_trim_cnn = 0;
    int left_trim_cnn = 0;
    int right_trim_cnn = 0;
    int valid_cnn_frames = 0;
    bool whisper_cache_reset = false;
    int kv_start = 0;
    int kv_total = 0;
    int num_audio_tokens = 0;
};

inline MiniCPMO55WhisperChunkPlan plan_minicpmo55_whisper_chunk(
    int cached_pos,
    int mel_frames,
    int left_trim_cnn = 0,
    int right_trim_cnn = 0,
    bool reset_before = false,
    int max_source_positions = MiniCPMO55RollingMel::kMaxWhisperPos,
    int pool_step = 5) {
    if (mel_frames < 0 || left_trim_cnn < 0 || right_trim_cnn < 0 || max_source_positions <= 0 || pool_step <= 0) {
        throw std::invalid_argument("plan_minicpmo55_whisper_chunk: invalid parameters");
    }
    MiniCPMO55WhisperChunkPlan p;
    p.left_trim_cnn = left_trim_cnn;
    p.right_trim_cnn = right_trim_cnn;
    if (mel_frames == 0) {
        p.whisper_cache_reset = reset_before;
        p.kv_start = reset_before ? 0 : cached_pos;
        p.kv_total = p.kv_start;
        return p;
    }
    p.pre_trim_cnn = (mel_frames + 1) / 2;
    if (p.pre_trim_cnn > max_source_positions) {
        throw std::runtime_error("MiniCPMO55AudioEncoder: chunk exceeds max_source_positions=" +
                                 std::to_string(max_source_positions));
    }
    p.whisper_cache_reset = reset_before || (cached_pos + p.pre_trim_cnn >= max_source_positions);
    p.kv_start = p.whisper_cache_reset ? 0 : cached_pos;
    p.valid_cnn_frames = std::max(0, p.pre_trim_cnn - left_trim_cnn - right_trim_cnn);
    p.kv_total = p.kv_start + p.valid_cnn_frames;
    p.num_audio_tokens = p.valid_cnn_frames / pool_step;
    return p;
}

} // namespace xe2
