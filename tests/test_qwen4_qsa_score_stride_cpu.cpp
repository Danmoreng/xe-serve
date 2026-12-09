// c++ -std=c++20 -Isrc tests/test_qwen4_qsa_score_stride_cpu.cpp -o /tmp/qsa-score-test && /tmp/qsa-score-test
#include "qwen4_qsa_score_stride.hpp"

using xe2::qwen4_qsa_score_stride;

constexpr int max_seq = 1048576;
constexpr int ratio = 4;
constexpr int record_end = 2559;
constexpr int replay_end = 3071;

// Two full 512-token chunks in bucket 2 have identical command-list keys,
// but need different widths when recorded independently.
static_assert(qwen4_qsa_score_stride(2, max_seq, ratio, record_end) == 640);
static_assert(qwen4_qsa_score_stride(2, max_seq, ratio, replay_end) == 768);
static_assert(qwen4_qsa_score_stride(2, max_seq, ratio, record_end) < (replay_end + 1) / ratio);
static_assert(qwen4_qsa_score_stride(2, max_seq, ratio) == 2048);
static_assert(qwen4_qsa_score_stride(2, max_seq, ratio) >= (replay_end + 1) / ratio);

// Check coverage up to each sparse bucket's last position and max-seq capping.
static_assert(qwen4_qsa_score_stride(2, max_seq, ratio) == 8192 / ratio);
static_assert(qwen4_qsa_score_stride(3, max_seq, ratio) == 32768 / ratio);
static_assert(qwen4_qsa_score_stride(4, max_seq, ratio) == 65536 / ratio);
static_assert(qwen4_qsa_score_stride(5, max_seq, ratio) == max_seq / ratio);
static_assert(qwen4_qsa_score_stride(5, 800001, ratio) == 200001);
static_assert(qwen4_qsa_score_stride(5, 800005, ratio, 800004) == 200002);

// Full 2K chunks in the final bucket also share a key across long prompts.
constexpr int first_long_chunk_end = 65536 + 2048 - 1;
constexpr int long_prompt_tail = (799101 / 2048) * 2048 - 1;
static_assert(qwen4_qsa_score_stride(5, max_seq, ratio, first_long_chunk_end) == 16896);
static_assert(qwen4_qsa_score_stride(5, max_seq, ratio, first_long_chunk_end) < (long_prompt_tail + 1) / ratio);
static_assert(qwen4_qsa_score_stride(5, max_seq, ratio) >= (long_prompt_tail + 1) / ratio);

// --max-seq above one million tokens: the deepest bucket must still cover every compressed row, and the
// bucket-stable width must never be narrower than the position-exact width of the same graph.
static_assert(qwen4_qsa_score_stride(5, 2097152, ratio) == 2097152 / ratio);
static_assert(qwen4_qsa_score_stride(5, 2097152, ratio) >= (2097152 - 1 + 1) / ratio);
static_assert(qwen4_qsa_score_stride(5, 1500000, ratio) >= qwen4_qsa_score_stride(5, 1500000, ratio, 1499999));
static_assert(qwen4_qsa_score_stride(5, 1500000, ratio, 1499999) == 375000); // clamped to the index size
// The exact width follows the compress ratio argument, not a hard-coded 4.
static_assert(qwen4_qsa_score_stride(5, max_seq, 8, 799999) == 100032); // 100000 rows, rounded up to 64

int main() {}
