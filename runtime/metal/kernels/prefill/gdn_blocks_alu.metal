// The GDN prefill scan over blocks of SPLASH_GDN_BLOCK_ROWS rows
// (metal/abi/GDN.h) on GPUs without neural accelerators: the products of
// gdn_blocks.metal as fp32 simdgroup_matrix products, whose operands need no
// parts. The scan by tokens passes four times over the state a row; the
// products pass three times, and never wait for a row's reduction. A key
// head's keys and queries stay in rows, as that scan reads them.
#pragma clang fp reassociate(off)
#include "metal/kernels/common/gdn_solve.h"
#include "metal/kernels/common/sgmatrix.h"

// The row of `token` of a block whose first is `first`, the chunk's last row
// for a token past it: its coefficients are zero, and any finite row does.
inline ulong gdn_block_token(uint first, uint token, uint tokens) { return min(first + token, tokens - 1); }

// Solves every block of the chunk for the scan, a key head's block a
// threadgroup and a value head of it a simdgroup: the first multiplies the
// block's keys by its keys and the second its queries, and each then solves
// its head's.
template <uint KeyHeads, uint ValueHeads>
inline void gdn_solve_blocks_alu(device const bfloat *q, device const bfloat *k, device const float *decay,
                                 device const bfloat *beta, device GDNBlockSolutionAlu *solutions, uint tokens,
                                 threadgroup float4 (&products)[2][kGdnBlockRows][kGdnBlockRows / 4], uint2 group,
                                 uint simd_group, uint lane) {
  constexpr uint HeadDim = 128, HeadsPerKey = ValueHeads / KeyHeads;
  const uint first = group.y * kGdnBlockRows;
  static_assert(HeadsPerKey >= 2, "two simdgroups share a key head's products");
  if (simd_group < 2) {
    const sgmatrix::Lane at = sgmatrix::lane_map(lane);
    const auto row = [&](device const bfloat *rows, uint token) {
      return rows + (gdn_block_token(first, token, tokens) * KeyHeads + group.x) * HeadDim;
    };
    device const bfloat *lefts = simd_group ? q : k;
    device const bfloat *left_rows[2] = {row(lefts, at.fm) + at.fn, row(lefts, 8 + at.fm) + at.fn};
    device const bfloat *right_rows[4] = {row(k, at.fn) + at.fm, row(k, at.fn + 1) + at.fm, row(k, 8 + at.fn) + at.fm,
                                          row(k, 8 + at.fn + 1) + at.fm};
    // sums[n]: tokens 8 (n / 2) on of the simdgroup's rows by tokens 8 (n % 2) on of the keys.
    float2 sums[4] = {};
#pragma clang loop unroll(full)
    for (uint column = 0; column < HeadDim; column += 8) {
      float2 left[2], right[2];
#pragma clang loop unroll(full)
      for (uint i = 0; i < 2; ++i) {
        left[i] = float2(*reinterpret_cast<device const bfloat2 *>(left_rows[i] + column));
        right[i] = float2(float(right_rows[2 * i][column]), float(right_rows[2 * i + 1][column]));
      }
#pragma clang loop unroll(full)
      for (uint n = 0; n < 4; ++n) sgmatrix::mma_acc<float>(sums[n], left[n / 2], right[n % 2]);
    }
#pragma clang loop unroll(full)
    for (uint n = 0; n < 4; ++n)
      *reinterpret_cast<threadgroup float2 *>(
          reinterpret_cast<threadgroup float *>(products[simd_group][8 * (n / 2) + at.fm]) + 8 * (n % 2) + at.fn) =
          sums[n];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane >= kGdnBlockRows) return;
  const uint head = group.x * HeadsPerKey + simd_group, gate = first * ValueHeads + head;
  device GDNBlockSolutionAlu &solution = solutions[group.y * ValueHeads + head];
  float updates[kGdnBlockRows], outputs[kGdnBlockRows];
  gdn_solve_columns(products, decay + gate, beta + gate, ValueHeads, min(kGdnBlockRows, tokens - first), solution, lane,
                    updates, outputs);
#pragma clang loop unroll(full)
  for (uint row = 0; row < kGdnBlockRows; ++row) {
    solution.rows[row][lane] = updates[row];
    solution.rows[kGdnBlockRows + row][lane] = outputs[row];
  }
}
// Each head layout's solve (SPLASH_GDN_HEAD_LAYOUTS).
#define GDN_SOLVE_ENTRY(Suffix, KeyHeads, ValueHeads)                                                              \
  kernel void prefill_gdn_solve_alu##Suffix(                                                                       \
      device const bfloat *q [[buffer(0)]], device const bfloat *k [[buffer(1)]],                                  \
      device const float *decay [[buffer(2)]], device const bfloat *beta [[buffer(3)]],                            \
      device GDNBlockSolutionAlu *solutions [[buffer(4)]], constant GDNPrefillParams &params [[buffer(5)]],        \
      uint2 group [[threadgroup_position_in_grid]], uint simd_group [[simdgroup_index_in_threadgroup]],            \
      uint lane [[thread_index_in_simdgroup]]) {                                                                   \
    threadgroup float4 products[2][kGdnBlockRows][kGdnBlockRows / 4];                                              \
    gdn_solve_blocks_alu<KeyHeads, ValueHeads>(q, k, decay, beta, solutions, params.tokens, products, group,       \
                                               simd_group, lane);                                                  \
  }
SPLASH_GDN_HEAD_LAYOUTS(GDN_SOLVE_ENTRY)
#undef GDN_SOLVE_ENTRY

// The keys, then the queries, of a block of a key head, in the order a scan's lane reads them: 16 bytes a lane and
// step of eight columns, holding column 8 step + fm of tokens 8n + fn and the next, n < 2 of the keys, then of the
// queries. Eight loads of 2 bytes a step cost the scan more than one of 16.
constexpr constant uint kGdnStageThreads = 32 * SPLASH_GDN_BLOCK_SCAN_ALU_SIMDGROUPS;
using GdnBlockStage = bfloat[2 * kGdnBlockRows * 128];

// The lane that holds M[fm][fn], fn even (the inverse of sgmatrix::lane_map).
inline uint gdn_lane_of(uint fm, uint fn) { return (fm & 4) << 2 | (fn & 4) << 1 | (fm & 3) << 1 | (fn & 2) >> 1; }

// A threadgroup's threads load the block from `first` on, 8 values of a row at a time, and store each where the scan
// reads it.
template <uint KeyHeads>
inline void gdn_load_block(device const bfloat *q, device const bfloat *k, threadgroup GdnBlockStage &stage, uint first,
                           uint tokens, uint key_head, uint thread_index) {
  constexpr uint HeadDim = 128, Half = kGdnBlockRows * HeadDim;
  static_assert(2 * Half % (8 * kGdnStageThreads) == 0, "every thread loads as many values");
#pragma clang loop unroll(full)
  for (uint at = 8 * thread_index; at < 2 * Half; at += 8 * kGdnStageThreads) {
    const ulong row = gdn_block_token(first, at % Half / HeadDim, tokens) * KeyHeads + key_head;
    device const ushort4 *from = reinterpret_cast<device const ushort4 *>((at < Half ? k : q) + row * HeadDim +
                                                                         at % HeadDim);
    const ushort4 low = from[0], high = from[1];
    threadgroup ushort *to = reinterpret_cast<threadgroup ushort *>(stage);
    // Token r, columns from c on: fn = r % 8 & ~1, i = r % 2, n = r / 8 (the queries' rows follow the keys').
    const uint r = at / HeadDim, c = at % HeadDim;
#pragma clang loop unroll(full)
    for (uint fm = 0; fm < 8; ++fm)
      to[32 * 8 * (c / 8) + 8 * gdn_lane_of(fm, r & 6) + 2 * (r / 8) + (r & 1)] = fm < 4 ? low[fm] : high[fm - 4];
  }
}

// One simdgroup carries SPLASH_GDN_BLOCK_SCAN_ALU_STATE_ROWS rows of a value
// head's 128 x 128 state through the chunk in its registers, a block at a
// time. The simdgroups of a threadgroup read a block's keys and queries, which
// they share, from its memory, and load the next block there beside the one
// they compute, so that they meet once a block. A lane holds row fm, columns
// fn and fn + 1 of each 8 x 8 block of the state and of every product
// (sgmatrix::lane_map), so each product's sums are the next one's operand.
// `solutions` is the head's first block's.
template <uint KeyHeads, uint ValueHeads, class State>
inline void gdn_scan_blocks_alu(device const bfloat *q, device const bfloat *k, device const bfloat *v,
                                device const GDNBlockSolutionAlu *solutions, device const State *state_in,
                                device State *state_out, device bfloat *output, uint tokens, uint value_head,
                                uint first_row, threadgroup GdnBlockStage (&stages)[2], uint thread_index,
                                uint lane) {
  constexpr uint HeadDim = 128, ValueWidth = ValueHeads * HeadDim, Steps = HeadDim / 8;
  static_assert(SPLASH_GDN_BLOCK_SCAN_ALU_STATE_ROWS == 8, "a simdgroup's state rows are an 8 x 8 matrix's rows");
  const sgmatrix::Lane at = sgmatrix::lane_map(lane);
  const uint key_head = value_head / (ValueHeads / KeyHeads);
  const uint value_column = value_head * HeadDim + first_row + at.fm;
  const ulong cell = ulong(value_column) * HeadDim + at.fn;
  float2 state[Steps];
#pragma clang loop unroll(full)
  for (uint step = 0; step < Steps; ++step)
    state[step] = float2(*reinterpret_cast<device const vec<State, 2> *>(state_in + cell + 8 * step));
  float carry = 0.0f;
  gdn_load_block<KeyHeads>(q, k, stages[0], 0, tokens, key_head, thread_index);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint current = 0;
  for (uint first = 0; first < tokens; first += kGdnBlockRows, solutions += ValueHeads, current ^= 1) {
    if (first + kGdnBlockRows < tokens)
      gdn_load_block<KeyHeads>(q, k, stages[current ^ 1], first + kGdnBlockRows, tokens, key_head, thread_index);
    threadgroup const uint4 *block = reinterpret_cast<threadgroup const uint4 *>(stages[current]);
    // [M | O] = S [K Q]': sums[n] tokens 8 (n % 2) on of M (n < 2) or O.
    float2 sums[4] = {};
    // The next step's load begins before this step's products.
    uint4 ahead = block[lane];
#pragma clang loop unroll(full)
    for (uint step = 0; step < Steps; ++step) {
      const uint4 pairs = ahead;
      if (step + 1 < Steps) ahead = block[32 * step + 32 + lane];
#pragma clang loop unroll(full)
      for (uint n = 0; n < 4; ++n) sgmatrix::mma_acc<float>(sums[n], state[step], float2(as_type<bfloat2>(pairs[n])));
    }
    // R = V - A M, then U = R C' and O1 = A O + R Y', whose blocks above the
    // diagonal are zeros.
    float2 residual[2], updates[2] = {}, outputs[2];
#pragma clang loop unroll(full)
    for (uint n = 0; n < 2; ++n) {
      const float2 decay = *reinterpret_cast<device const float2 *>(solutions->decay + 8 * n + at.fn);
      const auto value = [&](uint i) {
        return float(v[gdn_block_token(first, 8 * n + at.fn + i, tokens) * ValueWidth + value_column]);
      };
      residual[n] = fma(-decay, sums[n], float2(value(0), value(1)));
      outputs[n] = decay * sums[2 + n];
    }
#pragma clang loop unroll(full)
    for (uint n = 0; n < 2; ++n)
#pragma clang loop unroll(full)
      for (uint m = 0; m <= n; ++m) {
        const auto coefficients = [&](uint from) {
          return float2(solutions->rows[from + 8 * n + at.fn][8 * m + at.fm],
                        solutions->rows[from + 8 * n + at.fn + 1][8 * m + at.fm]);
        };
        sgmatrix::mma_acc<float>(updates[n], residual[m], coefficients(0));
        sgmatrix::mma_acc<float>(outputs[n], residual[m], coefficients(kGdnBlockRows));
      }
#pragma clang loop unroll(full)
    for (uint token = 0; token < 4; ++token) {
      const uint row = first + 8 * (token / 2) + at.fn + token % 2;
      if (row < tokens) output[ulong(row) * ValueWidth + value_column] = bfloat(outputs[token / 2][token % 2]);
    }
    // S = A S + U K, A with what it rounds off (GDNBlockSolution). The
    // updates are summed first, so that the state rounds once a block.
    const GdnBlockDecay block_decay = gdn_block_decay(*solutions, carry);
    const float decayed = block_decay.decay;
    carry = block_decay.carry;
    // Tokens fm and 8 + fm of the keys, columns fn and fn + 1: in the scan's order, those of two lanes two apart.
    const uint left_lane = gdn_lane_of(at.fn, at.fm & 6), odd = at.fm & 1;
#pragma clang loop unroll(full)
    for (uint step = 0; step < Steps; ++step) {
      const auto tokens = [&](uint of) {
        const bfloat4 pairs = *reinterpret_cast<threadgroup const bfloat4 *>(block + 32 * step + of);
        return float2(odd ? pairs.yw : pairs.xz);
      };
      const float2 left = tokens(left_lane), right = tokens(left_lane + 2);
      float2 sum = 0.0f;
      sgmatrix::mma_acc<float>(sum, updates[0], float2(left.x, right.x));
      sgmatrix::mma_acc<float>(sum, updates[1], float2(left.y, right.y));
      state[step] = fma(state[step], decayed, sum);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#pragma clang loop unroll(full)
  for (uint step = 0; step < Steps; ++step)
    *reinterpret_cast<device vec<State, 2> *>(state_out + cell + 8 * step) = vec<State, 2>(state[step]);
}
// Grid: the value heads' groups of SPLASH_GDN_BLOCK_SCAN_ALU_STATE_ROWS rows,
// SPLASH_GDN_BLOCK_SCAN_ALU_SIMDGROUPS of one head a threadgroup.
#define GDN_SCAN_BLOCKS_KERNEL(Name, KeyHeads, ValueHeads, State)                                                  \
  [[max_total_threads_per_threadgroup(kGdnStageThreads)]] kernel void Name(                                        \
      device const bfloat *q [[buffer(0)]], device const bfloat *k [[buffer(1)]],                                  \
      device const bfloat *v [[buffer(2)]], device const GDNBlockSolutionAlu *solutions [[buffer(3)]],             \
      device const State *state_in [[buffer(4)]], device State *state_out [[buffer(5)]],                           \
      device bfloat *output [[buffer(6)]], constant GDNPrefillParams &params [[buffer(7)]],                        \
      uint group [[threadgroup_position_in_grid]], uint simd_group [[simdgroup_index_in_threadgroup]],             \
      uint lane [[thread_index_in_simdgroup]]) {                                                                   \
    constexpr uint Rows = SPLASH_GDN_BLOCK_SCAN_ALU_STATE_ROWS, HeadGroups = 128 / Rows;                           \
    static_assert(HeadGroups % SPLASH_GDN_BLOCK_SCAN_ALU_SIMDGROUPS == 0, "a threadgroup's rows are one head's");  \
    alignas(16) threadgroup GdnBlockStage stages[2];                                                               \
    const uint index = group * SPLASH_GDN_BLOCK_SCAN_ALU_SIMDGROUPS + simd_group, value_head = index / HeadGroups; \
    gdn_scan_blocks_alu<KeyHeads, ValueHeads, State>(q, k, v, solutions + value_head, state_in, state_out, output, \
                                                     params.tokens, value_head, index % HeadGroups * Rows, stages, \
                                                     32 * simd_group + lane, lane);                                \
  }
// Each head layout's scan (SPLASH_GDN_HEAD_LAYOUTS) over an fp32 state and,
// as ..._bf16_state, a bf16 one.
#define GDN_SCAN_BLOCKS_ENTRY(Suffix, KeyHeads, ValueHeads)                                                        \
  GDN_SCAN_BLOCKS_KERNEL(prefill_gdn_scan_blocks_alu##Suffix, KeyHeads, ValueHeads, float)                         \
  GDN_SCAN_BLOCKS_KERNEL(prefill_gdn_scan_blocks_alu##Suffix##_bf16_state, KeyHeads, ValueHeads, bfloat)
SPLASH_GDN_HEAD_LAYOUTS(GDN_SCAN_BLOCKS_ENTRY)
#undef GDN_SCAN_BLOCKS_ENTRY
#undef GDN_SCAN_BLOCKS_KERNEL
