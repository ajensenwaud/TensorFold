
// Hy4-flash's routed EXL3 experts, each decoded once for up to four slots that picked it (after exl3_fast_common.metal).
struct Hy4ShareJob { uint slots[4]; uint expert, count; };
struct Hy4SharePlan { uint slots, experts, inner_blocks, width_blocks; };
struct Hy4ShareShape { uint k, n; };

// A window's picks into jobs, a thread a slot, and the two launches they need: [32-column blocks, jobs, 1] for gate and
// up, then for down. Every fourth slot of an expert, from its first, decodes for itself and the next three.
[[kernel, max_total_threads_per_threadgroup(384)]] void tf_hy4_expert_jobs(
    const device uint *picks [[buffer(0)]],
    device uint *jobs [[buffer(1)]],
    device uint *launches [[buffer(2)]],
    constant Hy4SharePlan &a [[buffer(3)]],
    uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint ids[384];
  threadgroup uint leads[12];
  const uint n = min(a.slots, 384u);
  const uint id = t < n ? picks[t] : 0xffffffffu;
  ids[t] = id;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint before = 0u, count = 1u;
  uint next[3] = {0u, 0u, 0u};
  for (uint j = 0u; j < n; ++j) {
    if (ids[j] != id) continue;
    if (j < t) before += 1u;
    if (j > t && count < 4u) { next[count - 1u] = j; count += 1u; }
  }
  const uint leader = id < a.experts && (before & 3u) == 0u ? 1u : 0u;
  const uint mine = simd_sum(leader);
  if (lane == 0u) leads[sg] = mine;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint at = simd_prefix_exclusive_sum(leader), total = 0u;
  for (uint j = 0u; j < 12u; ++j) {
    const uint v = leads[j];
    if (j < sg) at += v;
    total += v;
  }
  if (leader != 0u) {
    device uint *job = jobs + at * 6u;
    job[0] = t;
    job[1] = next[0];
    job[2] = next[1];
    job[3] = next[2];
    job[4] = id;
    job[5] = count;
  }
  if (t == 0u) {
    launches[0] = a.inner_blocks;
    launches[1] = total;
    launches[2] = 1u;
    launches[3] = a.width_blocks;
    launches[4] = total;
    launches[5] = 1u;
  }
}

// C 16-column tiles of an expert, from the block's `first`, against R slots' rotated inputs. Each slot keeps the chains
// and the reduction of tf_exl3_fast_routed_narrow32, so its bits do not depend on who shares.
template <uint H, uint R, uint C>
inline void hy4_share_tiles(const device half *x, const device uchar *base, ulong ks, ulong ns, uint k_dim,
                            const thread uint (&slots)[4], uint first, uint b0, uint b1, uint lane, uint sg, threadgroup float *parts) {
  const TfFastWalk walk = tf_fast_walk_init<H>(lane);
  const device uchar *tile = base + ulong(b0) * ks + first * ns;
  const device half *xs = x + (b0 << 4u) + 2u * (lane & 3u);
  uint off[R];
  float acc[C][R][8];
  TF_FAST_UNROLL for (uint r = 0u; r < R; ++r) off[r] = slots[r] * k_dim;
  TF_FAST_UNROLL for (uint c = 0u; c < C; ++c) TF_FAST_UNROLL for (uint r = 0u; r < R; ++r) TF_FAST_UNROLL for (uint j = 0u; j < 8u; ++j) acc[c][r][j] = 0.0f;
#define HY4_SHARE_BLOCK { \
    half2 xa[R], xb[R]; \
    TF_FAST_UNROLL for (uint r = 0u; r < R; ++r) { \
      xa[r] = *(const device half2 *)(xs + off[r]); \
      xb[r] = *(const device half2 *)(xs + off[r] + 8u); \
    } \
    uint w[C][3]; \
    TF_FAST_UNROLL for (uint c = 0u; c < C; ++c) tf_fast_load_words<true, true>(tile + c * ns, walk, w[c][0], w[c][1], w[c][2]); \
    tile += ks; xs += 16u; \
    TF_FAST_UNROLL for (uint c = 0u; c < C; ++c) { \
      uint c0, c1; \
      tf_fast_funnel<H>(w[c][0], w[c][1], w[c][2], walk, c0, c1); \
      tf_fast_accum_scalar8_multi<H, R>(c0, c1, xa, xb, acc[c]); \
    } }
  uint b = b0;
  for (; b + 1u < b1; b += 2u) { HY4_SHARE_BLOCK HY4_SHARE_BLOCK }
  if (b < b1) { HY4_SHARE_BLOCK }
#undef HY4_SHARE_BLOCK
  TF_FAST_UNROLL for (uint r = 0u; r < R; ++r) TF_FAST_UNROLL for (uint c = 0u; c < C; ++c) {
    const thread float (&a)[8] = acc[c][r];
    float s0 = (a[0] + a[1]) + (a[2] + a[3]);
    float s1 = (a[4] + a[5]) + (a[6] + a[7]);
    s0 += simd_shuffle_xor(s0, ushort(1)); s0 += simd_shuffle_xor(s0, ushort(2));
    s1 += simd_shuffle_xor(s1, ushort(1)); s1 += simd_shuffle_xor(s1, ushort(2));
    if ((lane & 3u) != 0u) continue;
    const uint at = (r * 8u + sg) * 32u + (first + c) * 16u + (lane >> 2u);
    parts[at] = s0;
    parts[at + 8u] = s1;
  }
}

// x [slots][k] rotated fp16 into sums [slots][n] fp32: experts of 3 or 4 bits in mul1, their trellises 4-byte aligned.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_hy4_expert_shared(
    const device half *x [[buffer(0)]],
    const device TfExl3FastExpert *experts [[buffer(1)]],
    const device Hy4ShareJob *jobs [[buffer(2)]],
    device float *sums [[buffer(3)]],
    constant Hy4ShareShape &a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float parts[4 * 8 * 32];
  const Hy4ShareJob job = jobs[tg.y];
  const TfExl3FastExpert w = experts[job.expert];
  const uint blocks = a.k >> 4u, b0 = (blocks * sg) / 8u, b1 = (blocks * (sg + 1u)) / 8u;
  const device uchar *base = w.trellis + ulong(tg.x * 2u) * w.tile_n_stride;
  // three or four slots' chains fill the registers with one tile's columns
#define HY4_SHARE(H, R, C, FIRST) hy4_share_tiles<H, R, C>(x, base, w.tile_k_stride, w.tile_n_stride, a.k, job.slots, FIRST, b0, b1, lane, sg, parts)
#define HY4_SHARE_WIDTH(H) switch (job.count) { \
    case 1u: HY4_SHARE(H, 1, 2, 0u); break; \
    case 2u: HY4_SHARE(H, 2, 2, 0u); break; \
    case 3u: HY4_SHARE(H, 3, 1, 0u); HY4_SHARE(H, 3, 1, 1u); break; \
    default: HY4_SHARE(H, 4, 1, 0u); HY4_SHARE(H, 4, 1, 1u); break; }
  if (w.halves == 6u) { HY4_SHARE_WIDTH(6) } else { HY4_SHARE_WIDTH(8) }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg >= job.count) return;
  float s = 0.0f;
  for (uint i = 0u; i < 8u; ++i) s += parts[(sg * 8u + i) * 32u + lane];
  sums[ulong(job.slots[sg]) * a.n + tg.x * 32u + lane] = s;
}
