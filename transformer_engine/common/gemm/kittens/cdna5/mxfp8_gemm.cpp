/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * License for AMD contributions = MIT. See LICENSE for more information
*************************************************************************/

// MXFP8 (block-scaled FP8) GEMM for gfx1250: TDM-filled LDS double buffer, scaled 16x16x128 WMMA.

#include "hip/hip_runtime.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>
#include "kittens.cuh"
#include "../kittens_common.h"
#include "gemm_common.cuh"

namespace te_kittens::cdna5::mxfp8 {

constexpr int BLOCK_K   = 256;
constexpr int K_STEP    = 128;
constexpr int K_STEPS   = BLOCK_K / K_STEP;
constexpr int STAGES    = 2;
constexpr int OP_LD     = BLOCK_K + 16;
constexpr int SC_K      = BLOCK_K / 32;

// LDS stage of a ROWS-wide operand: MN-major [BLOCK_K][ROWS + 16] or K-major [ROWS][OP_LD], whichever is larger.
constexpr int op_stage(int rows) { return BLOCK_K * (rows + 16); }
constexpr int sc_stage(int rows) { return SC_K * (rows + 32); }
constexpr int lds_bytes(int bm, int bn) { return STAGES * (op_stage(bm) + op_stage(bn) + sc_stage(bm) + sc_stage(bn)); }
// Tiles (4-wave kernels only): 256x256 runs w4 (every epilogue; the epilogue-fused GEMMs always run it), 256x128 /
// 128x128 run w4tm (DEFAULT / split-K partials). plan_tile picks the tile and split of DEFAULT GEMMs with a per-CU time
// model: a workgroup takes kb x max(tc, tb x act) + f us for kb = ceil(ceil(K / 256) / s) K blocks (tc = compute-bound
// time per block, tb = per-block time when every CU streams, scaled by act = workgroups resident per CU, f = fixed
// cost); full rounds then the last one; + MX_SA x s x M x N / CUs + MX_SB for split-K's partials and reduce; 256x256 +
// MX_SW0 + MX_SW1 x rows x K / 32 / 1e6 for the in-call swizzle of compact K-major scales. Constants fitted on measured
// tile x split sweeps.
struct MxTile {
    int bm;
    int bn;
    int max_split;
    double tc;
    double tb;
    double f;
};
constexpr MxTile MX_TILES[] = {{256, 256, 8, 1.627, 1.944, 5.47},
                               {256, 128, 4, 0.996, 1.840, 5.58},
                               {128, 128, 8, 0.904, 1.030, 5.00}};
constexpr double MX_SA  = 4.0e-4;
constexpr double MX_SB  = 4.00;
constexpr double MX_SW0 = 3.00;
constexpr double MX_SW1 = 7.00;


using kittens::v4u32;
using kittens::v8u32;

using FragT = kittens::rt_base<kittens::fp8e4m3, kittens::ducks::rt_layout::row, kittens::ducks::rt_shape::rt_16x128>;

// One 16x128 operand fragment: MN-major with 8 x ds_load_tr8_b64 (one per 16 K rows), else 4 x ds_load_b128.
template <bool MN, int LD>
__device__ __forceinline__ void load_frag(FragT &dst, uint32_t base, int frag, int ks) {
    if constexpr (MN) {
        kittens::load_lds_f8_tr<LD>(dst, base + ks * K_STEP * LD + frag * 16);
    } else {
        const uint32_t addr = base + frag * 16 * LD + ks * K_STEP;
        kittens::u32x4 *d   = reinterpret_cast<kittens::u32x4 *>(dst.data);
#pragma unroll
        for (int l = 0; l < 4; l++) {
            d[l] = *lds_ptr<kittens::u32x4>(addr + l * 32);
        }
    }
}

using kittens::mma_ABt_base_mx;  // SEL_*: lane half holding the e8m0 scales; REUSE_*: previous WMMA same A (B)
using kittens::sched::keep_live;  // empty register use: the next load cannot take these VGPRs (no wait on a WMMA)

// TDM load from prebuilt descriptor groups 1-3; count 0 is the NULL descriptor.
__device__ __forceinline__ void tdm_load(uint32_t count, uint32_t lds, uint64_t gaddr, const v8u32 &g1,
                                         const v4u32 &g2, const v4u32 &g3) {
    const v4u32 g0 = {count, lds, static_cast<uint32_t>(gaddr),
                      (static_cast<uint32_t>(gaddr >> 32) & 0x01FFFFFFu) | (2u << 30)};
    kittens::emit_tensor_load_to_lds(g0, g1, g2, g3);
}

// TDM descriptor groups 1-3 of one wave's part of an operand or scale tile: [0] head block, [1] full blocks.
struct TdmPart {
    v8u32 g1[2];
    v4u32 g2;
    v4u32 g3[2];
    uint32_t cnt[2];
    uint32_t lds;
    uint32_t stage;
    uint64_t src;
    uint64_t gaddr;
    uint64_t step;
};

template <bool TRANSA, bool TRANSB, int BM, int BN>
__device__ __forceinline__ TdmPart make_tdm_part(const uint8_t *A, const uint8_t *B, const uint8_t *scale_A,
                                                 const uint8_t *scale_B, int M, int N, int K, int m_tile, int n_tile,
                                                 int k0, int k_head, uint32_t lds0, bool is_b, bool scales,
                                                 int part, int nparts) {
    constexpr int OFF_B  = STAGES * op_stage(BM);
    constexpr int OFF_SA = OFF_B + STAGES * op_stage(BN);
    TdmPart t;
    const bool mn    = is_b ? TRANSB : !TRANSA;
    const bool perm  = mn && !scales;
    const int tile   = is_b ? n_tile : m_tile;
    const int t_rows = is_b ? BN : BM;
    const uint32_t dsize   = scales && !mn && K % 128 != 0 ? 0 : 2;
    const uint32_t rows    = is_b ? N : M;
    const int rem          = int(rows) - tile * t_rows;
    const uint32_t ld      = scales ? (K / 32 + 3) / 4 * 4 : K;
    const uint32_t k_bytes = scales ? SC_K : BLOCK_K;
    const uint32_t k_shift = (mn || scales ? 5 : 0) + (mn ? 0 : dsize);
    const int q_rows       = (mn ? (scales ? SC_K : BLOCK_K) : t_rows) / nparts;
    const int r0           = part * q_rows;
    const uint32_t lds_row = mn ? t_rows + (scales ? 32 : 16) : (scales ? SC_K : OP_LD);
    const uint64_t gl_row  = mn ? rows : ld;
    const uint32_t pad_int = __builtin_ctz(mn ? t_rows : BLOCK_K) - 3;
    t.step  = mn ? uint64_t(k_bytes) * rows : k_bytes;
    t.stage = scales ? sc_stage(t_rows) : op_stage(t_rows);
    t.lds   = lds0 + (scales ? OFF_SA + is_b * STAGES * sc_stage(BM) : is_b * OFF_B) + r0 * lds_row;
    const size_t k_off = scales ? k0 / 32 : k0;
    const uint8_t *src = (is_b ? (scales ? scale_B : B) : (scales ? scale_A : A)) +
                         (mn ? size_t(tile) * t_rows + k_off * rows : size_t(tile) * t_rows * ld + k_off) +
                         size_t(r0) * gl_row;
    t.src   = reinterpret_cast<uint64_t>(src);
    t.gaddr = t.src - t.step * (BLOCK_K - k_head) / BLOCK_K;
    const uint32_t flags = dsize << 16 | (scales && !mn ? 0 : 1u << 20 | pad_int << 22 | (scales ? 7u : 3u) << 25);
    const uint32_t tile0   = (mn ? t_rows : k_bytes) >> dsize;
    const uint32_t tile1   = mn ? (scales ? q_rows : 8) : q_rows;
    const uint32_t tile4   = perm ? q_rows / 32 : 0;
    const uint32_t dim23   = perm ? 2 : 0;
    const uint64_t stride0 = (mn ? rows : ld) >> dsize;
    const uint64_t stride1 = perm ? 4ull * rows : 0;
    const uint64_t stride2 = perm ? 2ull * rows : 0;
    const uint64_t stride3 = perm ? 8ull * rows : 0;
    t.g2 = {dim23, dim23, uint32_t(stride2), uint32_t(stride2 >> 32) | dim23 << 16};
#pragma unroll
    for (int full = 0; full < 2; full++) {
        const int kq      = (full ? BLOCK_K : k_head) >> k_shift;
        // Extent left from this part's origin along the split dimension (MN-major operand K: 32-row blocks).
        const int left    = mn ? kq - (scales ? r0 : r0 / 32) : rem - r0;
        const bool valid  = left > 0;
        const uint32_t lv = valid ? uint32_t(left) : 0u;
        const uint32_t dim0 = mn ? uint32_t(rem) / 4 : uint32_t(kq);
        const uint32_t dim1 = mn ? (scales ? lv : 8u) : lv;
        const uint32_t dim4 = perm ? lv : 0u;
        t.g1[full] = {flags,
                      dim0 << 16,
                      dim0 >> 16 | dim1 << 16,
                      dim1 >> 16 | tile0 << 16,
                      tile1 | dim23 << 16,
                      uint32_t(stride0),
                      uint32_t(stride0 >> 32) | uint32_t(stride1) << 16,
                      uint32_t(stride1 >> 16)};
        t.g3[full]  = {uint32_t(stride3), uint32_t(stride3 >> 32) | dim4 << 16, dim4 >> 16 | tile4 << 16, 0};
        t.cnt[full] = valid ? 1u : 0u;
    }
    return t;
}

// Logical K block blk >= 1 into stage st; !pred is the NULL descriptor (moves nothing).
__device__ __forceinline__ void tdm_block(const TdmPart &op, const TdmPart &sc, int blk, int st, bool pred, int su,
                                          int k_iters) {
    const uint64_t pb = pred ? uint64_t(stagger_k(blk, su, k_iters)) : 0;
    tdm_load(pred ? op.cnt[1] : 0u, op.lds + st * op.stage, op.gaddr + pb * op.step, op.g1[1], op.g2, op.g3[1]);
    tdm_load(pred ? sc.cnt[1] : 0u, sc.lds + st * sc.stage, sc.gaddr + pb * sc.step, sc.g1[1], sc.g2, sc.g3[1]);
}

// Scales of one stage. K-major ones are plain loads, so the compiler may pair them into ds_load_2addr_b64.
template <bool TRANSA, bool TRANSB, int NA, int NB>
__device__ __forceinline__ void load_scales(kittens::i32x2 (&sca)[NA], kittens::i32x2 (&scb)[NB], uint32_t sa,
                                            uint32_t sb) {
#pragma unroll
    for (int p = 0; p < NA; p++) {
        sca[p] = TRANSA ? *lds_ptr<kittens::i32x2>(sa + p * 32 * SC_K) : kittens::load_lds_scale_tr(sa + p * 32);
    }
#pragma unroll
    for (int p = 0; p < NB; p++) {
        scb[p] = TRANSB ? kittens::load_lds_scale_tr(sb + p * 32) : *lds_ptr<kittens::i32x2>(sb + p * 32 * SC_K);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// w4tm: 4-wave MXFP8 kernels for the tiles below 256x256 (256x128, 128x128), TN / NN / NT, compact (rowwise K-major /
// columnwise MN-major) scales as given. 2 x 2 waves of (16 FM) x (16 FN), a BM x BN LDS layout and TDM parts (wave w
// moves part w >> 1 of 2 of operand
// w & 1 and of its scale tile; head block: whole tiles on waves 0-3), the w4t pipeline (2 stages, P1: wait_ds +
// barrier + issue block it + 2 into the freed stage; P2: wait_tdm<2> + barrier, then the next block's scales and
// next-stage fragments), fragment ring of R = 2 K steps (128-K fp8 fragments), compile-time EDF load schedule
// (w4tm::Sched; MXFP8 WMMAs take 16 cycles: RAW >= D = 8 WMMAs, no load in the first FIRST = 4 of a block, WAR across
// the block boundary checked). Scales: both K steps of a block per lane row in one i32x2, double-buffered by block
// parity in registers.
namespace w4tm {

constexpr int THREADS = 128;

enum Kind { NONE, A_CUR, B_CUR, A_NXT, B_NXT };
struct Ev {
    int kind;
    int ks;
    int idx;
};

template <int FM, int FN, int KB, int R, int FIRST, int D, int GUARD>
struct Sched {
    static constexpr int KS   = KB / K_STEP;
    static constexpr int W    = FM * FN;
    static constexpr int MMAS = KS * W;
    static constexpr int NA   = R * FM;  // A slots 0 .. NA - 1, B slots NA .. NA + R * FN - 1
    static constexpr int NSL  = R * (FM + FN);
    static_assert(KS % R == 0 && R >= 2, "the ring must tile the K steps of a block");

    // WMMA p (B-outer): ks = p / W, b = p % W / FM, a = p % FM
    static constexpr int slot_a(int ks, int a) { return (ks % R) * FM + a; }
    static constexpr int slot_b(int ks, int b) { return NA + (ks % R) * FN + b; }
    static constexpr int dst_slot(Ev e) {
        return e.kind == A_CUR || e.kind == A_NXT ? slot_a(e.ks, e.idx) : slot_b(e.ks, e.idx);
    }
    static constexpr bool reads(int slot, int q) {
        q = (q % MMAS + MMAS) % MMAS;
        const int ks = q / W;
        return slot == slot_a(ks, q % FM) || slot == slot_b(ks, q % W / FM);
    }
    static constexpr int first_use(int kind, int ks, int idx) {
        return ks * W + (kind == A_CUR || kind == A_NXT ? idx : idx * FM);
    }
    static constexpr int last_read(int kind, int ks, int idx) {
        return ks * W + (kind == A_CUR || kind == A_NXT ? (FN - 1) * FM + idx : idx * FM + FM - 1);
    }

    struct Table {
        Ev at[MMAS];
        int p1;
        int p2;
        int n0;
        bool ok;
    };

    // EDF placement of one class of loads into positions [lo, hi): at each position the released load with the
    // earliest deadline; fails if a deadline is missed.
    static constexpr bool place(Table &t, const Ev *ev, const int *rel, const int *dl, int n, int lo, int hi) {
        bool done[2 * (FM + FN) * 32] = {};
        int left = n;
        for (int p = lo; p < hi && left > 0; p++) {
            int best = -1;
            for (int i = 0; i < n; i++) {
                if (!done[i] && rel[i] <= p && (best < 0 || dl[i] < dl[best])) {
                    best = i;
                }
            }
            if (best < 0) {
                continue;
            }
            if (dl[best] < p) {
                return false;
            }
            t.at[p] = ev[best];
            done[best] = true;
            left--;
        }
        return left == 0;
    }

    static constexpr Table build_n0(int n0, int gap) {
        Table t{};
        for (int p = 0; p < MMAS; p++) {
            t.at[p] = {NONE, 0, 0};
        }
        t.ok = false;
        t.n0 = n0;
        Ev ev[2 * (FM + FN) * 32] = {};
        int rel[2 * (FM + FN) * 32] = {};
        int dl[2 * (FM + FN) * 32] = {};
        // current stage: K steps n0 .. KS - 1
        int n = 0;
        for (int ks = n0; ks < KS; ks++) {
            for (int x = 0; x < FM + FN; x++) {
                const int kind = x < FM ? A_CUR : B_CUR;
                const int idx  = x < FM ? x : x - FM;
                // previous content of the slot: K step ks - R (< 0: the previous block, at negative positions)
                ev[n]  = {kind, ks, idx};
                rel[n] = last_read(kind, ks - R, idx) + GUARD;
                rel[n] = rel[n] < FIRST ? FIRST : rel[n];
                dl[n]  = first_use(kind, ks, idx) - D;
                n++;
            }
        }
        if (!place(t, ev, rel, dl, n, FIRST, MMAS)) {
            return t;
        }
        int last = FIRST;
        for (int p = 0; p < MMAS; p++) {
            if (t.at[p].kind != NONE) {
                last = p;
            }
        }
        t.p1 = last + 1;
        t.p2 = t.p1 + gap;
        // next stage: K steps 0 .. n0 - 1 of the next block, after P2
        n = 0;
        for (int ks = 0; ks < n0; ks++) {
            for (int x = 0; x < FM + FN; x++) {
                const int kind = x < FM ? A_NXT : B_NXT;
                const int idx  = x < FM ? x : x - FM;
                ev[n]  = {kind, ks, idx};
                rel[n] = last_read(kind, KS - R + ks, idx) + GUARD;
                rel[n] = rel[n] <= t.p2 ? t.p2 + 1 : rel[n];
                dl[n]  = MMAS + first_use(kind, ks, idx) - D;
                n++;
            }
        }
        if (t.p2 >= MMAS - 1 || !place(t, ev, rel, dl, n, t.p2 + 1, MMAS)) {
            return t;
        }
        t.ok = true;
        return t;
    }

    // Smallest n0 that schedules; the widest P1 -> P2 window (one K step, halved until it fits).
    static constexpr Table build() {
        for (int n0 = 1; n0 < KS; n0++) {
            for (int gap = W; gap >= 1; gap /= 2) {
                const Table t = build_n0(n0, gap);
                if (t.ok) {
                    return t;
                }
            }
        }
        return Table{};
    }

    // Independent check of a generated table (as w4bf's schedule_ok): WAR, RAW >= D reading exactly the loaded
    // fragment with no other load into the slot in between, stage windows, every fragment of a block loaded once.
    static constexpr bool check(const Table &T) {
        if (!T.ok || !(T.p1 < T.p2 && T.p2 < MMAS)) {
            return false;
        }
        int count = 0;
        for (int p = 0; p < MMAS; p++) {
            const Ev e = T.at[p];
            if (e.kind == NONE) {
                continue;
            }
            count++;
            if (p < FIRST || ((e.kind == A_CUR || e.kind == B_CUR) ? p >= T.p1 : p <= T.p2)) {
                return false;
            }
            const int s = dst_slot(e);
            for (int k = 0; k < GUARD; k++) {
                if (reads(s, p - k)) {
                    return false;
                }
            }
            int use = 1;
            while (!reads(s, p + use)) {
                use++;
            }
            const int q  = (p + use) % MMAS;
            const int qk = q / W;
            const bool is_a = e.kind == A_CUR || e.kind == A_NXT;
            const bool frag = qk == e.ks && (is_a ? q % FM == e.idx : q % W / FM == e.idx);
            if (use < D || !frag) {
                return false;
            }
            for (int k = 1; k < use; k++) {
                const Ev o = T.at[(p + k) % MMAS];
                if (o.kind != NONE && dst_slot(o) == s) {
                    return false;
                }
            }
        }
        return count == KS * (FM + FN);
    }
};

template <int FM, int FN, int KB, int R, int FIRST, int D, int GUARD>
constexpr typename Sched<FM, FN, KB, R, FIRST, D, GUARD>::Table table = Sched<FM, FN, KB, R, FIRST, D, GUARD>::build();

// w4tm::Sched2: load-schedule generator with ring slot counts per operand. WMMA order B-outer (p = ks * W +
// b * FM + a). A fragment (ks, a) -> slot (ks * FM + a) % NAS, B (ks, b) -> NAS + (ks * FN + b) % NBS (periodic per
// block). Every load has a window [prev content's last read + GUARD, first use - D] in block-relative WMMA positions
// (negative = in the previous block = a next-stage load there); allowed positions (P2 - MMAS, 0) (next stage, after
// P2) and [FIRST, P1) (current stage, before P1); EDF over the allowed positions, all P1 and P2 - P1 in
// {1, 2, 4, 8, 16} tried, the most slack before P1 (wait_ds 0) preferred.
template <int FM, int FN, int KB, int NAS, int NBS, int FIRST, int D, int GUARD>
struct Sched2 {
    static constexpr int KS   = KB / K_STEP;
    static constexpr int W    = FM * FN;
    static constexpr int MMAS = KS * W;
    static constexpr int NA   = NAS;
    static constexpr int NSL  = NAS + NBS;
    static constexpr int NL   = KS * (FM + FN);
    static_assert((KS * FM) % NAS == 0 && (KS * FN) % NBS == 0, "slot rings must be periodic per block");

    static constexpr int mod(int x, int m) { return (x % m + m) % m; }
    static constexpr int slot_a(int ks, int a) { return mod(ks * FM + a, NAS); }
    static constexpr int slot_b(int ks, int b) { return NAS + mod(ks * FN + b, NBS); }
    static constexpr bool is_a(int kind) { return kind == A_CUR || kind == A_NXT; }
    static constexpr int dst_slot(Ev e) { return is_a(e.kind) ? slot_a(e.ks, e.idx) : slot_b(e.ks, e.idx); }
    static constexpr bool reads(int slot, int q) {
        q = mod(q, MMAS);
        const int ks = q / W;
        return slot == slot_a(ks, q % FM) || slot == slot_b(ks, q % W / FM);
    }
    static constexpr int first_use(bool a, int ks, int idx) { return ks * W + (a ? idx : idx * FM); }
    static constexpr int last_read(bool a, int ks, int idx) {
        return ks * W + (a ? (FN - 1) * FM + idx : idx * FM + FM - 1);
    }
    // block-relative last read of the previous content of fragment (ks, idx)'s slot
    static constexpr int prev_last_read(bool a, int ks, int idx) {
        const int n = a ? FM : FN;
        const int g = ks * n + idx - (a ? NAS : NBS);
        const int pk = g >= 0 ? g / n : -((-g + n - 1) / n);
        return last_read(a, pk, g - pk * n);
    }

    struct Table {
        Ev at[MMAS];
        int p1;
        int p2;
        int slack;
        bool ok;
    };

    static constexpr Table build_p(int p1, int p2) {
        Table t{};
        for (int p = 0; p < MMAS; p++) {
            t.at[p] = {NONE, 0, 0};
        }
        t.ok = false;
        t.p1 = p1;
        t.p2 = p2;
        bool done[NL] = {};
        int rel[NL] = {};
        int dl[NL] = {};
        bool la[NL] = {};
        int lk[NL] = {};
        int li[NL] = {};
        int n = 0;
        for (int ks = 0; ks < KS; ks++) {
            for (int x = 0; x < FM + FN; x++) {
                la[n]  = x < FM;
                lk[n]  = ks;
                li[n]  = x < FM ? x : x - FM;
                rel[n] = prev_last_read(la[n], ks, li[n]) + GUARD;
                dl[n]  = first_use(la[n], ks, li[n]) - D;
                n++;
            }
        }
        int left = NL;
        int last_cur = -MMAS;
        for (int q = p2 - MMAS + 1; q < p1 && left > 0; q++) {
            if (q >= 0 && q < FIRST) {
                continue;
            }
            int best = -1;
            for (int i = 0; i < NL; i++) {
                if (!done[i] && rel[i] <= q && (best < 0 || dl[i] < dl[best])) {
                    best = i;
                }
            }
            if (best < 0) {
                continue;
            }
            if (dl[best] < q) {
                return t;
            }
            done[best] = true;
            left--;
            if (q < 0) {
                t.at[q + MMAS] = {la[best] ? A_NXT : B_NXT, lk[best], li[best]};
            } else {
                t.at[q] = {la[best] ? A_CUR : B_CUR, lk[best], li[best]};
                last_cur = q;
            }
        }
        if (left != 0) {
            return t;
        }
        t.slack = p1 - 1 - last_cur;
        t.ok = true;
        return t;
    }

    static constexpr Table build() {
        Table best{};
        best.ok = false;
        for (int p1 = FIRST + 1; p1 < MMAS - 1; p1++) {
            for (int gap = 1; gap <= 16 && p1 + gap < MMAS - 1; gap *= 2) {
                const Table t = build_p(p1, p1 + gap);
                // most slack before P1; then the earliest P2 (next-stage loads have the widest window)
                if (t.ok && (!best.ok || t.slack > best.slack || (t.slack == best.slack && t.p2 < best.p2))) {
                    best = t;
                }
            }
        }
        return best;
    }

    // Independent check: WAR >= GUARD after the slot's last read, RAW >= D to exactly the loaded fragment with no
    // other load into the slot in between, stage windows, FIRST, every fragment of a block loaded once.
    static constexpr bool check(const Table &T) {
        if (!T.ok || !(T.p1 < T.p2 && T.p2 < MMAS)) {
            return false;
        }
        int count = 0;
        bool seen[NL] = {};
        for (int p = 0; p < MMAS; p++) {
            const Ev e = T.at[p];
            if (e.kind == NONE) {
                continue;
            }
            count++;
            const bool a = is_a(e.kind);
            const int id = e.ks * (FM + FN) + (a ? e.idx : FM + e.idx);
            if (seen[id]) {
                return false;
            }
            seen[id] = true;
            if (p < FIRST || ((e.kind == A_CUR || e.kind == B_CUR) ? p >= T.p1 : p <= T.p2)) {
                return false;
            }
            const int s = dst_slot(e);
            for (int k = 0; k < GUARD; k++) {
                if (reads(s, p - k)) {
                    return false;
                }
            }
            int use = 1;
            while (!reads(s, p + use)) {
                use++;
            }
            const int q  = mod(p + use, MMAS);
            const int qk = q / W;
            const bool frag = qk == e.ks && (a ? q % FM == e.idx : q % W / FM == e.idx);
            // next-stage loads are for the next block: their reader is after the block boundary
            const bool nxt_ok = (e.kind == A_NXT || e.kind == B_NXT) ? p + use >= MMAS : p + use < MMAS;
            if (use < D || !frag || !nxt_ok) {
                return false;
            }
            for (int k = 1; k < use; k++) {
                const Ev o = T.at[(p + k) % MMAS];
                if (o.kind != NONE && dst_slot(o) == s) {
                    return false;
                }
            }
        }
        return count == NL;
    }
};

template <int FM, int FN, int KB, int NAS, int NBS, int FIRST, int D, int GUARD>
constexpr typename Sched2<FM, FN, KB, NAS, NBS, FIRST, D, GUARD>::Table table2 =
    Sched2<FM, FN, KB, NAS, NBS, FIRST, D, GUARD>::build();

// Schedule of a tile: B ring NBS < 2 K steps -> Sched2, else Sched.
template <int FM, int FN, int KB, int NBS, int FIRST, int D, int GUARD>
struct Pick {
    static constexpr bool V2 = NBS != 2 * FN;
    using S = std::conditional_t<V2, Sched2<FM, FN, KB, 2 * FM, NBS, FIRST, D, GUARD>,
                                 Sched<FM, FN, KB, 2, FIRST, D, GUARD>>;
    static constexpr const auto &T() {
        if constexpr (V2) {
            return table2<FM, FN, KB, 2 * FM, NBS, FIRST, D, GUARD>;
        } else {
            return table<FM, FN, KB, 2, FIRST, D, GUARD>;
        }
    }
};

}  // namespace w4tm

// w4tm schedule: no load in the first W4TM_FIRST WMMAs of a block, RAW distance W4TM_D WMMAs, a slot stays untouched
// W4TM_GUARD WMMAs after its last read (MXFP8 WMMAs: 16 cycles). B fragment ring of the 128x128 tile: 4 slots (one K
// step: 12 fragments instead of 16, keeps the low-256 VGPRs the WMMA scale operands need free under gfx1250-strict;
// guard 4); 256x128: 2 K steps.
constexpr int W4TM_FIRST   = 4;
constexpr int W4TM_D       = 8;
constexpr int W4TM_GUARD   = 5;
constexpr int W4TM_NBS44   = 4;
constexpr int W4TM_GUARD44 = 4;
template <int FM, int FN>
constexpr int w4tm_nbs() { return FM == 4 && FN == 4 ? W4TM_NBS44 : 2 * FN; }
template <int FM, int FN>
constexpr int w4tm_guard() { return FM == 4 && FN == 4 ? W4TM_GUARD44 : W4TM_GUARD; }

template <bool TRANSA, bool TRANSB, int FM, int FN, GemmEpilogue EPILOGUE, bool ACCUMULATE, typename OutT>
struct W4tmCfg {
    static constexpr int BM  = 32 * FM;
    static constexpr int BN  = 32 * FN;
    using StT = std::conditional_t<EPILOGUE == GemmEpilogue::DEFAULT && !ACCUMULATE && sizeof(OutT) == 2, OutT, float>;
    static constexpr int OPS = lds_bytes(BM, BN);
    static constexpr int EPI = BN * (BM * int(sizeof(StT)) + 16);
    // PARK: 36 B of epilogue scalars kept in LDS across the K loop (beyond the stages and the epilogue staging)
    static constexpr int PARK = ((OPS > EPI ? OPS : EPI) + 15) / 16 * 16;
    static constexpr int LDS  = PARK + 48;
    static_assert(LDS <= 320 * 1024);
};

template <bool TRANSA, bool TRANSB, int FMT_A, int FMT_B, GemmEpilogue EPILOGUE, bool ACCUMULATE, typename OutT,
          typename AuxT, int FM, int FN>
__global__ __cluster_dims__(0, 0, 0) __launch_bounds__(w4tm::THREADS, 1) __attribute__((amdgpu_waves_per_eu(1, 1)))
void w4tm_gemm_kernel(const uint8_t *A, const uint8_t *B, const uint8_t *scale_A, const uint8_t *scale_B, void *D,
                      const void *bias, void *aux, float alpha, float beta, int M, int N, int K) {
    constexpr int NBS   = w4tm_nbs<FM, FN>();
    constexpr int GUARD = w4tm_guard<FM, FN>();
    using PK            = w4tm::Pick<FM, FN, BLOCK_K, NBS, W4TM_FIRST, W4TM_D, GUARD>;
    using S             = typename PK::S;
    constexpr auto &TB  = PK::T();
    static_assert(S::check(TB), "w4tm: generated load schedule violates its WAR / RAW / stage invariants");
    static_assert(!(TRANSA && TRANSB), "TN / NN / NT only");
    using CFG            = W4tmCfg<TRANSA, TRANSB, FM, FN, EPILOGUE, ACCUMULATE, OutT>;
    constexpr int BM     = CFG::BM;
    constexpr int BN     = CFG::BN;
    constexpr int W      = S::W;
    constexpr int MMAS   = S::MMAS;
    constexpr int NA     = S::NA;
    constexpr int P1     = TB.p1;
    constexpr int P2     = TB.p2;
    constexpr int A_LD   = TRANSA ? OP_LD : BM + 16;
    constexpr int B_LD   = TRANSB ? BN + 16 : OP_LD;
    constexpr int OFF_B  = STAGES * op_stage(BM);
    constexpr int OFF_SA = OFF_B + STAGES * op_stage(BN);
    constexpr int OFF_SB = OFF_SA + STAGES * sc_stage(BM);
    using w4tm::A_CUR;
    using w4tm::B_CUR;
    using w4tm::A_NXT;
    using w4tm::B_NXT;
    using w4tm::NONE;
    using w4tm::Ev;
    extern __shared__ __attribute__((aligned(16))) uint8_t smem[];
    const uint32_t lds0 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(smem));

    kittens::sched::lock_simd();

    const TileCoord tc = workgroup_tile();
    const int m_tile = tc.m;
    const int n_tile = tc.n;
    int k0 = 0;
    int kz = K;
    if constexpr (EPILOGUE == GemmEpilogue::SPLIT_K) {
        const int splits = gridDim.z;
        const int z      = tc.z;
        const int nb     = K / BLOCK_K;
        const int kh     = K % BLOCK_K;
        const int b0     = nb * z / splits;
        const int b1     = nb * (z + 1) / splits;
        k0 = z == 0 ? 0 : kh + b0 * BLOCK_K;
        kz = (b1 - b0) * BLOCK_K + (z == 0 ? kh : 0);
        // (D is offset by the split in the epilogue: keeps the D argument out of SGPRs across the K loop)
    }
    const int tiles_M = kittens::ceil_div(M, BM);
    const int tiles_N = kittens::ceil_div(N, BN);
    const int k_iters = kittens::ceil_div(kz, BLOCK_K);
    const int k_head  = kz % BLOCK_K ? kz % BLOCK_K : BLOCK_K;
    const int su      = stagger_shift(K >= STAGGER_KEY_N_MIN_K ? n_tile : m_tile, k_iters);
    if (k_iters <= 0 || m_tile >= tiles_M || n_tile >= tiles_N) {
        return;
    }

    const int lane   = kittens::laneid();
    const int wid    = warpid_uniform();
    const int m0     = wid / 2 * (BM / 2);
    const int n0     = wid % 2 * (BN / 2);
    const int s      = lane % 16;
    const int h      = lane / 16;
    const int tr_row = (s & 3) + 4 * (s >> 3);
    const int tr_col = 8 * ((s >> 2) & 1);
    const uint32_t a_lane  = lds0 + (TRANSA ? (m0 + s) * A_LD + 16 * h : (8 * h + tr_row) * A_LD + m0 + tr_col);
    const uint32_t b_lane  = lds0 + OFF_B + (TRANSB ? (8 * h + tr_row) * B_LD + n0 + tr_col : (n0 + s) * B_LD + 16 * h);
    const uint32_t sa_lane = lds0 + OFF_SA + (TRANSA ? (m0 + lane) * SC_K : tr_row * (BM + 32) + m0 + 16 * h + tr_col);
    const uint32_t sb_lane = lds0 + OFF_SB + (TRANSB ? tr_row * (BN + 32) + n0 + 16 * h + tr_col : (n0 + lane) * SC_K);

    auto make_part = [&](bool is_b, bool scales, int part, int nparts) {
        return make_tdm_part<TRANSA, TRANSB, BM, BN>(A, B, scale_A, scale_B, M, N, K, m_tile, n_tile, k0, k_head, lds0,
                                                     is_b, scales, part, nparts);
    };
    // Head block first (its descriptor dies before the loop's are built: lower SGPR peak).
    {
        const TdmPart t_h = make_part((wid & 1) != 0, wid >= 2, 0, 1);
        tdm_load(t_h.cnt[0], t_h.lds, t_h.src, t_h.g1[0], t_h.g2, t_h.g3[0]);
    }
    kittens::sched::compiler_fence();
    const TdmPart t_op = make_part((wid & 1) != 0, false, wid >> 1, 2);
    const TdmPart t_sc = make_part((wid & 1) != 0, true, wid >> 1, 2);
    auto tdm_block = [&](int blk, int st, bool pred) {
        const uint64_t pb = pred ? uint64_t(stagger_k(blk, su, k_iters)) : 0;
        tdm_load(pred ? t_op.cnt[1] : 0u, t_op.lds + st * t_op.stage, t_op.gaddr + pb * t_op.step,
                               t_op.g1[1], t_op.g2, t_op.g3[1]);
        tdm_load(pred ? t_sc.cnt[1] : 0u, t_sc.lds + st * t_sc.stage, t_sc.gaddr + pb * t_sc.step,
                               t_sc.g1[1], t_sc.g2, t_sc.g3[1]);
    };
    kittens::sync::wait_tdm<0>();
    kittens::sched::compiler_fence();
    kittens::sync::sync();
    kittens::sched::compiler_fence();
    tdm_block(1, 1, k_iters > 1);
    kittens::sched::compiler_fence();

    uint32_t a_st[STAGES];
    uint32_t b_st[STAGES];
    uint32_t sa_st[STAGES];
    uint32_t sb_st[STAGES];
#pragma unroll
    for (int st = 0; st < STAGES; st++) {
        a_st[st]  = a_lane + st * op_stage(BM);
        b_st[st]  = b_lane + st * op_stage(BN);
        sa_st[st] = sa_lane + st * sc_stage(BM);
        sb_st[st] = sb_lane + st * sc_stage(BN);
        kittens::sched::own_vgpr(a_st[st]);
        kittens::sched::own_vgpr(b_st[st]);
        kittens::sched::own_vgpr(sa_st[st]);
        kittens::sched::own_vgpr(sb_st[st]);
    }
    // Scales of a block: lane row word pair {K step 0, K step 1} per two fragments, parity-buffered.
    kittens::i32x2 sca[2][FM / 2];
    kittens::i32x2 scb[2][FN / 2];
    auto load_scales = [&](int sp, int st) {
#pragma unroll
        for (int p = 0; p < FM / 2; p++) {
            sca[sp][p] = TRANSA ? *lds_ptr<kittens::i32x2>(sa_st[st] + p * 32 * SC_K)
                                : kittens::load_lds_scale_tr(sa_st[st] + p * 32);
        }
#pragma unroll
        for (int p = 0; p < FN / 2; p++) {
            scb[sp][p] = TRANSB ? kittens::load_lds_scale_tr(sb_st[st] + p * 32)
                                : *lds_ptr<kittens::i32x2>(sb_st[st] + p * 32 * SC_K);
        }
    };

    kittens::rt_fl<FM * 16, FN * 16, kittens::col_l, kittens::rt_16x16_s> acc;
    kittens::zero(acc);
    kittens::rt_ring<FragT, NA> fa;
    kittens::rt_ring<FragT, NBS> fb;
    load_scales(0, 0);
    static_for<MMAS>([&](auto P) {
        constexpr Ev ev = PK::T().at[decltype(P)::value];
        if constexpr (ev.kind == A_NXT) {
            load_frag<!TRANSA, A_LD>(fa.template slot<S::dst_slot(ev)>(), a_st[0], ev.idx, ev.ks);
        } else if constexpr (ev.kind == B_NXT) {
            load_frag<TRANSB, B_LD>(fb.template slot<S::dst_slot(ev) - NA>(), b_st[0], ev.idx, ev.ks);
        }
    });
    kittens::sched::compiler_fence();

    // Epilogue scalars parked in LDS (CFG::PARK, outside the stages and the epilogue staging) across the K loop, whose
    // TDM descriptors need the SGPRs (NN: both descriptor kinds; 2-6 SGPRs spilled to VGPR lanes otherwise); read
    // back after it (the loop's barriers order the write) and made scalar (kittens::uniform).
    if (wid == 0 && lane == 0) {
        const uint64_t dp = reinterpret_cast<uint64_t>(D);
        *lds_ptr<v4i>(lds0 + CFG::PARK)      = v4i{M, N, m_tile, n_tile};
        *lds_ptr<v4i>(lds0 + CFG::PARK + 16) = v4i{tc.z, int(uint32_t(dp)), int(uint32_t(dp >> 32)),
                                                   __builtin_bit_cast(int, alpha)};
        *lds_ptr<int>(lds0 + CFG::PARK + 32) = __builtin_bit_cast(int, beta);
    }
    kittens::sched::compiler_fence();

    for (int kb2 = 0; kb2 < k_iters; kb2 += 2) {
        static_for<2>([&](auto PAR) {
            constexpr int par = decltype(PAR)::value;
            if (par == 1 && kb2 + 1 >= k_iters) {
                return;
            }
            const int it = kb2 + par;
            static_for<MMAS>([&](auto P) {
                constexpr int p  = decltype(P)::value;
                constexpr int ks = p / W;
                constexpr int b  = p % W / FM;
                constexpr int a  = p % FM;
                kittens::mma_ABt_base_mx<FMT_A, FMT_B, a % 2, b % 2, false, (a + 1 < FM)>(
                    acc.tiles[a][b], fa.template slot<S::slot_a(ks, a)>(), fb.template slot<S::slot_b(ks, b) - NA>(),
                    acc.tiles[a][b], sca[par][a / 2][ks], scb[par][b / 2][ks]);
                kittens::sched::compiler_fence();
                if constexpr (p == P1) {
                    kittens::sync::wait_ds<0>();
                    kittens::sched::compiler_fence();
                    kittens::sync::sync();
                    kittens::sched::compiler_fence();
                    tdm_block(it + 2, par, it + 2 < k_iters);
                    kittens::sched::compiler_fence();
                }
                if constexpr (p == P2) {
                    kittens::sync::wait_tdm<2>();
                    kittens::sched::compiler_fence();
                    kittens::sync::sync();
                    kittens::sched::compiler_fence();
                    load_scales(par ^ 1, par ^ 1);  // block it + 1 (its stage par ^ 1 has landed)
                    kittens::sched::compiler_fence();
                }
                constexpr Ev ev = PK::T().at[p];
                if constexpr (ev.kind == A_CUR) {
                    load_frag<!TRANSA, A_LD>(fa.template slot<S::dst_slot(ev)>(), a_st[par], ev.idx, ev.ks);
                } else if constexpr (ev.kind == B_CUR) {
                    load_frag<TRANSB, B_LD>(fb.template slot<S::dst_slot(ev) - NA>(), b_st[par], ev.idx, ev.ks);
                } else if constexpr (ev.kind == A_NXT) {
                    load_frag<!TRANSA, A_LD>(fa.template slot<S::dst_slot(ev)>(), a_st[par ^ 1], ev.idx, ev.ks);
                } else if constexpr (ev.kind == B_NXT) {
                    load_frag<TRANSB, B_LD>(fb.template slot<S::dst_slot(ev) - NA>(), b_st[par ^ 1], ev.idx, ev.ks);
                }
                if constexpr (ev.kind != NONE) {
                    static_for<GUARD>([&](auto Q) {
                        constexpr int q  = (p - GUARD + 1 + decltype(Q)::value + MMAS) % MMAS;
                        constexpr int qk = q / W;
                        kittens::sched::keep_live(fb.template slot<S::slot_b(qk, q % W / FM) - NA>());
                        if constexpr (q % W >= W - FM) {
                            kittens::sched::keep_live(fa.template slot<S::slot_a(qk, q % FM)>());
                        }
                    });
                }
                kittens::sched::compiler_fence();
            });
        });
    }

    const int row0  = m0 + 8 * h;
    const int col0  = n0 + s;
    kittens::sched::compiler_fence();
    const v4i ep0  = *lds_ptr<v4i>(lds0 + CFG::PARK);
    const v4i ep1  = *lds_ptr<v4i>(lds0 + CFG::PARK + 16);
    const int eM   = kittens::uniform(ep0[0]);
    const int eN   = kittens::uniform(ep0[1]);
    const int em   = kittens::uniform(ep0[2]);
    const int en   = kittens::uniform(ep0[3]);
    void *ep_d     = reinterpret_cast<void *>(uint64_t(uint32_t(kittens::uniform(ep1[2]))) << 32 |
                                              uint32_t(kittens::uniform(ep1[1])));
    const bool edge = (em + 1) * BM > eM || (en + 1) * BN > eN || eM % 8 != 0;
    kittens::sync::wait_tdm<0>();
    kittens::sync::wait_ds<0>();
    if constexpr (EPILOGUE == GemmEpilogue::SPLIT_K) {
        const int ez     = kittens::uniform(ep1[0]);
        float *d = static_cast<float *>(ep_d) + size_t(ez) * eM * eN + size_t(en) * BN * eM +
                   size_t(em) * BM;
        const bool small = eM < (1 << 22);
#pragma unroll
        for (int i = 0; i < FM; i++) {
#pragma unroll
            for (int j = 0; j < FN; j++) {
                const int row = row0 + i * 16;
                const int col = col0 + j * 16;
                if (!edge || (row < eM - em * BM && col < eN - en * BN)) {
                    float *dst = small ? d + (uint32_t(col) * uint32_t(eM) + uint32_t(row))
                                       : d + (size_t(col) * eM + row);
                    *reinterpret_cast<v8f *>(dst) = *reinterpret_cast<const v8f *>(acc.tiles[i][j].data);
                }
            }
        }
        return;
    } else {
        using StT            = typename CFG::StT;
        constexpr int STRIDE = BM * sizeof(StT) + 16;
        const float e_alpha  = __builtin_bit_cast(float, kittens::uniform(ep1[3]));
        const float e_beta   = __builtin_bit_cast(float, kittens::uniform(*lds_ptr<int>(lds0 + CFG::PARK + 32)));
        kittens::sync::sync();
        // TN plain (bf16 / fp16) staging with alpha != 1: alpha before the rounding (TN has no PLAIN_ALPHA epilogue;
        // NN / NT apply it in gemm_epilogue), as the 256x256 kernel. Uniform branch.
        auto stage = [&](auto SCALE) {
#pragma unroll
            for (int i = 0; i < FM; i++) {
#pragma unroll
                for (int j = 0; j < FN; j++) {
                    const uint32_t addr = lds0 + (col0 + j * 16) * STRIDE + (row0 + i * 16) * sizeof(StT);
                    v8f v = *reinterpret_cast<const v8f *>(acc.tiles[i][j].data);
                    if constexpr (decltype(SCALE)::value) {
                        v = v * e_alpha;
                    }
                    *lds_ptr<vec8<StT>>(addr) = __builtin_convertvector(v, vec8<StT>);
                }
            }
        };
        if (TRANSA && !std::is_same_v<StT, float> && e_alpha != 1.f) {
            stage(std::bool_constant<TRANSA && !std::is_same_v<StT, float>>{});
        } else {
            stage(std::false_type{});
        }
        kittens::sync::wait_ds<0>();
        kittens::sync::sync();
        OutT *d             = static_cast<OutT *>(ep_d);
        const AuxT *bias_t = static_cast<const AuxT *>(bias);
        AuxT *aux_t        = static_cast<AuxT *>(aux);
        if (edge) {
            gemm_epilogue<BM, BN, StT, EPILOGUE, ACCUMULATE, OutT, AuxT, !TRANSA, true, w4tm::THREADS>(
                lds0, d, bias_t, aux_t, e_alpha, e_beta, eM, eN, em, en);
        } else {
            gemm_epilogue<BM, BN, StT, EPILOGUE, ACCUMULATE, OutT, AuxT, !TRANSA, false, w4tm::THREADS>(
                lds0, d, bias_t, aux_t, e_alpha, e_beta, eM, eN, em, en);
        }
    }
}

// =====================================================================================================================
// 4-wave MXFP8 TN kernel (256x256x256 tile, hipBLASLt-style): 4 waves (one per SIMD, 1 WG/CU) x 128x128, the whole
// A K tile register-resident (16-slot ring) + a 12-slot B ring, 2 LDS stages; per tile 128 scaled WMMAs in B-outer
// runs of 8 (B reuse). Barrier 1 at W4_P1 (after the last read of the tile's stage) -> TDM of block j+2 into it; an
// LDS-quiet window; wait_tdm<2> + barrier 2 at W4_P2 (only block j+2 still in flight: the TDM queue never drains);
// then the next tile's step-0 reads. Scales are group-major ([K/128][rows][4 B], the gfx1250 "pre-swizzled" layout):
// one contiguous 1 KB TDM run per wave and block (operand w & 1, 128-K group w >> 1). Compact scales stream too
// slowly at 4 waves (the TDM row requests of 8-byte scale rows), so this path always runs on group-major scales.
// =====================================================================================================================
namespace w4 {

constexpr int THREADS = 128;
constexpr int FR      = 8;                    // 16-row fragments per wave per operand
constexpr int MMAS    = K_STEPS * FR * FR;    // 128 WMMAs per 256-K tile
constexpr int P1      = 55;
constexpr int P2      = 79;
constexpr int GUARD   = 9;
constexpr int FIRST   = 14;
constexpr int OP_STG  = op_stage(256);
constexpr int SC_STG  = sc_stage(256);
constexpr int OFF_B   = STAGES * OP_STG;
constexpr int OFF_SA  = 2 * OFF_B;
constexpr int OFF_SB  = OFF_SA + STAGES * SC_STG;
constexpr int LDS     = lds_bytes(256, 256);
static_assert(FR * 16 * 2 == 256 && K_STEPS == 2 && OFF_SB + STAGES * SC_STG == LDS);

enum Kind { NONE, A_CUR, B_CUR, SC_CUR, A_NXT, B_NXT, SC_NXT };
struct Ev {
    int kind;
    int idx;
};

// B ring slot of fragment b in K step ks (step 0: b; step 1: b < 4 reuse step 0's slots, others 8..11).
constexpr int b_slot(int ks, int b) { return ks == 0 || b < 4 ? b : b + 4; }

// Load issued after WMMA p (ks = p / 64, b = p % 64 / 8, a = p % 8): phase 1 reads step 1 of this tile (stage of
// the tile), phase 3 reads step 0 and the step-0 scales of the next tile (other stage).
constexpr Ev load_at(int p) {
    constexpr int ph1[17][3] = {{14, A_CUR, 0},  {15, SC_CUR, 1}, {16, A_CUR, 1}, {18, A_CUR, 2},
                                {20, A_CUR, 3},  {22, A_CUR, 4},  {24, B_CUR, 0}, {26, A_CUR, 5},
                                {28, A_CUR, 6},  {30, A_CUR, 7},  {32, B_CUR, 1}, {34, B_CUR, 4},
                                {36, B_CUR, 2},  {38, B_CUR, 5},  {40, B_CUR, 3}, {41, B_CUR, 6},
                                {43, B_CUR, 7}};
    constexpr int ph3[17][3] = {{80, A_NXT, 0},  {82, A_NXT, 1},  {84, A_NXT, 2},  {86, A_NXT, 3},
                                {88, A_NXT, 4},  {90, A_NXT, 5},  {92, A_NXT, 6},  {94, A_NXT, 7},
                                {96, B_NXT, 0},  {98, B_NXT, 1},  {100, SC_NXT, 0}, {102, B_NXT, 2},
                                {104, B_NXT, 3}, {108, B_NXT, 4}, {112, B_NXT, 5}, {116, B_NXT, 6},
                                {120, B_NXT, 7}};
    for (const auto &e : ph1) {
        if (e[0] == p) {
            return {e[1], e[2]};
        }
    }
    for (const auto &e : ph3) {
        if (e[0] == p) {
            return {e[1], e[2]};
        }
    }
    return {NONE, 0};
}

// Ring slot written by a load (-1: scales): 0..15 A (ks * 8 + a), 16..27 B.
constexpr int dst_slot(Ev e) {
    if (e.kind == A_CUR) {
        return FR + e.idx;
    }
    if (e.kind == A_NXT) {
        return e.idx;
    }
    if (e.kind == B_CUR) {
        return 16 + b_slot(1, e.idx);
    }
    if (e.kind == B_NXT) {
        return 16 + e.idx;
    }
    return -1;
}

constexpr bool reads(int slot, int q) {
    q = (q % MMAS + MMAS) % MMAS;
    const int ks = q / 64;
    return slot < 16 ? slot == ks * FR + q % FR : slot - 16 == b_slot(ks, q % 64 / FR);
}

// Schedule invariants, checked at compile time: WAR (no slot reloaded within GUARD WMMAs of a read, so the expert-mode
// wait before a load is partial), RAW (the first reader of a loaded slot is >= 16 WMMAs later and no other load hits
// the slot in between), stages (current-stage loads before P1, next-stage loads after P2), and no load in the first
// FIRST WMMAs of a tile (a tile starts a basic block, where the compiler forgets the WMMAs in flight).
constexpr bool schedule_ok() {
    if (!(P1 >= 44 && P1 < P2 && P2 < 80)) {
        return false;
    }
    for (int p = 0; p < MMAS; p++) {
        const Ev e = load_at(p);
        if (e.kind == NONE) {
            continue;
        }
        if (p < FIRST) {
            return false;
        }
        if ((e.kind == A_CUR || e.kind == B_CUR || e.kind == SC_CUR) ? p >= P1 : p <= P2) {
            return false;
        }
        const int s = dst_slot(e);
        if (s < 0) {
            continue;
        }
        for (int k = 0; k < GUARD; k++) {
            if (reads(s, p - k)) {
                return false;
            }
        }
        int use = 1;
        while (!reads(s, p + use)) {
            use++;
        }
        for (int k = 1; k < use; k++) {
            if (dst_slot(load_at((p + k) % MMAS)) == s) {
                return false;
            }
        }
        if (use < 16) {
            return false;
        }
    }
    return true;
}
static_assert(schedule_ok(), "4-wave MXFP8 load schedule violates its WAR / RAW / stage invariants");

// TDM descriptor of a group-major scale tile (K-major operand rowwise, or MN-major operand columnwise, both TE's
// gfx1250 GEMM-swizzled layout): source [K/128][sr][4 B] (sr >= rows), `ng` 128-K groups of the tile's 256 rows (1 KB
// contiguous per group) from group part * ng of the block (part >= 2 / ng: NULL). LDS per stage [2 groups][256 rows]
// [4 B]. Rows beyond M / N are zero-filled, and so are groups >= kg (the partial K block: kg = its 128-K groups that
// exist; the bytes of a partial group beyond K are the source's padding, E8M0 1.0 by TE's and the in-call swizzle).
__device__ __forceinline__ TdmPart make_tdm_sws(const uint8_t *scale_A, const uint8_t *scale_B, int M, int N,
                                                int m_tile, int n_tile, int k0, uint32_t lds0, bool is_b, int part,
                                                int ng, int sr, int kg = 2) {
    TdmPart t;
    const int tile   = is_b ? n_tile : m_tile;
    const int rem    = (is_b ? N : M) - tile * 256;
    const bool valid = part < 2 / ng && rem > 0;
    const int g      = valid ? part * ng : 0;
    t.step  = uint64_t(2) * uint64_t(sr) * 4;
    t.stage = SC_STG;
    t.lds   = lds0 + OFF_SA + (is_b ? STAGES * SC_STG : 0) + g * 256 * 4;
    t.src   = reinterpret_cast<uint64_t>((is_b ? scale_B : scale_A) + (size_t(k0 / 128 + g) * sr + size_t(tile) * 256) * 4);
    t.gaddr = t.src;
    // Byte elements, no padding, no multicast mask.
    const uint32_t dim0    = valid ? uint32_t(rem) * 4 : 0u;
    const uint32_t dim1    = uint32_t(std::min(ng, kg));
    const uint32_t tile0   = 256u * 4;
    const uint64_t stride0 = uint64_t(sr) * 4;
    t.g2 = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int full = 0; full < 2; full++) {
        t.g1[full]  = {0u, dim0 << 16, dim0 >> 16 | dim1 << 16, dim1 >> 16 | tile0 << 16, uint32_t(ng),
                       uint32_t(stride0), uint32_t(stride0 >> 32), 0u};
        t.g3[full]  = {0u, 0u, 0u, 0u};
        t.cnt[full] = valid ? 1u : 0u;
    }
    return t;
}

// TN (both operands K-major), NN (A MN-major) or NT (A and B MN-major). K-major operands read group-major scales
// (sr_a / sr_b: row pitch (rows) of a group); MN-major ones read their columnwise scales either compact ([K / 32]
// [rows], TDM rows of 256 B, ds_load_tr8 scale loads; MN_SW false) or group-major like the K-major ones (TE's
// GEMM-swizzled columnwise scales; MN_SW true); MN-major fragments always ds_load_tr8. Same schedule, barriers and
// TDM ring for every layout.
// Any K % 32 == 0: a partial K block (kz % 256 != 0, kz = this split's K) is logical block 0, loaded whole in the
// prologue with its K extent (the TDM zero-fills the rest of the 256-K block: zero data, zero or padding scales) from
// the END of the split's K range, so the full blocks 1 .. k_iters - 1 stay 256-aligned (128-K scale groups intact).
template <bool TRANSA, bool TRANSB, int FMT_A, int FMT_B, GemmEpilogue EPILOGUE, bool ACCUMULATE, typename OutT,
          typename AuxT, bool MN_SW = false>
__global__ __launch_bounds__(THREADS, 1) __attribute__((amdgpu_waves_per_eu(1, 1)))
void w4_gemm_kernel(const uint8_t *A, const uint8_t *B, const uint8_t *scale_A, const uint8_t *scale_B, void *D,
                    const void *bias, void *aux, float alpha, float beta, int M, int N, int K, int sr_a, int sr_b) {
    constexpr bool A_MN = !TRANSA;
    constexpr bool B_MN = TRANSB;
    constexpr bool A_CW = A_MN && !MN_SW;  // A's scales columnwise compact (tr8 scale loads)
    constexpr bool B_CW = B_MN && !MN_SW;
    static_assert(!(TRANSA && TRANSB), "TN / NN / NT only");
    static_assert(!MN_SW || A_MN || B_MN, "MN_SW: NN / NT only");
    static_assert(256 * (256 * sizeof(float) + 16) <= LDS, "float staging of the 256x256 tile fits the LDS");
    extern __shared__ __attribute__((aligned(16))) uint8_t smem[];
    const uint32_t lds0 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(smem));

    kittens::sched::lock_simd();

    const TileCoord tc = workgroup_tile();
    const int m_tile   = tc.m;
    const int n_tile   = tc.n;
    int k0 = 0;
    int kz = K;
    if constexpr (EPILOGUE == GemmEpilogue::SPLIT_K) {
        // Split z: full blocks b0 .. b1 - 1; the last split also takes the partial block (splits <= K / 256).
        const int splits = gridDim.z;
        const int z      = tc.z;
        const int nb     = K / BLOCK_K;
        const int b0     = nb * z / splits;
        const int b1     = nb * (z + 1) / splits;
        k0 = b0 * BLOCK_K;
        kz = (b1 - b0) * BLOCK_K + (z == splits - 1 ? K % BLOCK_K : 0);
        D  = static_cast<float *>(D) + size_t(z) * M * N;
    }
    const int tiles_M = kittens::ceil_div(M, 256);
    const int tiles_N = kittens::ceil_div(N, 256);
    const int k_iters = kittens::ceil_div(kz, BLOCK_K);
    const int k_tail  = kz % BLOCK_K;  // != 0: logical block 0 = the partial block at k0 + (k_iters - 1) * 256
    const int k_head  = k_tail != 0 ? k_tail : BLOCK_K;
    const int k_h0    = k_tail != 0 ? k0 + (k_iters - 1) * BLOCK_K : k0;
    const int su      = stagger_shift(K >= STAGGER_KEY_N_MIN_K ? n_tile : m_tile, k_iters);
    if (k_iters <= 0 || m_tile >= tiles_M || n_tile >= tiles_N) {
        return;
    }

    const int lane = kittens::laneid();
    const int wid  = warpid_uniform();
    const int m0   = wid / 2 * (FR * 16);
    const int n0   = wid % 2 * (FR * 16);
    const int s    = lane % 16;
    const int h    = lane / 16;

    // Wave w moves half w / 2 of A (even w) or B and group w / 2 of that operand's scales: two transfers per wave and
    // block, no role branch. Block 0: whole operand tiles (waves 0 / 1) and whole scale tiles (waves 2 / 3).
    // Full blocks: logical block it >= 1 is physical 256-K block stagger_k(it) - (k_tail != 0) from k0. (Lambdas
    // capture by value: by-reference captures put kernel arguments on the stack under gfx1250-strict.)
    const bool is_b  = (wid & 1) != 0;
    const int sr_w   = is_b ? sr_b : sr_a;
    const bool back  = k_tail != 0;
    auto make_part = [=](bool scales, int part, int nparts, int kb0, int kh) {
        TdmPart t = make_tdm_part<TRANSA, TRANSB, 256, 256>(A, B, scale_A, scale_B, M, N, K, m_tile, n_tile, kb0, kh,
                                                            lds0, is_b, scales, part, nparts);
        t.gaddr = t.src - (back ? t.step : 0);
        return t;
    };
    auto make_sws = [=](int part, int ng, int kb0, int kg) {
        TdmPart t = make_tdm_sws(scale_A, scale_B, M, N, m_tile, n_tile, kb0, lds0, is_b, part, ng, sr_w, kg);
        t.gaddr = t.src - (back ? t.step : 0);
        return t;
    };
    const bool sc_cw   = (wid & 1) ? B_CW : A_CW;  // this wave's operand has compact columnwise scales
    const TdmPart t_op = make_part(false, wid >> 1, 2, k0, BLOCK_K);
    const TdmPart t_sc = sc_cw ? make_part(true, wid >> 1, 2, k0, BLOCK_K) : make_sws(wid >> 1, 1, k0, 2);

    kittens::rt_fl<FR * 16, FR * 16, kittens::col_l, kittens::rt_16x16_s> acc;
    kittens::zero(acc);

    {
        // Block 0 (the partial block if any: K extent k_head from k_h0, 128-K groups ceil(k_head / 128)).
        const TdmPart t_h = wid < 2 ? make_part(false, 0, 1, k_h0, k_head)
                            : sc_cw  ? make_part(true, 0, 1, k_h0, k_head)
                                     : make_sws(0, 2, k_h0, (k_head + 127) / 128);
        tdm_load(t_h.cnt[0], t_h.lds, t_h.src, t_h.g1[0], t_h.g2, t_h.g3[0]);
    }
    kittens::sync::wait_tdm<0>();
    kittens::sched::compiler_fence();
    kittens::sync::sync();
    kittens::sched::compiler_fence();
    tdm_block(t_op, t_sc, 1, 1, k_iters > 1, su, k_iters);
    kittens::sched::compiler_fence();

    uint32_t a_st[STAGES];
    uint32_t b_st[STAGES];
#pragma unroll
    for (int st = 0; st < STAGES; st++) {
        // K-major: row s, 16 K bytes at 16 * h; MN-major (tr8): K row 8 * h + tr_row, 8 bytes at tr_col
        const int tr_row = (s & 3) + 4 * (s >> 3);
        const int tr_col = 8 * ((s >> 2) & 1);
        a_st[st] = lds0 + (A_MN ? (8 * h + tr_row) * OP_LD + m0 + tr_col : (m0 + s) * OP_LD + 16 * h) + st * OP_STG;
        b_st[st] = lds0 + OFF_B + (B_MN ? (8 * h + tr_row) * OP_LD + n0 + tr_col : (n0 + s) * OP_LD + 16 * h) +
                   st * OP_STG;
        kittens::sched::own_vgpr(a_st[st]);
        kittens::sched::own_vgpr(b_st[st]);
    }
    // Scale bases for row pairs p even / odd (+128 B): every scale load offset (stage, group 1024 B, 256 * (p / 2))
    // is a multiple of 256 B, so loads pair into ds_load_2addr_stride64_b32 with no address VALU.
    uint32_t sa_base[2];
    uint32_t sb_base[2];
#pragma unroll
    for (int e = 0; e < 2; e++) {
        // MN-major: columnwise scales [8 K groups][256 + 32], tr8 lane base (both K steps from one load)
        const int tr_row = (s & 3) + 4 * (s >> 3);
        const int tr_col = 8 * ((s >> 2) & 1);
        sa_base[e] = lds0 + OFF_SA + (A_CW ? tr_row * (256 + 32) + m0 + 16 * h + tr_col : (m0 + lane) * 4 + e * 128);
        sb_base[e] = lds0 + OFF_SB + (B_CW ? tr_row * (256 + 32) + n0 + 16 * h + tr_col : (n0 + lane) * 4 + e * 128);
        kittens::sched::own_vgpr(sa_base[e]);
        kittens::sched::own_vgpr(sb_base[e]);
    }

    kittens::rt_ring<FragT, 2 * FR> fa;
    kittens::rt_ring<FragT, FR + 4> fb;
    int sca[K_STEPS][FR / 2];
    int scb[K_STEPS][FR / 2];
    auto load_scales = [&](int st, int ks) {
#pragma unroll
        for (int p = 0; p < FR / 2; p++) {
            if constexpr (A_CW) {
                sca[ks][p] = kittens::load_lds_scale_tr(sa_base[0] + st * SC_STG + p * 32)[ks];
            } else {
                sca[ks][p] = kittens::load_lds_scale_step(sa_base[p % 2] + st * SC_STG + ks * 1024 + p / 2 * 256, 0);
            }
            if constexpr (B_CW) {
                scb[ks][p] = kittens::load_lds_scale_tr(sb_base[0] + st * SC_STG + p * 32)[ks];
            } else {
                scb[ks][p] = kittens::load_lds_scale_step(sb_base[p % 2] + st * SC_STG + ks * 1024 + p / 2 * 256, 0);
            }
        }
    };
    // Prologue: step 0 of block 0 in phase 3's order (the loop head then merges equal s_wait_dscnt states).
    static_for<MMAS>([&](auto P) {
        constexpr Ev ev = load_at(decltype(P)::value);
        if constexpr (ev.kind == A_NXT) {
            load_frag<A_MN, OP_LD>(fa.template slot<ev.idx>(), a_st[0], ev.idx, 0);
        } else if constexpr (ev.kind == B_NXT) {
            load_frag<B_MN, OP_LD>(fb.template slot<ev.idx>(), b_st[0], ev.idx, 0);
        } else if constexpr (ev.kind == SC_NXT) {
            load_scales(0, 0);
        }
    });
    kittens::sched::compiler_fence();

    // Block i lives in stage i % 2. Barrier 1 of tile i follows wait_ds<0>, so every read of stage i % 2 is done
    // before block i + 2 is issued into it (WAR). Barrier 2 follows each wave's wait_tdm<2> (only block i + 2's pair may
    // be in flight, so block i + 1 has landed), and phase 3 reads stage (i + 1) % 2 after it (RAW).
    for (int kb = 0; kb < k_iters; kb += 2) {
        static_for<2>([&](auto PAR) {
            constexpr int par = decltype(PAR)::value;
            if (par == 1 && kb + 1 >= k_iters) {
                return;
            }
            const int it = kb + par;
            static_for<MMAS>([&](auto P) {
                constexpr int p  = decltype(P)::value;
                constexpr int ks = p / 64;
                constexpr int b  = p % 64 / FR;
                constexpr int a  = p % FR;
                kittens::mma_mx_run_b<FMT_A, FMT_B, FR, a, b % 2>(acc.tiles[a][b], fa.template slot<ks * FR + a>(),
                                                      fb.template slot<b_slot(ks, b)>(), sca[ks][a / 2],
                                                      scb[ks][b / 2]);
                kittens::sched::compiler_fence();
                if constexpr (p == P1) {
                    kittens::sync::wait_ds<0>();
                    kittens::sched::compiler_fence();
                    kittens::sync::sync();
                    kittens::sched::compiler_fence();
                    tdm_block(t_op, t_sc, it + 2, par, it + 2 < k_iters, su, k_iters);
                    kittens::sched::compiler_fence();
                }
                if constexpr (p == P2) {
                    kittens::sync::wait_tdm<2>();
                    kittens::sched::compiler_fence();
                    kittens::sync::sync();
                    kittens::sched::compiler_fence();
                }
                constexpr Ev ev = load_at(p);
                if constexpr (ev.kind == A_CUR) {
                    load_frag<A_MN, OP_LD>(fa.template slot<FR + ev.idx>(), a_st[par], ev.idx, 1);
                } else if constexpr (ev.kind == B_CUR) {
                    load_frag<B_MN, OP_LD>(fb.template slot<b_slot(1, ev.idx)>(), b_st[par], ev.idx, 1);
                } else if constexpr (ev.kind == A_NXT) {
                    load_frag<A_MN, OP_LD>(fa.template slot<ev.idx>(), a_st[par ^ 1], ev.idx, 0);
                } else if constexpr (ev.kind == B_NXT) {
                    load_frag<B_MN, OP_LD>(fb.template slot<ev.idx>(), b_st[par ^ 1], ev.idx, 0);
                } else if constexpr (ev.kind == SC_CUR) {
                    load_scales(par, 1);
                } else if constexpr (ev.kind == SC_NXT) {
                    load_scales(par ^ 1, 0);
                }
                if constexpr (ev.kind != NONE) {
                    // B slots read by the last GUARD WMMAs stay live past this load (no full va_vdst wait); an A slot
                    // only after the last read of its K step (pinning all of them spills).
                    static_for<GUARD>([&](auto Q) {
                        constexpr int q  = (p - GUARD + 1 + decltype(Q)::value + MMAS) % MMAS;
                        constexpr int qk = q / 64;
                        keep_live(fb.template slot<b_slot(qk, q % 64 / FR)>());
                        if constexpr (q % 64 >= 64 - FR) {
                            keep_live(fa.template slot<qk * FR + q % FR>());
                        }
                    });
                }
                kittens::sched::compiler_fence();
            });
        });
    }

    const int row0  = m0 + 8 * h;
    const int col0  = n0 + s;
    const bool edge = (m_tile + 1) * 256 > M || (n_tile + 1) * 256 > N || M % 8 != 0;
    if constexpr (EPILOGUE == GemmEpilogue::SPLIT_K) {
        float *d = static_cast<float *>(D) + size_t(n_tile) * 256 * M + size_t(m_tile) * 256;
#pragma unroll
        for (int i = 0; i < FR; i++) {
#pragma unroll
            for (int j = 0; j < FR; j++) {
                const int row = row0 + i * 16;
                const int col = col0 + j * 16;
                if (!edge || (row < M - m_tile * 256 && col < N - n_tile * 256)) {
                    *reinterpret_cast<v8f *>(d + size_t(col) * M + row) =
                        *reinterpret_cast<const v8f *>(acc.tiles[i][j].data);
                }
            }
        }
        return;
    }

    using StT =
        std::conditional_t<EPILOGUE == GemmEpilogue::DEFAULT && !ACCUMULATE && sizeof(OutT) == 2, OutT, float>;
    kittens::sync::wait_tdm<0>();
    kittens::sync::wait_ds<0>();
    kittens::sync::sync();
    // Plain (bf16 / fp16) staging: alpha applied before the one rounding (no PLAIN_ALPHA epilogue); NN / NT always,
    // TN only for alpha != 1 (a uniform branch: the alpha == 1 loop is the unscaled one).
    auto stage = [&](auto SCALE) {
#pragma unroll
        for (int i = 0; i < FR; i++) {
#pragma unroll
            for (int j = 0; j < FR; j++) {
                const uint32_t addr =
                    lds0 + (col0 + j * 16) * (256 * sizeof(StT) + 16) + (row0 + i * 16) * sizeof(StT);
                v8f v = *reinterpret_cast<const v8f *>(acc.tiles[i][j].data);
                if constexpr (decltype(SCALE)::value) {
                    v = v * alpha;
                }
                *lds_ptr<vec8<StT>>(addr) = __builtin_convertvector(v, vec8<StT>);
            }
        }
    };
    if (!std::is_same_v<StT, float> && (!TRANSA || alpha != 1.f)) {
        stage(std::bool_constant<!std::is_same_v<StT, float>>{});
    } else {
        stage(std::false_type{});
    }
    kittens::sync::wait_ds<0>();
    kittens::sync::sync();
    OutT *d            = static_cast<OutT *>(D);
    const AuxT *bias_t = static_cast<const AuxT *>(bias);
    AuxT *aux_t        = static_cast<AuxT *>(aux);
    if (edge) {
        gemm_epilogue<256, 256, StT, EPILOGUE, ACCUMULATE, OutT, AuxT, false, true, THREADS>(
            lds0, d, bias_t, aux_t, alpha, beta, M, N, m_tile, n_tile);
    } else {
        if constexpr (EPILOGUE == GemmEpilogue::DEFAULT && !ACCUMULATE && std::is_same_v<StT, OutT> &&
                      sizeof(OutT) == 2) {
            if (M < (1 << 23)) {
                w4_copy_out<THREADS, 256 * sizeof(StT) + 16>(lds0, d, M, m_tile, n_tile);
                return;
            }
        }
        gemm_epilogue<256, 256, StT, EPILOGUE, ACCUMULATE, OutT, AuxT, false, false, THREADS>(
            lds0, d, bias_t, aux_t, alpha, beta, M, N, m_tile, n_tile);
    }
}

// Compact row-major scales [rows][ld] (ld = K/32 rounded up to 4) -> group-major [ld / 4][sr][4 B], both operands in
// one launch (blockIdx.z = operand); a block moves 64 rows x 16 groups through LDS (64-byte row reads, 256-byte group
// writes). Rows rows..sr-1 get E8M0 1.0 (never read: the GEMM's TDM zero-fills rows beyond M / N), and so do the
// padding bytes k32 .. ld - 1 of the last group (K % 128 != 0: the 4-wave kernel reads them against zero data, so
// they must not be NaN, whatever the compact tensor's padding holds).
__global__ void __launch_bounds__(256) swizzle_scales_kernel(const uint8_t *in_a, uint32_t *out_a, int rows_a,
                                                             int sr_a, const uint8_t *in_b, uint32_t *out_b,
                                                             int rows_b, int sr_b, int ld, int groups, int k32) {
    const bool zb     = blockIdx.z != 0;
    const uint8_t *in = zb ? in_b : in_a;
    uint32_t *out     = zb ? out_b : out_a;
    const int rows    = zb ? rows_b : rows_a;
    const int sr      = zb ? sr_b : sr_a;
    const int r0      = blockIdx.x * 64;
    const int g0      = blockIdx.y * 16;
    if (r0 >= sr) {
        return;
    }
    __shared__ uint32_t t[64][17];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int idx = threadIdx.x + 256 * i;
        const int rr  = idx / 16;
        const int gg  = idx % 16;
        const int r   = r0 + rr;
        const int g   = g0 + gg;
        uint32_t v = 0x7f7f7f7fu;
        if (r < rows && g < groups) {
            v = *reinterpret_cast<const uint32_t *>(in + size_t(r) * ld + 4 * g);
            const int valid = k32 - 4 * g;  // scale bytes of this group inside K (>= 1)
            if (valid < 4) {
                const uint32_t keep = (1u << (8 * valid)) - 1u;
                v = (v & keep) | (0x7f7f7f7fu & ~keep);
            }
        }
        t[rr][gg] = v;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int idx = threadIdx.x + 256 * i;
        const int gg  = idx / 64;
        const int rr  = idx % 64;
        if (g0 + gg < groups && r0 + rr < sr) {
            out[size_t(g0 + gg) * sr + r0 + rr] = t[rr][gg];
        }
    }
}

// Compact columnwise scales of an MN-major operand [k32][rows] -> group-major [ceil(k32 / 4)][sr][4 B] (TE's
// GEMM-swizzled columnwise layout, what the MN_SW kernels read). One 4-byte group word per thread; rows >= rows and
// k >= k32 get E8M0 1.0. Used only for NT with one operand's scales swizzled and the other's compact.
__global__ void __launch_bounds__(256) swizzle_cw_scales_kernel(const uint8_t *in, uint32_t *out, int rows, int sr,
                                                                int k32) {
    const size_t i     = size_t(blockIdx.x) * 256 + threadIdx.x;
    const int groups   = (k32 + 3) / 4;
    if (i >= size_t(sr) * groups) {
        return;
    }
    const int r = int(i % sr);
    const int g = int(i / sr);
    uint32_t v  = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int k = 4 * g + j;
        v |= uint32_t(r < rows && k < k32 ? in[size_t(k) * rows + r] : 0x7f) << (8 * j);
    }
    out[i] = v;
}

// gfx1250 GEMM-swizzled MX scales ([K/128][pitch][4 B]: TE swizzle_scaling_factors_mx / optimize_for_gemm quantizers)
// -> the compact layouts the HipKittens GEMMs read: K-major operand (row-wise) [rows][ld] with ld = K/32 rounded up to
// 4, MN-major operand (column-wise) [K/32][rows]. One scale byte per thread; ld padding is pre-filled (E8M0 1.0).
__global__ void __launch_bounds__(256) unswizzle_scales_kernel(const uint8_t *in, uint8_t *out, int rows, int pitch,
                                                               int k32, int ld, bool kmajor) {
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= size_t(rows) * k32) {
        return;
    }
    const int r = kmajor ? int(i / k32) : int(i % rows);
    const int k = kmajor ? int(i % k32) : int(i / rows);
    out[kmajor ? size_t(r) * ld + k : size_t(k) * rows + r] = in[(size_t(k / 4) * pitch + r) * 4 + k % 4];
}

}  // namespace w4

template <bool TRANSA, bool TRANSB, int FMT_A, int FMT_B, GemmEpilogue EPILOGUE, bool ACCUMULATE, typename OutT,
          typename AuxT, bool MN_SW>
static void launch_w4(const MXFP8GemmArgs &args, void *d, int splits, const GemmPlan &w4) {
    const auto kernel = w4::w4_gemm_kernel<TRANSA, TRANSB, FMT_A, FMT_B, EPILOGUE, ACCUMULATE, OutT, AuxT, MN_SW>;
    hipFuncSetAttribute(reinterpret_cast<const void *>(kernel), hipFuncAttributeMaxDynamicSharedMemorySize, w4::LDS);
    hipLaunchKernelGGL(kernel, dim3(kittens::ceil_div(args.M, 256), kittens::ceil_div(args.N, 256), splits),
                       dim3(w4::THREADS), w4::LDS, args.stream, static_cast<const uint8_t *>(args.A),
                       static_cast<const uint8_t *>(args.B), static_cast<const uint8_t *>(w4.w4_scale_a),
                       static_cast<const uint8_t *>(w4.w4_scale_b), d, args.bias, args.aux_gelu, args.alpha, args.beta,
                       args.M, args.N, args.K, w4.w4_sr_a, w4.w4_sr_b);
}

// 256x256: the plan's 4-wave path (w4; TN / NN / NT DEFAULT / SPLIT_K / BIAS / GELU; K-major scales group-major,
// MN-major ones columnwise compact or, w4_mn_sw, group-major); 256x128 / 128x128: w4tm (DEFAULT / SPLIT_K, compact
// scales as given). false: nothing launched.
template <bool TRANSA, bool TRANSB, int FMT_A, int FMT_B, GemmEpilogue EPILOGUE, bool ACCUMULATE, typename OutT,
          typename AuxT, int BLOCK_ROW = 256, int BLOCK_COL = 256>
static bool launch_gemm(const MXFP8GemmArgs &args, void *d, int splits, const GemmPlan &plan) {
    static_assert(!(TRANSA && TRANSB), "TN / NN / NT only");
    if constexpr (BLOCK_ROW == 256 && BLOCK_COL == 256) {
        static_assert(EPILOGUE == GemmEpilogue::DEFAULT || EPILOGUE == GemmEpilogue::SPLIT_K ||
                      EPILOGUE == GemmEpilogue::BIAS || EPILOGUE == GemmEpilogue::GELU_AUX ||
                      EPILOGUE == GemmEpilogue::GELU_AUX_BIAS);
        if (!plan.w4) {
            return false;
        }
        if constexpr (!TRANSA || TRANSB) {
            if (plan.w4_mn_sw) {
                launch_w4<TRANSA, TRANSB, FMT_A, FMT_B, EPILOGUE, ACCUMULATE, OutT, AuxT, true>(args, d, splits, plan);
                return true;
            }
        }
        launch_w4<TRANSA, TRANSB, FMT_A, FMT_B, EPILOGUE, ACCUMULATE, OutT, AuxT, false>(args, d, splits, plan);
    } else {
        static_assert(EPILOGUE == GemmEpilogue::DEFAULT || EPILOGUE == GemmEpilogue::SPLIT_K);
        constexpr int FM  = BLOCK_ROW / 32;
        constexpr int FN  = BLOCK_COL / 32;
        using CFG         = W4tmCfg<TRANSA, TRANSB, FM, FN, EPILOGUE, ACCUMULATE, OutT>;
        const auto kernel = w4tm_gemm_kernel<TRANSA, TRANSB, FMT_A, FMT_B, EPILOGUE, ACCUMULATE, OutT, AuxT, FM, FN>;
        hipFuncSetAttribute(reinterpret_cast<const void *>(kernel), hipFuncAttributeMaxDynamicSharedMemorySize,
                            CFG::LDS);
        hipLaunchKernelGGL(kernel,
                           dim3(kittens::ceil_div(args.M, BLOCK_ROW), kittens::ceil_div(args.N, BLOCK_COL), splits),
                           dim3(w4tm::THREADS), CFG::LDS, args.stream, static_cast<const uint8_t *>(args.A),
                           static_cast<const uint8_t *>(args.B), static_cast<const uint8_t *>(args.scale_A),
                           static_cast<const uint8_t *>(args.scale_B), d, args.bias, args.aux_gelu, args.alpha,
                           args.beta, args.M, args.N, args.K);
    }
    return true;
}

template <bool TRANSA, bool TRANSB, int FMT_A, int FMT_B, bool ACCUMULATE, int BM, int BN>
static bool dispatch_default(const MXFP8GemmArgs &args, const GemmPlan &plan) {
    if (plan.splits > 1) {
        if (!launch_gemm<TRANSA, TRANSB, FMT_A, FMT_B, GemmEpilogue::SPLIT_K, false, float, float, BM, BN>(
                args, plan.workspace, plan.splits, plan)) {
            return false;
        }
        if (args.out_dtype == KITTENS_FLOAT32) {
            launch_reduce<float>(args, plan.workspace, plan.splits);
        } else if (args.out_dtype == KITTENS_FLOAT16) {
            launch_reduce<_Float16>(args, plan.workspace, plan.splits);
        } else {
            launch_reduce<__bf16>(args, plan.workspace, plan.splits);
        }
        return true;
    }
    switch (args.out_dtype) {
    case KITTENS_FLOAT32:
        return launch_gemm<TRANSA, TRANSB, FMT_A, FMT_B, GemmEpilogue::DEFAULT, ACCUMULATE, float, float, BM, BN>(
            args, args.C, 1, plan);
    case KITTENS_FLOAT16:
        return launch_gemm<TRANSA, TRANSB, FMT_A, FMT_B, GemmEpilogue::DEFAULT, ACCUMULATE, _Float16, _Float16, BM, BN>(
            args, args.C, 1, plan);
    case KITTENS_BFLOAT16:
        return launch_gemm<TRANSA, TRANSB, FMT_A, FMT_B, GemmEpilogue::DEFAULT, ACCUMULATE, __bf16, __bf16, BM, BN>(
            args, args.C, 1, plan);
    }
    return false;
}

template <bool TRANSA, bool TRANSB, int FMT_A, int FMT_B, bool ACCUMULATE>
static bool dispatch_gemm(const MXFP8GemmArgs &args, const GemmPlan &plan) {
    switch (plan.epilogue) {
    case GemmEpilogue::DEFAULT:
        if (plan.bn == 256) {
            return dispatch_default<TRANSA, TRANSB, FMT_A, FMT_B, ACCUMULATE, 256, 256>(args, plan);
        }
        if (plan.bm == 256) {
            return dispatch_default<TRANSA, TRANSB, FMT_A, FMT_B, ACCUMULATE, 256, 128>(args, plan);
        }
        return dispatch_default<TRANSA, TRANSB, FMT_A, FMT_B, ACCUMULATE, 128, 128>(args, plan);
    case GemmEpilogue::BIAS:
        if constexpr (TRANSA || !ACCUMULATE) {
            if (args.out_dtype == KITTENS_FLOAT32 && args.bias_dtype == KITTENS_FLOAT32) {
                return launch_gemm<TRANSA, TRANSB, FMT_A, FMT_B, GemmEpilogue::BIAS, ACCUMULATE, float, float>(
                    args, args.C, 1, plan);
            }
            if (args.out_dtype == KITTENS_FLOAT32 && args.bias_dtype == KITTENS_BFLOAT16) {
                return launch_gemm<TRANSA, TRANSB, FMT_A, FMT_B, GemmEpilogue::BIAS, ACCUMULATE, float, __bf16>(
                    args, args.C, 1, plan);
            }
            if (args.out_dtype == KITTENS_FLOAT16 && args.bias_dtype == KITTENS_FLOAT16) {
                return launch_gemm<TRANSA, TRANSB, FMT_A, FMT_B, GemmEpilogue::BIAS, ACCUMULATE, _Float16, _Float16>(
                    args, args.C, 1, plan);
            }
            if (args.out_dtype == KITTENS_BFLOAT16 && args.bias_dtype == KITTENS_BFLOAT16) {
                return launch_gemm<TRANSA, TRANSB, FMT_A, FMT_B, GemmEpilogue::BIAS, ACCUMULATE, __bf16, __bf16>(
                    args, args.C, 1, plan);
            }
        }
        return false;
    case GemmEpilogue::GELU_AUX:
        if constexpr (TRANSA && !ACCUMULATE) {
            if (args.aux_dtype != KITTENS_BFLOAT16) {
                return false;
            }
            switch (args.out_dtype) {
            case KITTENS_FLOAT32:
                return launch_gemm<TRANSA, TRANSB, FMT_A, FMT_B, GemmEpilogue::GELU_AUX, ACCUMULATE, float, __bf16>(
                    args, args.C, 1, plan);
            case KITTENS_FLOAT16:
                return launch_gemm<TRANSA, TRANSB, FMT_A, FMT_B, GemmEpilogue::GELU_AUX, ACCUMULATE, _Float16, __bf16>(
                    args, args.C, 1, plan);
            case KITTENS_BFLOAT16:
                return launch_gemm<TRANSA, TRANSB, FMT_A, FMT_B, GemmEpilogue::GELU_AUX, ACCUMULATE, __bf16, __bf16>(
                    args, args.C, 1, plan);
            }
        }
        return false;
    case GemmEpilogue::GELU_AUX_BIAS:
        if constexpr (TRANSA && !ACCUMULATE) {
            if (args.out_dtype == KITTENS_FLOAT32 && args.bias_dtype == KITTENS_BFLOAT16) {
                return launch_gemm<TRANSA, TRANSB, FMT_A, FMT_B, GemmEpilogue::GELU_AUX_BIAS, ACCUMULATE,
                                   float, __bf16>(args, args.C, 1, plan);
            }
            if (args.out_dtype == KITTENS_FLOAT16 && args.bias_dtype == KITTENS_FLOAT16) {
                return launch_gemm<TRANSA, TRANSB, FMT_A, FMT_B, GemmEpilogue::GELU_AUX_BIAS, ACCUMULATE,
                                   _Float16, _Float16>(args, args.C, 1, plan);
            }
            if (args.out_dtype == KITTENS_BFLOAT16 && args.bias_dtype == KITTENS_BFLOAT16) {
                return launch_gemm<TRANSA, TRANSB, FMT_A, FMT_B, GemmEpilogue::GELU_AUX_BIAS, ACCUMULATE,
                                   __bf16, __bf16>(args, args.C, 1, plan);
            }
        }
        return false;
    default:
        return false;
    }
}

template <bool TRANSA, bool TRANSB>
static bool mxfp8_gemm_impl(const MXFP8GemmArgs &args, const GemmPlan &plan) {
    const bool accumulate = args.beta != 0.f;
    const bool a_fp8      = fp8_code(static_cast<KittensDType>(args.a_dtype)) != 0;
    const bool b_fp8      = fp8_code(static_cast<KittensDType>(args.b_dtype)) != 0;
    bool ok = false;
    KITTENS_BOOL_SWITCH(a_fp8, FMT_A,
        KITTENS_BOOL_SWITCH(b_fp8, FMT_B,
            KITTENS_BOOL_SWITCH(accumulate, ACCUMULATE,
                ok = dispatch_gemm<TRANSA, TRANSB, FMT_A, FMT_B, ACCUMULATE>(args, plan);
    ))) // NOLINT(*)
    return ok;
}

// 4-wave plan of a 256x256 GEMM (any size, K % 32 == 0, scale format): K-major operands' scales group-major (as given
// when swizzled, else swizzled here, A and B in one launch), MN-major operands' scales as given: compact columnwise
// (MN_SW false) or group-major (MN_SW true; NT with one operand swizzled and the other compact: the compact one is
// swizzled here). Buffers: the workspace after the split-K partials, else a stream-ordered temporary (*temp).
// false: no memory (plan unchanged).
static bool plan_w4_all(const MXFP8GemmArgs &args, const MXFP8GemmArgs &in, GemmPlan &plan, void **temp) {
    const bool a_k    = args.transa;   // A K-major (rowwise scales)
    const bool b_k    = !args.transb;  // B K-major
    const bool a_sw   = in.a_swizzled;
    const bool b_sw   = in.b_swizzled;
    const bool mn_sw  = (!a_k && a_sw) || (!b_k && b_sw);
    const int k32     = args.K / 32;
    const int ld      = (k32 + 3) / 4 * 4;
    const int groups  = ld / 4;
    const int sr_a    = kittens::ceil_div(args.M, 128) * 128;
    const int sr_b    = kittens::ceil_div(args.N, 128) * 128;
    // operands whose scales this call converts to group-major: K-major compact, or (MN_SW) MN-major compact
    const bool cv_a   = !a_sw && (a_k || mn_sw);
    const bool cv_b   = !b_sw && (b_k || mn_sw);
    const size_t bytes_a = cv_a ? (size_t(groups) * sr_a * 4 + WS_ALIGN - 1) / WS_ALIGN * WS_ALIGN : 0;
    const size_t need    = bytes_a + (cv_b ? size_t(groups) * sr_b * 4 : 0);
    uint8_t *buf = nullptr;
    if (need > 0) {
        const size_t used = plan.splits > 1 ? size_t(plan.splits) * args.M * args.N * sizeof(float) : 0;
        if (plan.workspace_size >= used + need + WS_ALIGN) {
            buf = static_cast<uint8_t *>(plan.workspace) + (used + WS_ALIGN - 1) / WS_ALIGN * WS_ALIGN;
        } else if (hipMallocAsync(temp, need, args.stream) == hipSuccess) {
            buf = static_cast<uint8_t *>(*temp);
        } else {
            *temp = nullptr;
            return false;
        }
    }
    uint32_t *oa = reinterpret_cast<uint32_t *>(buf);
    uint32_t *ob = reinterpret_cast<uint32_t *>(buf + bytes_a);
    const auto *sa = static_cast<const uint8_t *>(args.scale_A);
    const auto *sb = static_cast<const uint8_t *>(args.scale_B);
    const bool rw_a = cv_a && a_k;  // rowwise compact -> group-major (swizzle_scales_kernel)
    const bool rw_b = cv_b && b_k;
    if (rw_a && rw_b) {
        hipLaunchKernelGGL(w4::swizzle_scales_kernel, dim3((std::max(sr_a, sr_b) + 63) / 64, (groups + 15) / 16, 2),
                           dim3(256), 0, args.stream, sa, oa, args.M, sr_a, sb, ob, args.N, sr_b, ld, groups, k32);
    } else if (rw_a || rw_b) {
        const uint8_t *src = rw_a ? sa : sb;
        uint32_t *dst      = rw_a ? oa : ob;
        const int rows     = rw_a ? args.M : args.N;
        const int sr       = rw_a ? sr_a : sr_b;
        hipLaunchKernelGGL(w4::swizzle_scales_kernel, dim3((sr + 63) / 64, (groups + 15) / 16, 1), dim3(256), 0,
                           args.stream, src, dst, rows, sr, src, dst, rows, sr, ld, groups, k32);
    }
    if (cv_a && !a_k) {
        hipLaunchKernelGGL(w4::swizzle_cw_scales_kernel, dim3((size_t(sr_a) * groups + 255) / 256), dim3(256), 0,
                           args.stream, sa, oa, args.M, sr_a, k32);
    }
    if (cv_b && !b_k) {
        hipLaunchKernelGGL(w4::swizzle_cw_scales_kernel, dim3((size_t(sr_b) * groups + 255) / 256), dim3(256), 0,
                           args.stream, sb, ob, args.N, sr_b, k32);
    }
    plan.w4         = true;
    plan.w4_mn_sw   = mn_sw;
    plan.w4_scale_a = cv_a ? static_cast<const void *>(oa) : args.scale_A;
    plan.w4_scale_b = cv_b ? static_cast<const void *>(ob) : args.scale_B;
    // group-major pitch: given (TE's scale tensor rows), else rows rounded up to 128; unused for columnwise compact
    plan.w4_sr_a = cv_a ? sr_a : a_sw ? (in.scale_a_pitch > 0 ? in.scale_a_pitch : sr_a) : 0;
    plan.w4_sr_b = cv_b ? sr_b : b_sw ? (in.scale_b_pitch > 0 ? in.scale_b_pitch : sr_b) : 0;
    return true;
}

// DEFAULT GEMMs: the MX_TILES tile x split (1-4, 6, 8 up to the tile's max_split; every split >= 1 K block,
// partials within the workspace) with the least modelled busiest-CU time; ties keep the earlier candidate.
// swz_rows: rows of compact K-major scales a 256x256 plan converts in the call.
static void plan_tile(const MXFP8GemmArgs &args, int swz_rows, GemmPlan *plan) {
    const int M          = args.M;
    const int N          = args.N;
    const int cu         = std::max(args.cu_count, 1);
    const int nb         = kittens::ceil_div(args.K, BLOCK_K);
    const size_t part    = size_t(M) * N * sizeof(float);
    const int max_splits = M % 8 == 0 ? int(std::min<size_t>(plan->workspace_size / part, MAX_SPLITS)) : 1;
    const int ts[6]      = {1, 2, 3, 4, 6, 8};
    double best = 0;
    for (const MxTile &c : MX_TILES) {
        for (int s : ts) {
            if (s > c.max_split || (s > 1 && (s > args.K / BLOCK_K || s > max_splits))) {
                continue;
            }
            const double wgs = double(kittens::ceil_div(M, c.bm)) * kittens::ceil_div(N, c.bn) * s;
            const int kb     = kittens::ceil_div(nb, s);
            auto wg_time        = [&](double act) { return kb * std::max(c.tc, c.tb * act) + c.f; };
            const double rounds = std::ceil(wgs / cu);
            const double last   = wgs - (rounds - 1) * cu;
            double time         = (rounds - 1) * wg_time(1.0) + wg_time(last / cu);
            if (s > 1) {
                time += MX_SA * s * double(M) * N / cu + MX_SB;
            }
            if (c.bm == 256 && c.bn == 256 && swz_rows > 0) {
                time += MX_SW0 + MX_SW1 * double(swz_rows) * args.K / 32 / 1e6;
            }
            if (best == 0 || time < best) {
                best         = time;
                plan->bm     = c.bm;
                plan->bn     = c.bn;
                plan->splits = s;
            }
        }
    }
}

class MXFP8GemmCdna5 final : public MXFP8GemmBackend {
 public:
    bool gemm(const MXFP8GemmArgs &in) override {
        const bool a_sw = in.a_swizzled;
        const bool b_sw = in.b_swizzled;
        // High-precision output only (an FP8 D would need scale / amax handling, and the split-K reduce writes
        // 2-byte values): FP8 D stays with hipBLASLt.
        const bool out_ok = in.out_dtype == KITTENS_FLOAT32 || in.out_dtype == KITTENS_FLOAT16 ||
                            in.out_dtype == KITTENS_BFLOAT16;
        if (!out_ok || (in.transa && in.transb) || in.M <= 0 || in.N <= 0 || in.K <= 0 ||
            in.M % 4 != 0 || in.N % 4 != 0 || in.K % 32 != 0 ||
            (in.grad && (in.bias != nullptr || in.aux_gelu != nullptr))) {
            return false;
        }
        MXFP8GemmArgs args = in;  // scale pointers become compact copies when a swizzled operand is unswizzled
        const uintptr_t ptrs = reinterpret_cast<uintptr_t>(args.A) | reinterpret_cast<uintptr_t>(args.B) |
                               reinterpret_cast<uintptr_t>(args.C) | reinterpret_cast<uintptr_t>(args.scale_A) |
                               reinterpret_cast<uintptr_t>(args.scale_B) | reinterpret_cast<uintptr_t>(args.bias) |
                               reinterpret_cast<uintptr_t>(args.aux_gelu);
        if (ptrs % 16 != 0) {
            return false;
        }

        GemmPlan plan;
        if (!plan_gemm(args, &plan)) {
            return false;
        }
        const bool tn = args.transa && !args.transb;
        if (plan.epilogue == GemmEpilogue::DEFAULT) {
            plan_tile(args, (args.transa && !a_sw ? args.M : 0) + (!args.transb && !b_sw ? args.N : 0), &plan);
        }
        void *temp  = nullptr;
        void *temp2 = nullptr;
        auto free_temps = [&] {
            if (temp != nullptr) {
                hipFreeAsync(temp, args.stream);
            }
            if (temp2 != nullptr) {
                hipFreeAsync(temp2, args.stream);
            }
        };
        if (plan.bm == 256 && plan.bn == 256) {
            // w4: scales as it reads them (group-major, or columnwise compact for MN-major operands); no memory for
            // a conversion: declined
            if (!plan_w4_all(args, in, plan, &temp)) {
                return false;
            }
        } else if (a_sw || b_sw) {
            // w4tm reads compact scales: unswizzle the swizzled operand(s) into a stream-ordered temporary (K-major
            // operand -> [rows][ld], MN-major -> [K/32][rows]).
            const int k32       = args.K / 32;
            const int ld        = (k32 + 3) / 4 * 4;
            const bool a_kmajor = args.transa;
            const bool b_kmajor = !args.transb;
            const size_t bytes_a =
                a_sw ? (size_t(args.M) * (a_kmajor ? ld : k32) + WS_ALIGN - 1) / WS_ALIGN * WS_ALIGN : 0;
            const size_t bytes_b = b_sw ? size_t(args.N) * (b_kmajor ? ld : k32) : 0;
            if (hipMallocAsync(&temp2, bytes_a + bytes_b, args.stream) != hipSuccess) {
                return false;
            }
            uint8_t *buf = static_cast<uint8_t *>(temp2);
            hipMemsetAsync(buf, 0x7f, bytes_a + bytes_b, args.stream);
            if (a_sw) {
                const int pa = in.scale_a_pitch > 0 ? in.scale_a_pitch : kittens::ceil_div(args.M, 128) * 128;
                hipLaunchKernelGGL(w4::unswizzle_scales_kernel, dim3((size_t(args.M) * k32 + 255) / 256), dim3(256), 0,
                                   args.stream, static_cast<const uint8_t *>(args.scale_A), buf, args.M, pa, k32, ld,
                                   a_kmajor);
                args.scale_A = buf;
            }
            if (b_sw) {
                const int pb = in.scale_b_pitch > 0 ? in.scale_b_pitch : kittens::ceil_div(args.N, 128) * 128;
                hipLaunchKernelGGL(w4::unswizzle_scales_kernel, dim3((size_t(args.N) * k32 + 255) / 256), dim3(256), 0,
                                   args.stream, static_cast<const uint8_t *>(args.scale_B), buf + bytes_a, args.N, pb,
                                   k32, ld, b_kmajor);
                args.scale_B = buf + bytes_a;
            }
        }
        const bool ok = tn                ? mxfp8_gemm_impl<true, false>(args, plan)
                        : args.transb     ? mxfp8_gemm_impl<false, true>(args, plan)
                                          : mxfp8_gemm_impl<false, false>(args, plan);
        free_temps();
        return ok;
    }

    bool grouped_gemm(const MXFP8GroupedGemmArgs &) override { return false; }
    bool grouped_wgrad(const MXFP8WgradArgs &) override { return false; }
};

}  // namespace te_kittens::cdna5::mxfp8

MXFP8GemmBackend *MXFP8GemmBackend::get_cdna5() {
    static te_kittens::cdna5::mxfp8::MXFP8GemmCdna5 impl;
    return &impl;
}
