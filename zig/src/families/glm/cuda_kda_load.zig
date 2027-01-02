//! KDA projection uploads: BF16, MXFP8, the mul1 checkpoint's fused qkv, and FITQ 2.0's separate q, k and v.
const std = @import("std");
const cuda = @import("cuda");
const formats = @import("cuda_formats.zig");
const projection = @import("cuda_proj.zig");
const kda_block = @import("cuda_kda_block.zig");
const mul1 = @import("cuda_mul1_load.zig");

/// weights.load's kda(i): [q | k | v | f_a | g_a | b], f_b/g_b by heads, o by columns, conv taps, A_log, dt_bias.
pub fn kda(L: anytype, i: u32) !kda_block.Layer {
    const c = &L.w.config;
    const h = L.w.share.kda;
    const dk = c.kda_dim;
    const all = c.kda_heads * dk;
    const has_mul1 = c.exl3_mul1;
    const mx = !has_mul1 and (try L.get("layers.{d}.self_attn.q_proj.weight", .{i})).dtype == .f8_e4m3; // FP4-Local's q, k, v and o
    if (!has_mul1) inline for (.{ "q", "k", "v" }) |x| try L.format("layers.{d}.self_attn." ++ x ++ "_proj", .{i}, if (mx) .mxfp8 else .bf16);
    const hr: [2]usize = .{ h.lo * dk, h.hi * dk }; // the rank's heads' rows
    var qkv: ?cuda.qmmf.Weight = null; // [q | k | v] as one lane weight, then the stack's bf16 rest
    const fused = has_mul1 and !c.fitq; // FITQ 2.0 stores q, k, v and their conv taps separately
    const heads: mul1.Span = .{ .lo = hr[0], .hi = hr[1] };
    const dims: mul1.Span = .{ .lo = 0, .hi = c.hidden };
    const qkv_mul1 = if (fused) try mul1.single(L, "layers.{d}.self_attn.qkv_proj", .{i}, c.hidden, 3 * all) else null;
    var qkv_fitq: [3]cuda.exl3.Weight = undefined;
    if (c.fitq) inline for (.{ "q", "k", "v" }, &qkv_fitq) |x, *w| {
        w.* = try mul1.cut(L, "layers.{d}.self_attn." ++ x ++ "_proj", .{i}, c.hidden, all, dims, heads);
        if (heads.len() != all) w.* = pinned(w.*, all);
    };
    if (mx) {
        const parts = [_]formats.Part{ .{ .rel = "self_attn.q_proj", .rows = hr }, .{ .rel = "self_attn.k_proj", .rows = hr }, .{ .rel = "self_attn.v_proj", .rows = hr } };
        qkv = (try formats.cutProj(L, L.prefix, i, &parts, &.{.mxfp8}, "layers.{d}.kda.qkv")).mxfp8;
    } else if (!has_mul1) inline for (.{ "q", "k", "v" }) |x| try L.rows(try L.get("layers.{d}.self_attn." ++ x ++ "_proj.weight", .{i}), hr[0], hr[1], all, .bf16);
    inline for (.{ "f_a", "g_a" }) |x| try L.whole(try L.get("layers.{d}.self_attn." ++ x ++ "_proj.weight", .{i}), .bf16);
    try L.rows(try L.get("layers.{d}.self_attn.b_proj.weight", .{i}), h.lo, h.hi, c.kda_heads, .bf16);
    const proj: kda_block.In = if (c.fitq) .{ .fitq_split = .{ .q = qkv_fitq[0], .k = qkv_fitq[1], .v = qkv_fitq[2], .rest = try L.put("layers.{d}.kda.rest", .{i}) } } else if (qkv_mul1) |q| .{ .exl3_split = .{ .qkv = q, .rest = try L.put("layers.{d}.kda.rest", .{i}) } } else if (qkv) |q| .{ .split = .{ .qkv = q, .rest = try L.put("layers.{d}.kda.rest", .{i}) } } else .{ .bf16 = try L.put("layers.{d}.kda.proj", .{i}) };
    try L.rows(try L.get("layers.{d}.self_attn.f_b_proj.weight", .{i}), h.lo * dk, h.hi * dk, all, .bf16);
    const fb = try L.put("layers.{d}.kda.fb", .{i});
    try L.rows(try L.get("layers.{d}.self_attn.g_b_proj.weight", .{i}), h.lo * dk, h.hi * dk, all, .bf16);
    const gb = try L.put("layers.{d}.kda.gb", .{i});
    if (fused) try L.whole(try L.get("layers.{d}.self_attn.conv1d.weight", .{i}), .f32) else inline for (.{ "q", "k", "v" }) |x| try L.rows(try L.get("layers.{d}.self_attn." ++ x ++ "_conv1d.weight", .{i}), h.lo * dk, h.hi * dk, all, .f32);
    const conv = try L.put("layers.{d}.kda.conv", .{i});
    try L.rows(try L.get("layers.{d}.self_attn.A_log", .{i}), h.lo, h.hi, c.kda_heads, .f32);
    const a_log = try L.put("layers.{d}.kda.a_log", .{i});
    try L.rows(try L.get("layers.{d}.self_attn.dt_bias", .{i}), h.lo * dk, h.hi * dk, all, .f32);
    const dt = try L.put("layers.{d}.kda.dt_bias", .{i});
    try L.whole(try L.get("layers.{d}.self_attn.o_norm.weight", .{i}), .bf16);
    const o_norm = try L.put("layers.{d}.kda.norm", .{i});
    const o: projection.Proj = if (has_mul1) .{ .exl3 = try mul1.cut(L, "layers.{d}.self_attn.o_proj", .{i}, all, c.hidden, heads, dims) } else try formats.cutProj(L, L.prefix, i, &.{.{ .rel = "self_attn.o_proj", .cols = hr }}, &.{ .bf16, .mxfp8 }, "layers.{d}.kda.o");
    return .{ .proj = proj, .fb = fb, .gb = gb, .o = o, .conv_w = conv, .a_log = a_log, .dt_bias = dt, .norm_w = o_norm, .eps = c.eps, .lower = c.lower_bound, .heads = h.len(), .dims = c.hidden };
}

/// A rank's columns of an `n`-wide weight, launched as the whole one plans, so each column keeps one rank's bits.
fn pinned(w: cuda.exl3.Weight, n: usize) cuda.exl3.Weight {
    var whole = w;
    whole.n = @intCast(n);
    const plan = cuda.exl3.planOf(whole);
    var out = w;
    out.sk, out.wk = .{ plan.sk, plan.wk };
    return out;
}

test "GLM FITQ: half of q's columns launch the whole matrix's plan, not their own" {
    const half: cuda.exl3.Weight = .{ .trellis = 0, .suh = 0, .svh = 0, .k = 4096, .n = 4096, .halves = cuda.exl3.fitq + 8, .codebook = .mul1, .stride_k = 0, .stride_nb = 0 };
    const own = cuda.exl3.planOf(half);
    const kept = cuda.exl3.planOf(pinned(half, 8192));
    try std.testing.expectEqual([2]u32{ 8, 4 }, [2]u32{ own.sk, own.wk });
    try std.testing.expectEqual([2]u32{ 1, 8 }, [2]u32{ kept.sk, kept.wk });
}

test {
    _ = @import("cuda_kda_fitq_test.zig");
}
