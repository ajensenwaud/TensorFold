//! GLM-5.3-Flash attention from a FITQ 2.0 folder through the production loader, whole and on two ranks.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const weights = @import("cuda_weights.zig");
const fitq = @import("cuda_fitq_load.zig");
const Config = @import("config.zig").Config;
const Share = @import("cuda_shard.zig").Share;
const checkpoint = @import("cuda_mul1_checkpoint_test.zig");
const Device = checkpoint.Device;
const codes = core.fitq.v2.codes;
const t = std.testing;

const p = "model.language_model.layers.";
const d_model = 256;
const heads = 2;
const n_all = heads * 128;

/// A small folder: its tensors in the checkpoint tests' fixture, and its records as the manifest would give them.
const Folder = struct {
    f: checkpoint.Fixture,
    records: std.ArrayList(fitq.Record) = .empty,

    fn exact(x: *Folder, name: []const u8, dtype: []const u8, shape: []const usize) !void {
        const at = x.f.data.items.len;
        try x.f.add(name, dtype, shape);
        if (std.mem.eql(u8, dtype, "BF16")) return; // the fixture's own pattern, by name
        for (x.f.data.items[at..], 0..) |*b, i| b.* = @truncate(std.hash.Wyhash.hash(i, name));
    }

    fn matrix(x: *Folder, comptime name: []const u8, code: ?codes.Code, n: usize, k: usize) !void {
        const a = x.f.arena.allocator();
        if (code) |c| {
            try x.exact(name ++ ".streams", "U32", &.{ k / 16, n / 16, c.spec().W });
            try x.exact(name ++ ".out_signs", "U32", &.{n / 32});
        } else try x.exact(name ++ ".q", "U8", &.{ n, k });
        try x.exact(name ++ ".s_row", "F32", &.{n});
        var r: fitq.Record = .{ .name = name, .kind = if (code == null) .plain8 else .@"packed", .layer = 0, .role = "linear_attn", .rank = 2, .shape = @splat(0), .code2 = code, .rot_in = 128, .rot_out = if (code == null) 1 else 128, .sign_in = if (k == d_model) "L0.in.wide" else "L0.in.narrow" };
        r.shape[0] = n;
        r.shape[1] = k;
        if (code) |c| r.unit = c.spec().unit64();
        try x.records.append(a, r);
    }

    fn bytes(x: *const Folder, name: []const u8) []const u8 {
        const at = x.f.headers.get(name).?.data_offsets;
        return x.f.data.items[at[0]..at[1]];
    }

    fn less(_: void, a: fitq.Record, b: fitq.Record) bool {
        return std.mem.lessThan(u8, a.name, b.name);
    }
};

/// Layer 0 as KDA (q and k packed at 4 bits, v at 6, o plain8), layer 1 as DSA with its q_a packed or left bf16.
fn folder(x: *Folder, packed_qa: bool) !void {
    try x.exact("L0.in.wide.signs", "U32", &.{d_model / 32});
    try x.exact("L0.in.narrow.signs", "U32", &.{128 / 32});
    const kda = p ++ "0.self_attn.";
    try x.matrix(kda ++ "q_proj.weight", .fq4, n_all, d_model);
    try x.matrix(kda ++ "k_proj.weight", .fq4, n_all, d_model);
    try x.matrix(kda ++ "v_proj.weight", .fq6, n_all, d_model);
    try x.matrix(kda ++ "o_proj.weight", null, d_model, n_all);
    inline for (.{ "f_a", "g_a" }) |name| try x.exact(kda ++ name ++ "_proj.weight", "BF16", &.{ 128, d_model });
    inline for (.{ "f_b", "g_b" }) |name| try x.exact(kda ++ name ++ "_proj.weight", "BF16", &.{ n_all, 128 });
    inline for (.{ "q", "k", "v" }) |name| try x.exact(kda ++ name ++ "_conv1d.weight", "BF16", &.{ n_all, 1, 4 });
    try x.exact(kda ++ "b_proj.weight", "BF16", &.{ heads, d_model });
    try x.exact(kda ++ "A_log", "F32", &.{heads});
    try x.exact(kda ++ "dt_bias", "F32", &.{n_all});
    try x.exact(kda ++ "o_norm.weight", "BF16", &.{128});
    const dsa = p ++ "1.self_attn.";
    if (packed_qa) try x.matrix(dsa ++ "q_a_proj.weight", .fq4, 128, d_model) else try x.exact(dsa ++ "q_a_proj.weight", "BF16", &.{ 128, d_model });
    try x.exact(dsa ++ "kv_a_proj_with_mqa.weight", "BF16", &.{ 128, d_model });
    try x.matrix(dsa ++ "q_b_proj.weight", .fq4, n_all, 128);
    try x.matrix(dsa ++ "o_proj.weight", .fq4, d_model, n_all);
    try x.exact(dsa ++ "kv_b_proj.weight", "BF16", &.{ 2 * n_all, 128 });
    inline for (.{ "q_a_layernorm.weight", "kv_a_layernorm.weight", "indexer.k_norm.weight", "indexer.k_norm.bias" }) |name| try x.exact(dsa ++ name, "BF16", &.{128});
    try x.exact(dsa ++ "indexer.wk.weight", "BF16", &.{ 128, d_model });
    try x.exact(dsa ++ "indexer.weights_proj.weight", "BF16", &.{ 1, d_model });
    try x.exact(dsa ++ "indexer.wq_b.weight", "BF16", &.{ 128, 128 });
    std.mem.sort(fitq.Record, x.records.items, {}, Folder.less);
}

/// What the device got at `address` must be `want`'s bytes.
fn uploaded(address: u64, want: []const u8) !void {
    var hash: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(want, &hash, .{});
    for (Device.addresses[0..Device.count], Device.hashes[0..Device.count]) |a, h| if (a == address) return t.expectEqualSlices(u8, &hash, &h);
    return error.MissingUpload;
}

fn signed(a: std.mem.Allocator, rows: []const u8, signs: ?[]const u8, lo: usize, hi: usize) ![]const u8 {
    const out = try a.dupe(u8, rows[4 * lo .. 4 * hi]);
    if (signs) |s| for (lo..hi) |i| if (codes.signBit(s, i) == 1) {
        out[4 * (i - lo) + 3] ^= 0x80;
    };
    return out;
}

fn widened(a: std.mem.Allocator, x: *const Folder, lo: usize, hi: usize) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    inline for (.{ "q", "k", "v" }) |name| {
        const from = x.bytes(p ++ "0.self_attn." ++ name ++ "_conv1d.weight");
        for (4 * lo..4 * hi) |i| try out.appendSlice(a, &.{ 0, 0, from[2 * i], from[2 * i + 1] });
    }
    return out.items;
}

fn run(packed_qa: bool, world: usize, rank: usize) !void {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    var x: Folder = .{ .f = .{ .arena = .init(t.allocator) } };
    defer x.f.arena.deinit();
    const a = x.f.arena.allocator();
    try folder(&x, packed_qa);
    try x.f.write(tmp.dir);
    var c: Config = .{ .hidden = d_model, .layers = 2, .run = 2, .dense_inter = 256, .moe_inter = 256, .shared_inter = 256, .vocab = 256, .kda_heads = heads, .mla_heads = heads, .kda_dim = 128, .q_lora = 128, .kv_lora = 128, .nope = 128, .v_dim = 128, .i_heads = 1, .i_dim = 128, .kpool = 1, .exl3 = true, .exl3_mul1 = true, .fitq = true, .head_unit = 128, .mtp = 0 };
    c.mla.set(1);
    Device.alignment = 256;
    defer Device.alignment = 1;
    var d = Device.driver();
    var runtime: @import("cuda_mul1.zig").Runtime = .{ .dense = .{ .d = &d, .lin = undefined }, .owns_module = false };
    defer runtime.deinit();
    var ck = try core.Checkpoint.openModel(t.allocator, t.io, dir);
    defer ck.close();
    var pack: fitq.Pack = .{ .header = .{ .arena = undefined, .head = undefined }, .signs = try core.Checkpoint.openModelPrefixes(t.allocator, t.io, dir, &.{"L0."}) };
    defer pack.signs.close();
    pack.header.head.records = x.records.items;
    pack.header.head.skipped = &.{};
    var w: weights.Weights = .{ .gpa = t.allocator, .config = c, .share = try Share.of(&c, rank, world) };
    defer w.deinit();
    var L: weights.Loader = .{ .gpa = t.allocator, .d = &d, .stream = .{ .d = &d, .handle = null }, .pack_dense = undefined, .tools = .{ .pack_dense = undefined, .lane = undefined, .mul1 = &runtime }, .w = &w, .ck = &ck, .fitq = &pack };
    defer L.host.deinit(t.allocator);

    const l = try L.kda(0);
    const lo = rank * n_all / world;
    const hi = (rank + 1) * n_all / world;
    try t.expect(l.split() and l.heads == heads / world and l.o == .exl3);
    const in = l.proj.fitq_split;
    inline for (.{ in.q, in.k, in.v }, .{ "q", "k", "v" }, .{ 8, 8, 12 }) |got, name, bits| {
        const from = p ++ "0.self_attn." ++ name ++ "_proj.weight";
        try t.expectEqual(cuda.exl3.fitq + bits, got.halves);
        try t.expectEqual([2]u32{ d_model, @intCast(hi - lo) }, [2]u32{ got.k, got.n });
        try t.expectEqual(world > 1, got.sk != 0); // a rank's columns launch as the whole matrix plans
        try uploaded(got.svh, try signed(a, x.bytes(from ++ ".s_row"), x.bytes(from ++ ".out_signs"), lo, hi));
    }
    const o = l.o.exl3; // plain8, cut by its inputs: every output's scale on each rank
    try t.expectEqual([3]u32{ @intCast(hi - lo), d_model, cuda.exl3.fitq + 16 }, [3]u32{ o.k, o.n, o.halves });
    try uploaded(o.svh, x.bytes(p ++ "0.self_attn.o_proj.weight.s_row"));
    try uploaded(l.conv_w, try widened(a, &x, lo, hi));
    try uploaded(l.dt_bias, x.bytes(p ++ "0.self_attn.dt_bias")[4 * lo .. 4 * hi]);

    const m = try L.dsa(1);
    const kva = x.bytes(p ++ "1.self_attn.kv_a_proj_with_mqa.weight");
    if (packed_qa) try uploaded(m.proj.exl3_beside.rest, kva) else try uploaded(m.proj.bf16, try std.mem.concat(a, u8, &.{ x.bytes(p ++ "1.self_attn.q_a_proj.weight"), kva }));
    try t.expect(m.q_b == .exl3 and m.o == .exl3 and m.index.qb == .bf16);
}

test "GLM FITQ: GLM-5.3-Flash's q, k, v and o load apart on one rank and as each of two ranks' heads" {
    try run(true, 1, 0);
    for (0..2) |rank| try run(true, 2, rank);
}

test "GLM FITQ: a GLM-5.3-Flash layer that keeps q_a in bf16 loads it as one bf16 stack with kv_a" {
    try run(false, 1, 0);
    for (0..2) |rank| try run(false, 2, rank);
}
