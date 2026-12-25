//! tf_hy4_rescore_groups under the contract: groups below a row's 511th by more than the margin go, the rest score exactly.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const h = @import("metal_hy4.zig");
const ix = @import("metal_hy4_index.zig");
const score = @import("metal_hy4_index_scores.zig");

const c = contract.spec;
const g = contract.gates;
const fl = h.fl;
const recall = h.hy.index_recall;
const keep = ix.budget - 1;

pub const Rescore = struct {
    /// The queries, keys, weights and rows, and the exact score's float64 and bound.
    s: score.Scores,
    /// `s`'s own, once this has its place in the list.
    rig: *rig_.Rig = undefined,
    fault: ?ix.Control,
    label: [256]u8 = undefined,
    name: []const u8 = "",
    bound: f32 = 0,
    least: []f64 = &.{},

    pub const base = "metal hy4 index_recall tf_hy4_rescore_groups";

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, fault: ?ix.Control) !Rescore {
        var s = try score.Scores.init(a, device, queue, false, null);
        errdefer s.deinit();
        const pipe = try ix.pipeline(a, device, .recall, "tf_hy4_rescore_groups", if (fault) |f| f.edit else null);
        s.pipe.deinit();
        s.pipe = pipe;
        return .{ .s = s, .fault = fault };
    }
    pub fn deinit(t: *Rescore) void {
        t.s.a.free(t.least);
        t.s.deinit();
    }
    pub fn kernel(t: *Rescore) g.Kernel {
        t.rig = &t.s.rig;
        t.name = fl.named(base, if (t.fault) |f| f.drops else null, &t.label);
        return .{ .spec = score.Scores.spec(t.name, .{}), .ctx = t, .vt = &vt, .control = if (t.fault) |f| f.gate else null };
    }
    const vt = g.hooks(Rescore);

    /// First scores on a quarter grid, so a row's cut falls between two steps; every ninth sits half a margin under it.
    pub fn prepare(t: *Rescore, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (!try t.s.prepare(shape, fill, seed)) return false;
        const a = t.s.a;
        a.free(t.least);
        t.least = &.{};
        t.least = try a.alloc(f64, shape.rows);
        var longest: f64 = 0;
        for (0..t.s.keys.len / ix.width) |k| longest = @max(longest, length(t.s.keys[k * ix.width ..][0..ix.width]));
        t.bound = if (std.math.isFinite(longest)) @floatCast(longest * 1.05) else 1;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x51);
        const rng = prng.random();
        const order = try a.alloc(f32, t.s.stride);
        defer a.free(order);
        for (0..shape.rows) |r| {
            const row = t.s.old[r * t.s.stride ..][0..t.s.stride];
            for (row) |*v| v.* = @as(f32, @floatFromInt(rng.uintLessThan(u32, 64))) / 4 - 8;
            const n = t.s.closed(r);
            t.least[r] = -std.math.inf(f64);
            if (n < ix.budget or n > t.s.stride) continue;
            @memcpy(order[0..n], row[0..n]);
            std.mem.sort(f32, order[0..n], {}, std.sort.desc(f32));
            const cut = order[keep - 1];
            var size: f64 = 0;
            for (0..ix.heads) |head| size += @abs(@as(f64, c.fromBf16(t.s.hw[r * ix.heads + head]))) * length(t.s.q[(r * ix.heads + head) * ix.width ..][0..ix.width]);
            const margin = size * recall.head_scale * t.bound * 0x1p-15;
            if (!std.math.isFinite(margin)) continue; // such a row drops nothing
            t.least[r] = cut - margin;
            const near: f32 = @floatCast(cut - margin / 2);
            if (margin < 0.125 and near < cut) for (row[0..n], 0..) |*v, i| {
                if (i % 9 == 4 and v.* < cut) v.* = near;
            };
        }
        return true;
    }

    fn length(words: []const u16) f64 {
        var sq: f64 = 0;
        for (words) |w| sq += @as(f64, c.fromBf16(w)) * c.fromBf16(w);
        return @sqrt(sq);
    }

    pub fn run(t: *Rescore) !void {
        const s = &t.s;
        @memcpy(s.rig.bytes(s.out, s.old.len * 4), std.mem.sliceAsBytes(s.old));
        const p = s.rig.begin();
        const e = p.e;
        // as metal_index.zig: a threadgroup of 256 a row
        e.setPipeline(s.pipe);
        for (s.ins, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setBuffer(s.out.buf, s.out.off, 4);
        e.setValue(recall.Shape{ .rows = @intCast(s.shape.rows), .score_groups = @intCast(s.stride), .group_budget = ix.budget }, 5);
        e.setValue(recall.head_scale, 6);
        e.setValue(t.bound, 7);
        e.dispatchGroups(mtl.Size.of(s.shape.rows, 1, 1), mtl.Size.of(256, 1, 1));
        try s.rig.finish(p);
    }

    pub fn count(t: *Rescore) usize {
        return t.s.count();
    }

    /// Whether an entry the exact scoring covers is dropped instead.
    fn drops(t: *const Rescore, r: usize, group: usize) bool {
        const n = t.s.closed(r);
        return n >= ix.budget and n <= t.s.stride and group < n and t.s.old[r * t.s.stride + group] < t.least[r];
    }

    fn dropped(t: *const Rescore, out: []f64, value: f64) void {
        for (0..t.s.shape.rows) |r| for (0..t.s.stride) |i| {
            if (t.drops(r, i)) out[r * t.s.stride + i] = value;
        };
    }

    pub fn reference(t: *Rescore, want: []f64, mag: []f64) !void {
        try t.s.reference(want, mag);
        t.dropped(want, -std.math.inf(f64));
    }

    pub fn bounds(t: *Rescore, want: []const f64, mag: []const f64, allow: []f64) !void {
        try t.s.bounds(want, mag, allow);
        t.dropped(allow, 0);
    }

    pub fn simulate(t: *Rescore, acc: c.Accum, order: g.Order, out: []f64) !void {
        try t.s.simulate(acc, order, out);
        t.dropped(out, -std.math.inf(f64));
    }
};
