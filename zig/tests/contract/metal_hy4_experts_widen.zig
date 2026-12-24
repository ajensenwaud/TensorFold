//! tf_hy4_widen_experts under the contract: a grouped prompt's bf16 expert rows, each word exactly its fp32.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const sources = @import("kernel_sources");
const rig_ = @import("rig.zig");
const h = @import("metal_hy4.zig");

const c = contract.spec;
const g = contract.gates;
const fl = h.fl;
const function = "tf_hy4_widen_experts";
const base = "metal hy4 affine_experts " ++ function;

pub const Fault = struct { label: []const u8, what: []const u8, gate: g.Gate, edit: fl.Edit };
pub const faults = [_]Fault{
    .{ .label = "widen-through-half", .what = "a value past fp16 widened through half", .gate = .shapes, .edit = .{ .kernel = function, .from = "float(rows[at])", .to = "float(half(rows[at]))" } },
};

pub const Widen = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    pipe: mtl.Pipeline,
    fault: ?Fault,
    served: [2]c.Shape,
    label: [192]u8 = undefined,
    name: []const u8 = "",
    words: []u16 = &.{},
    in: rig_.Ref = undefined,
    out: rig_.Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, t: h.hy.config.Text, fault: ?Fault) !Widen {
        const text = try fl.edited(a, sources.hy4_flash_affine_experts, if (fault) |f| f.edit else null);
        defer a.free(text);
        const n = t.routed_expert_hidden_size;
        return .{
            .a = a,
            .rig = .{ .a = a, .device = device, .queue = queue },
            .pipe = try @import("metal_hy4_route.zig").compile(device, text, function),
            .fault = fault,
            // rows are expert pairs: the shortest prompt that groups, and a few past a threadgroup
            .served = .{ .{ .rows = 64 * t.num_experts_per_tok, .n = n, .k = 1 }, .{ .rows = 17, .n = n, .k = 1 } },
        };
    }

    pub fn deinit(t: *Widen) void {
        t.a.free(t.words);
        t.rig.deinit();
        t.pipe.deinit();
    }

    pub fn kernel(t: *Widen) g.Kernel {
        t.name = fl.named(base, if (t.fault) |f| f.what else null, &t.label);
        return .{ .spec = .{
            .name = t.name,
            .accum = .none,
            .depth = fl.noSums,
            .out = .f32,
            .tiles = .{ .{}, .{ .size = 256, .step = 1, .min = 1 }, .{} },
            .served = &t.served,
        }, .ctx = t, .vt = &vt, .control = if (t.fault) |f| f.gate else null };
    }
    const vt = g.hooks(Widen);

    pub fn prepare(t: *Widen, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k != 1) return false;
        t.rig.reset();
        t.a.free(t.words);
        t.words = &.{};
        t.words = try t.a.alloc(u16, shape.rows * shape.n);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        // every eighth value lies past fp16's largest
        for (t.words, 0..) |*x, i| x.* = c.toBf16((rng.float(f32) * 2 - 1) * @as(f32, if (i % 8 == 0) 1e6 else 4));
        if (fill == .nonfinite and shape.n > 3) for (fl.planted, 0..) |v, r| {
            if (r < shape.rows) t.words[r * shape.n + 3] = c.toBf16(v);
        };
        t.in = try t.rig.input(std.mem.sliceAsBytes(t.words));
        t.out = try t.rig.output(t.words.len * 4);
        return true;
    }

    pub fn run(t: *Widen) !void {
        const p = t.rig.begin();
        const e = p.e;
        // metal_exl3_experts.zig's encoder: a thread a value, groups of 256
        e.setPipeline(t.pipe);
        e.setBuffer(t.in.buf, t.in.off, 0);
        e.setBuffer(t.out.buf, t.out.off, 1);
        e.dispatchThreads(mtl.Size.of(t.words.len, 1, 1), mtl.Size.of(256, 1, 1));
        try t.rig.finish(p);
    }

    pub fn count(t: *Widen) usize {
        return t.words.len;
    }

    pub fn reference(t: *Widen, want: []f64, mag: []f64) !void {
        for (want, mag, t.words) |*w, *m, x| {
            w.* = c.fromBf16(x);
            m.* = 0;
        }
    }

    pub fn intervals(t: *Widen, low: []f64, high: []f64) !void {
        for (low, high, t.words) |*l, *hi, x| {
            l.* = c.fromBf16(x);
            hi.* = l.*;
        }
    }

    pub fn bounds(t: *Widen, want: []const f64, _: []const f64, allow: []f64) !void {
        try fl.allowFrom(t.a, t, want, allow);
    }
};

pub fn collect(list: *fl.List(Widen), a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), t: h.hy.config.Text, only: ?[]const u8) !void {
    if (!fl.wanted(only, base)) return;
    try list.add(a, kernels, try Widen.init(a, device, queue, t, null));
    for (faults) |f| try list.add(a, kernels, try Widen.init(a, device, queue, t, f));
}

/// Gate 5's text for this kernel's launches, or null for another's.
pub fn limitsText(a: std.mem.Allocator, name: []const u8) !?fl.Texts {
    if (!std.mem.endsWith(u8, name, " " ++ function)) return null;
    const edit: ?fl.Edit = if (std.mem.indexOf(u8, name, faults[0].label) != null) faults[0].edit else null;
    const text = try fl.edited(a, sources.hy4_flash_affine_experts, edit);
    return .{ .here = text, .pre_m5 = text };
}
