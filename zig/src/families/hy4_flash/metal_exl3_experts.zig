//! Hy4-flash's routed experts over EXL3 trellises on Metal, each matrix at its own width.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const fast = @import("../../core/exl3_fast.zig");
const x3 = @import("../../core/exl3_projection.zig");
const units = @import("../../core/exl3_tensorops_moe.zig");
const exl3 = @import("exl3_weights.zig");

const View = x3.View;
/// ExpertDescriptor.codebook of the mul1 book, the one these checkpoints use.
const mul1 = 2;

/// Gate and up share one table: expert e's gate at e, its up at `count` + e.
pub const Weights = struct {
    gate_up: mtl.Buffer,
    down: mtl.Buffer,
    /// What the tables point at: one trellis buffer and one scale buffer a layer.
    held: [2]mtl.Buffer,
    count: u32,
    /// Every matrix has a width the tensor units decode.
    grouped: bool = false,
    /// Each expert's gate and up share a width, so they share a plan.
    paired: bool = false,
    /// Every matrix is 3 or 4 bits, so rows that pick one expert share its decode (expert_share.metal).
    shares: bool = false,

    pub fn upload(owner: anytype, list: []const exl3.Expert) !Weights {
        if (list.len == 0 or list.len > 512) return error.BadHy4ExpertShape;
        var trellis: usize = 0;
        var scales: usize = 0;
        for (list) |e| for ([_]exl3.Projection{ e.gate, e.up, e.down }) |p| {
            trellis += std.mem.alignForward(usize, p.parts.trellis.bytes.len, 16);
            scales += p.parts.suh.bytes.len + p.parts.svh.bytes.len;
        };
        const entry = @sizeOf(x3.ExpertDescriptor);
        var out: Weights = .{
            .gate_up = try owner.alloc(2 * list.len * entry),
            .down = try owner.alloc(list.len * entry),
            .held = .{ try owner.alloc(trellis), try owner.alloc(scales) },
            .count = @intCast(list.len),
        };
        var at: [2]usize = .{ 0, 0 };
        const pairs = out.gate_up.slice(x3.ExpertDescriptor, 2 * list.len);
        for (list, 0..) |e, i| {
            pairs[i] = try out.place(e.gate, &at);
            pairs[list.len + i] = try out.place(e.up, &at);
            out.down.slice(x3.ExpertDescriptor, list.len)[i] = try out.place(e.down, &at);
        }
        out.shares = for (out.gate_up.slice(x3.ExpertDescriptor, 2 * list.len)) |d| {
            if (!shareable(d)) break false;
        } else for (out.down.slice(x3.ExpertDescriptor, list.len)) |d| {
            if (!shareable(d)) break false;
        } else true;
        out.paired = units.sameHalves(out.gates(), out.ups(), out.count);
        out.grouped = units.descriptorsSupported(out.gates(), out.count) and units.descriptorsSupported(out.ups(), out.count) and
            units.descriptorsSupported(.{ .buffer = out.down }, out.count);
        return out;
    }

    fn shareable(d: x3.ExpertDescriptor) bool {
        return (d.halves == 6 or d.halves == 8) and d.codebook == mul1 and
            d.trellis % 4 == 0 and d.tile_k_stride % 4 == 0 and d.tile_n_stride % 4 == 0;
    }

    fn gates(w: Weights) View {
        return .{ .buffer = w.gate_up };
    }

    fn ups(w: Weights) View {
        return .{ .buffer = w.gate_up, .offset = @as(usize, w.count) * @sizeOf(x3.ExpertDescriptor) };
    }

    fn place(w: Weights, p: exl3.Projection, at: *[2]usize) !x3.ExpertDescriptor {
        const trellis = copy(w.held[0], &at[0], p.parts.trellis.bytes);
        at[0] = std.mem.alignForward(usize, at[0], 16);
        return x3.descriptor(.{
            .trellis = trellis,
            .suh = copy(w.held[1], &at[1], p.parts.suh.bytes),
            .svh = copy(w.held[1], &at[1], p.parts.svh.bytes),
            .k = p.geometry.k(),
            .n = p.geometry.n(),
            .width = .{ .halves = @intCast(p.geometry.k2()) },
            .codebook = .mul1,
        });
    }
};

fn copy(b: mtl.Buffer, at: *usize, bytes: []const u8) View {
    @memcpy(b.contents()[at.*..][0..bytes.len], bytes);
    defer at.* += bytes.len;
    return .{ .buffer = b, .offset = at.* };
}

/// Token rows one launch takes, which bounds the scratch a prompt needs.
fn windowRows(picks: u32) u32 {
    return 384 / picks;
}

/// Prompt rows from here on share each expert's decode on the tensor units (M5 and later); fewer run row by row.
pub const grouped_rows: u32 = 64;
/// The most rows of an expert one tile takes.
const tile: u32 = 64;

/// A drafted row must equal its plain one, so no launch shares work between rows; 32 columns a group is the quickest.
const alone: fast.encode.Options = .{ .direct = true, .force_moe128 = false };

pub const Scratch = struct {
    work: mtl.Buffer,
    /// A window's expert and source row for every gate, then every up.
    ids: mtl.Buffer,
    from: mtl.Buffer,
    pairs: mtl.Buffer,
    /// A window's decodes, then the launches they need.
    jobs: mtl.Buffer,

    pub fn init(owner: anytype, rows: u32, picks: u32, width: u32, inner: u32) !Scratch {
        if (picks == 0 or picks > 32 or rows == 0) return error.BadHy4ExpertRows;
        const slots = @as(usize, @min(rows, windowRows(picks))) * picks;
        const whole = if (rows < grouped_rows) slots else @as(usize, rows) * picks; // a grouped prompt goes at once
        return .{
            .work = try owner.alloc(try fast.moeScratchBytes(width, inner, slots)),
            .ids = try owner.alloc(2 * slots * 4),
            .from = try owner.alloc(2 * slots * 4),
            .pairs = try owner.alloc(2 * whole * @max(inner, width) * 2),
            .jobs = try owner.alloc(jobBytes(slots) + 6 * 4),
        };
    }
};

/// expert_share.metal's Hy4ShareJob, one a slot at most.
fn jobBytes(slots: usize) usize {
    return slots * 6 * 4;
}

pub const Call = struct { rows: u32, picks: u32, width: u32, inner: u32, limit: f32 };

pub const Kernels = struct {
    fast: fast.Pipelines,
    act: mtl.Pipeline,
    widen: mtl.Pipeline,
    units: ?units.Pipelines,
    jobs: mtl.Pipeline,
    shared: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Kernels {
        var pipes = try fast.Pipelines.load(device);
        errdefer pipes.deinit();
        const lib = try mtl.Library.fromSource(device, sources.hy4_flash_affine_experts, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var act = try mtl.Pipeline.init(device, lib, "tf_hy4_clipped_swiglu", false);
        errdefer act.deinit();
        var widen = try mtl.Pipeline.init(device, lib, "tf_hy4_widen_experts", false);
        errdefer widen.deinit();
        const sharing = try mtl.Library.fromSource(device, sources.hy4_flash_expert_share, mtl.CompileOptions.mlx());
        defer sharing.deinit();
        var jobs = try mtl.Pipeline.init(device, sharing, "tf_hy4_expert_jobs", false);
        errdefer jobs.deinit();
        var shared = try mtl.Pipeline.init(device, sharing, "tf_hy4_expert_shared", false);
        errdefer shared.deinit();
        return .{ .fast = pipes, .act = act, .widen = widen, .jobs = jobs, .shared = shared, .units = if (device.tensorUnits()) try units.Pipelines.load(device) else null };
    }

    pub fn deinit(self: *Kernels) void {
        self.fast.deinit();
        self.act.deinit();
        self.widen.deinit();
        self.jobs.deinit();
        self.shared.deinit();
        if (self.units) |*u| u.deinit();
    }

    /// x [rows][width] bf16 and picks [rows][picks] into out [rows * picks][width] fp32; ends on a barrier.
    pub fn run(self: *const Kernels, e: mtl.ComputeEncoder, w: Weights, s: Scratch, x: View, picks: View, act: View, out: View, c: Call) !void {
        for (w.held) |b| e.useResource(b, mtl.ResourceUsage.read);
        if (self.units) |*u| if (w.grouped and c.rows >= grouped_rows and c.rows * c.picks <= @import("../../core/exl3_moe_scratch.zig").max_slots)
            return self.prompt(u, e, w, s, .{ .x = x, .picks = picks, .act = act, .out = out }, c);
        const step = windowRows(c.picks);
        var row: u32 = 0;
        while (row < c.rows) : (row += step) {
            const first = @as(usize, row) * c.picks;
            try self.window(e, w, s, .{
                .x = past(x, @as(usize, row) * c.width * 2),
                .picks = past(picks, first * 4),
                .act = past(act, first * c.inner * 2),
                .out = past(out, first * c.width * 4),
            }, c, @min(step, c.rows - row));
        }
    }

    const Views = struct { x: View, picks: View, act: View, out: View };

    /// A prompt chunk in one launch: each expert decodes once for all of its rows.
    fn prompt(self: *const Kernels, u: *const units.Pipelines, e: mtl.ComputeEncoder, w: Weights, s: Scratch, v: Views, c: Call) !void {
        const slots = c.rows * c.picks;
        const pairs: View = .{ .buffer = s.pairs };
        const ups = past(pairs, @as(usize, slots) * c.inner * 2);
        units.encodeProjectionWithPlan(u, e, w.gates(), v.picks, v.x, pairs, c.rows, w.count, c.picks, c.width, c.inner, c.width, 0, tile, false);
        units.encodeProjectionWithPlan(u, e, w.ups(), v.picks, v.x, ups, c.rows, w.count, c.picks, c.width, c.inner, c.width, 0, tile, w.paired);
        self.activate(e, pairs, ups, v.act, slots, c);
        units.encodeProjectionWithPlan(u, e, .{ .buffer = w.down }, v.picks, v.act, pairs, c.rows, w.count, c.picks, c.inner, c.width, c.inner, 1, tile, false);
        e.setPipeline(self.widen);
        e.setBuffer(pairs.buffer, pairs.offset, 0);
        e.setBuffer(v.out.buffer, v.out.offset, 1);
        e.dispatchThreads(mtl.Size.of(@as(usize, slots) * c.width, 1, 1), mtl.Size.of(256, 1, 1));
        e.barrier();
    }

    fn activate(self: *const Kernels, e: mtl.ComputeEncoder, gate: View, up: View, act: View, slots: usize, c: Call) void {
        e.setPipeline(self.act);
        e.setBuffer(gate.buffer, gate.offset, 0);
        e.setBuffer(up.buffer, up.offset, 1);
        e.setBuffer(act.buffer, act.offset, 2);
        e.setValue(c.limit, 3);
        e.dispatchThreads(mtl.Size.of(slots * c.inner, 1, 1), mtl.Size.of(256, 1, 1));
        e.barrier();
    }

    fn window(self: *const Kernels, e: mtl.ComputeEncoder, w: Weights, s: Scratch, v: Views, c: Call, rows: u32) !void {
        const slots = @as(usize, rows) * c.picks;
        const work: View = .{ .buffer = s.work };
        const ids: View = .{ .buffer = s.ids };
        const from: View = .{ .buffer = s.from };
        if (w.shares) {
            e.setPipeline(self.jobs);
            for ([_]View{ v.picks, .{ .buffer = s.jobs }, .{ .buffer = s.jobs, .offset = jobBytes(slots) } }, 0..) |b, i| e.setBuffer(b.buffer, b.offset, i);
            e.setValue([4]u32{ @intCast(slots), w.count, c.inner / 32, c.width / 32 }, 3);
            e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(384, 1, 1));
        }
        fast.encode.encodeGateUpRoutes(&self.fast, e, v.picks, ids, from, .{ .rows = rows, .picks = c.picks, .experts = w.count });
        try self.project(e, w, s, slots, .{ .descriptors = .{ .buffer = w.gate_up }, .count = 2 * @as(usize, w.count), .k = c.width, .n = c.inner }, v.x, .{ .buffer = s.pairs }, work, .{
            .count = 2 * slots,
            .x_stride = c.width,
            .y_stride = c.inner,
            .input_ids = from,
            .input_rows = rows,
            .routes = .{ .ids = ids },
        });
        self.activate(e, .{ .buffer = s.pairs }, .{ .buffer = s.pairs, .offset = slots * c.inner * 2 }, v.act, slots, c);
        try self.project(e, w, s, slots, .{ .descriptors = .{ .buffer = w.down }, .count = w.count, .k = c.inner, .n = c.width }, v.act, v.out, work, .{
            .count = slots,
            .x_stride = c.inner,
            .y_stride = c.width,
            .output = .f32,
            .routes = .{ .ids = v.picks },
        });
    }

    /// One of a window's projections: gate and up (two of every slot), or down.
    fn project(self: *const Kernels, e: mtl.ComputeEncoder, w: Weights, s: Scratch, slots: usize, m: x3.Experts, x: View, y: View, work: View, r: x3.Rows) !void {
        if (!w.shares) return fast.encode.encodeIndexed(&self.fast, e, m, x, y, work, r, alone);
        var a = try fast.encode.baseArgs(m.k, m.n, r);
        a.indexed = 1;
        a.experts = @intCast(m.count);
        const ids = r.routes.?.ids;
        const sums = past(work, try fast.sumsOffset(m.k, r.count));
        fast.encode.encodeRotateIn(&self.fast, e, x, work, work, a, r, ids, m.descriptors);
        e.setPipeline(self.shared);
        e.setBuffer(s.jobs, 0, 2);
        e.setValue([2]u32{ @intCast(m.k), @intCast(m.n) }, 4);
        const sides = r.count / slots;
        for (0..sides) |side| {
            const at = side * slots;
            const experts = past(m.descriptors, side * w.count * @sizeOf(x3.ExpertDescriptor));
            for ([_]View{ past(work, at * m.k * 2), experts }, 0..) |b, i| e.setBuffer(b.buffer, b.offset, i);
            e.setBuffer(sums.buffer, sums.offset + at * m.n * 4, 3);
            e.dispatchIndirect(s.jobs, jobBytes(slots) + @as(usize, if (sides == 2) 0 else 12), mtl.Size.of(256, 1, 1));
        }
        e.barrier();
        fast.encode.encodeRotateOut(&self.fast, e, sums, work, work, y, a, r, ids, m.descriptors);
    }
};

fn past(v: View, bytes: usize) View {
    return .{ .buffer = v.buffer, .offset = v.offset + bytes };
}
