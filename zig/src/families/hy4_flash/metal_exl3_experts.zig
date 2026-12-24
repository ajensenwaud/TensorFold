//! Hy4-flash's routed experts over EXL3 trellises on Metal, each matrix at its own width.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const fast = @import("../../core/exl3_fast.zig");
const x3 = @import("../../core/exl3_projection.zig");
const exl3 = @import("exl3_weights.zig");

const View = x3.View;

/// Gate and up share one table: expert e's gate at e, its up at `count` + e.
pub const Weights = struct {
    gate_up: mtl.Buffer,
    down: mtl.Buffer,
    /// What the tables point at: one trellis buffer and one scale buffer a layer.
    held: [2]mtl.Buffer,
    count: u32,

    pub fn upload(owner: anytype, list: []const exl3.Expert) !Weights {
        if (list.len == 0 or list.len > 512) return error.BadHy4ExpertShape;
        var trellis: usize = 0;
        var scales: usize = 0;
        for (list) |e| for ([_]exl3.Projection{ e.gate, e.up, e.down }) |p| {
            trellis += std.mem.alignForward(usize, p.parts.trellis.bytes.len, 16);
            scales += p.parts.suh.bytes.len + p.parts.svh.bytes.len;
        };
        const entry = @sizeOf(x3.ExpertDescriptor);
        const out: Weights = .{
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
        return out;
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

/// A drafted row must equal its plain one, so no launch shares work between rows.
const alone: fast.encode.Options = .{ .direct = true };

pub const Scratch = struct {
    work: mtl.Buffer,
    /// A window's expert and source row for every gate, then every up.
    ids: mtl.Buffer,
    from: mtl.Buffer,
    pairs: mtl.Buffer,

    pub fn init(owner: anytype, rows: u32, picks: u32, width: u32, inner: u32) !Scratch {
        if (picks == 0 or picks > 32 or rows == 0) return error.BadHy4ExpertRows;
        const slots = @as(usize, @min(rows, windowRows(picks))) * picks;
        return .{
            .work = try owner.alloc(try fast.moeScratchBytes(width, inner, slots)),
            .ids = try owner.alloc(2 * slots * 4),
            .from = try owner.alloc(2 * slots * 4),
            .pairs = try owner.alloc(2 * slots * inner * 2),
        };
    }
};

pub const Call = struct { rows: u32, picks: u32, width: u32, inner: u32, limit: f32 };

pub const Kernels = struct {
    fast: fast.Pipelines,
    act: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Kernels {
        var pipes = try fast.Pipelines.load(device);
        errdefer pipes.deinit();
        const lib = try mtl.Library.fromSource(device, sources.hy4_flash_affine_experts, mtl.CompileOptions.mlx());
        defer lib.deinit();
        return .{ .fast = pipes, .act = try mtl.Pipeline.init(device, lib, "tf_hy4_clipped_swiglu", false) };
    }

    pub fn deinit(self: *Kernels) void {
        self.fast.deinit();
        self.act.deinit();
    }

    /// x [rows][width] bf16 and picks [rows][picks] into out [rows * picks][width] fp32; ends on a barrier.
    pub fn run(self: *const Kernels, e: mtl.ComputeEncoder, w: Weights, s: Scratch, x: View, picks: View, act: View, out: View, c: Call) !void {
        for (w.held) |b| e.useResource(b, mtl.ResourceUsage.read);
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

    fn window(self: *const Kernels, e: mtl.ComputeEncoder, w: Weights, s: Scratch, v: Views, c: Call, rows: u32) !void {
        const slots = @as(usize, rows) * c.picks;
        const work: View = .{ .buffer = s.work };
        const ids: View = .{ .buffer = s.ids };
        const from: View = .{ .buffer = s.from };
        fast.encode.encodeGateUpRoutes(&self.fast, e, v.picks, ids, from, .{ .rows = rows, .picks = c.picks, .experts = w.count });
        try fast.encode.encodeIndexed(&self.fast, e, .{ .descriptors = .{ .buffer = w.gate_up }, .count = 2 * @as(usize, w.count), .k = c.width, .n = c.inner }, v.x, .{ .buffer = s.pairs }, work, .{
            .count = 2 * slots,
            .x_stride = c.width,
            .y_stride = c.inner,
            .input_ids = from,
            .input_rows = rows,
            .routes = .{ .ids = ids },
        }, alone);
        e.setPipeline(self.act);
        e.setBuffer(s.pairs, 0, 0);
        e.setBuffer(s.pairs, slots * c.inner * 2, 1);
        e.setBuffer(v.act.buffer, v.act.offset, 2);
        e.setValue(c.limit, 3);
        e.dispatchThreads(mtl.Size.of(slots * c.inner, 1, 1), mtl.Size.of(256, 1, 1));
        e.barrier();
        try fast.encode.encodeIndexed(&self.fast, e, .{ .descriptors = .{ .buffer = w.down }, .count = w.count, .k = c.inner, .n = c.width }, v.act, v.out, work, .{
            .count = slots,
            .x_stride = c.inner,
            .y_stride = c.width,
            .output = .f32,
            .routes = .{ .ids = v.picks },
        }, alone);
    }
};

fn past(v: View, bytes: usize) View {
    return .{ .buffer = v.buffer, .offset = v.offset + bytes };
}
