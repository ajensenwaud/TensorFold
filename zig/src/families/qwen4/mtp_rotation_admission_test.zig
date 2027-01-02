//! MTP admission at its exact memory limit, through the serving host, with frame rotation off and on.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const Api = @import("core").api;
const L = @import("core").lanes;
const sys = @import("sys");
const cfg = @import("config.zig");
const support = @import("engine_test.zig");

/// Stands for the device's UTQ weights: the host path reads their size and never runs them here.
const Utq = struct {
    in_verify: bool = false,
    pub fn planBytes(_: std.mem.Allocator, _: std.Io, _: []const u8, _: anytype, _: *const cfg.Config, _: usize) !usize {
        return 0;
    }
    pub fn load(_: std.mem.Allocator, _: std.Io, _: []const u8, _: void, _: *const cfg.Config, _: usize, _: *cfg.Problem) !Utq {
        return .{};
    }
};
const G = support.RecordingGpuWith(.cuda, Utq);
const projection = 3 << 20;

const P = struct {
    const Self = @This();
    pub const Engine = @import("engine.zig").Engine(G);
    pub const Drawer = @import("lanes_adapter_test.zig").D;
    const Loader = struct {
        pub fn load(_: Loader, _: std.mem.Allocator, b: *support.B, _: *const cfg.Config, _: *cfg.Problem) !G {
            b.pending_projection = projection;
            return .{ .b = b };
        }
    };
    a: std.mem.Allocator,
    storage: support.B = .{},
    opened: bool = false,
    /// What is left once the target is loaded; the first reading sizes the target and is ample.
    var left: u64 = 0;
    pub fn open(mem: std.mem.Allocator, _: std.Io, _: Api.Open) !*Self {
        const p = try mem.create(Self);
        p.* = .{ .a = mem };
        return p;
    }
    pub fn room(p: *Self, _: std.mem.Allocator, _: std.Io) !u64 {
        defer p.opened = true;
        return if (p.opened) left else 1 << 40;
    }
    pub fn loader(_: *Self) Loader {
        return .{};
    }
    pub fn drawer(_: *Self, _: std.mem.Allocator, _: usize, rows: usize, _: usize) !Drawer {
        return .{ .rows = rows };
    }
    pub fn healthy(_: *const Self) bool {
        return true;
    }
    pub fn close(p: *Self) !void {
        try p.storage.drain();
        try t.expectEqual(@as(usize, 0), p.storage.held);
        p.a.destroy(p);
    }
};
const H = @import("native_host.zig").Host(P, Api, L);

const Head = @import("mtp_drafter.zig").Drafter(P.Engine, @FieldType(H, "adapter"), L);

/// The least memory the head loads in on this pack's own target, measured without the host's budget.
fn headBytes(dir: []const u8) !u64 {
    P.left = 0;
    var p: cfg.Problem = .{};
    const opened = try H.open(a, t.io, options(dir, 0), &p);
    defer opened.close(opened.ctx);
    const h: *H = @ptrCast(@alignCast(opened.ctx));
    return @import("mtp_budget_test.zig").least(Head, h.e.?, &h.adapter, 1 << 30);
}
fn options(dir: []const u8, depth: u32) Api.Open {
    return .{ .dir = dir, .model_type = "qwen4_moe", .context = 48, .lanes = 2, .lanes_fixed = true, .prompt_cache_gib = 0, .mtp_drafts = depth };
}
const Start = struct { drafting: bool, pending_state: u64 };
fn start(dir: []const u8, left: u64) !Start {
    P.left = left;
    var p: cfg.Problem = .{};
    const opened = try H.open(a, t.io, options(dir, 2), &p);
    defer opened.close(opened.ctx);
    const h: *H = @ptrCast(@alignCast(opened.ctx));
    const e = h.e.?;
    return .{
        .drafting = opened.engine.info().draft_sources.mtp,
        .pending_state = try @import("frame_rotation.zig").pendingDeviceReservation(e.slots[0..e.created]),
    };
}

fn pack(mem: std.mem.Allocator, tmp: std.testing.TmpDir, utq: bool) ![]const u8 {
    const fixture = @import("utq_fixture.zig");
    const head = "\"mtp_num_hidden_layers\": 1";
    const text = try @import("mtp_fixture.zig").native(mem, if (utq) head ++ "," ++ fixture.quantization else head);
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, text, &p);
    defer c.deinit();
    try t.expectEqual(utq, c.quant.mode == .utq);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = text });
    if (utq) try fixture.write(tmp.dir, t.io, mem, &c) else try @import("reader_fixture.zig").writeRouted(tmp.dir, t.io, mem, &c, true);
    return std.fmt.allocPrint(mem, ".zig-cache/tmp/{s}", .{tmp.sub_path});
}

fn limits(utq: bool) !void {
    const name = "TF_QWEN4_GDN_FRAME_ROTATION";
    const old: ?[:0]u8 = if (std.c.getenv(name)) |v| try a.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        if (old) |v| {
            _ = sys.env.setenv(name, v.ptr, 1);
            a.free(v);
        } else _ = sys.env.unsetenv(name);
    }
    _ = sys.env.unsetenv(name);
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try pack(arena.allocator(), tmp, utq);
    const need = try headBytes(dir);
    try t.expect(need > projection);

    // Off: the head gets every byte left, whatever the device may still add to its projections.
    try t.expect((try start(dir, need)).drafting);
    if (utq) {
        try t.expectError(error.Qwen4StateBudget, start(dir, need - 1));
        return;
    }
    try t.expect(!(try start(dir, need - 1)).drafting);

    // On: the target's pending state and projection bytes come first.
    _ = sys.env.setenv(name, "1", 1);
    const split = try start(dir, 1 << 40);
    try t.expect(split.drafting and split.pending_state > 0);
    const limit = need + split.pending_state + projection;
    try t.expect((try start(dir, limit)).drafting);
    try t.expect(!(try start(dir, limit - 1)).drafting);
}

test "Qwen4 MTP budget: rotation off admits the head at its own size, on only beyond the target's pending bytes" {
    try limits(false);
}

test "Qwen4 MTP budget: a UTQ pack with explicit --mtp-drafts starts at the head's own size" {
    try limits(true);
}
