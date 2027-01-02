//! A FITQ 2.0 pack's plain8 matrices as the affine ones Hy4-flash already runs, and its n-gram tables' rows.
const std = @import("std");
const core = @import("core");

const Tensor = core.checkpoint_host.Tensor;
const Host = core.quant.mlx.Host;
const Record = core.fitq.Record;
/// Codes that share a scale and a bias in the engine's affine words.
pub const group = 64;
const table_group = 32;

/// `name`'s record when the pack stores it in 8 bits: a plain8 matrix without rotations, or a table's int8row.
pub fn find(ck: *const core.Checkpoint, name: []const u8) !?*const Record {
    const index = ck.fitq orelse return null;
    const r = index.find(name) orelse return null;
    switch (r.kind) {
        .int8row => {},
        .plain8 => if (r.rot_in != 1 or r.rot_out != 1) return error.Hy4Fitq2DenseRotated,
        .@"packed" => return error.Hy4Fitq2DenseNeeds8Bits,
        else => return null,
    }
    return r;
}

/// The bits a FITQ pack's dense matrices run at, null without them: 6 when every code is within 32 of the middle.
pub fn bits(ck: *const core.Checkpoint) !?u8 {
    if (try find(ck, "model.embed_tokens.weight") == null) return null;
    for (ck.fitq.?.records) |*r| {
        if (r.kind != .plain8 or std.mem.indexOf(u8, r.name, ".mlp.experts.") != null) continue;
        if (!fitsSix(r.parts.u8)) return 8;
    }
    return 6;
}

fn fitsSix(codes: []const u8) bool {
    const V = @Vector(64, u8);
    var at: usize = 0;
    while (at + 64 <= codes.len) : (at += 64) {
        if (@reduce(.Max, @as(V, codes[at..][0..64].*) -% @as(V, @splat(96))) > 63) return false;
    }
    for (codes[at..]) |q| if (q -% 96 > 63) return false;
    return true;
}

/// Whether an 8-bit record answers for the affine tensor `name` (`.weight`, `.scales` or `.biases`) of `shape`.
pub fn answers(ck: *const core.Checkpoint, name: []const u8, shape: []const usize, width: u8) !bool {
    const dot = std.mem.lastIndexOfScalar(u8, name, '.') orelse return false;
    const words = std.mem.eql(u8, name[dot..], ".weight");
    if (!words and !std.mem.eql(u8, name[dot..], ".scales") and !std.mem.eql(u8, name[dot..], ".biases")) return false;
    var buffer: [200]u8 = undefined;
    const r = try find(ck, try std.fmt.bufPrint(&buffer, "{s}.weight", .{name[0..dot]})) orelse return false;
    const columns = if (words) r.shape[1] * width / 32 else r.shape[1] / @as(usize, if (r.kind == .int8row) table_group else group);
    if (shape.len != 2 or shape[0] != r.shape[0] or shape[1] != columns) return error.UnexpectedTensor;
    return true;
}

/// A matrix at 8 bits (its codes where they lie) or 6 (packed into `a`), each row's scale and bias once a group.
pub fn affine(a: std.mem.Allocator, r: *const Record, n: usize, k: usize, width: u8) !Host {
    if (width != 8 and width != 6) return error.UnsupportedHy4Affine;
    if (r.kind != .plain8 or r.shape[0] != n or r.shape[1] != k or k % group != 0) return error.UnexpectedTensor;
    // the engine's scales are bf16: a row scale with more bits would change the weights
    for (0..n) |row| if (r.parts.s_row[4 * row] != 0 or r.parts.s_row[4 * row + 1] != 0) return error.Hy4Fitq2ScaleNotBf16;
    const groups = k / group;
    const scales = try a.alloc(u8, n * groups * 2);
    const biases = try a.alloc(u8, n * groups * 2);
    for (0..n) |row| {
        const s = std.mem.readInt(u32, r.parts.s_row[4 * row ..][0..4], .little);
        const bias: u32 = @bitCast(@as(f32, if (width == 8) -128 else -32) * @as(f32, @bitCast(s)));
        for (0..groups) |g| {
            std.mem.writeInt(u16, scales[2 * (row * groups + g) ..][0..2], @intCast(s >> 16), .little);
            std.mem.writeInt(u16, biases[2 * (row * groups + g) ..][0..2], @intCast(bias >> 16), .little);
        }
    }
    return .{
        .words = view(.u32, n, k * width / 32, if (width == 8) r.parts.u8 else try packSix(a, r.parts.u8)),
        .scales = view(.bf16, n, groups, scales),
        .biases = view(.bf16, n, groups, biases),
        .bits = width,
        .group = group,
    };
}

/// Codes 96 to 159 as 0 to 63, four in three bytes, low bits first.
fn packSix(a: std.mem.Allocator, codes: []const u8) ![]u8 {
    if (!fitsSix(codes)) return error.Hy4Fitq2CodeNeeds8Bits;
    const out = try a.alloc(u8, codes.len / 4 * 3);
    for (0..codes.len / 4) |i| {
        var four: u32 = 0;
        for (codes[4 * i ..][0..4], 0..) |q, j| four |= @as(u32, q - 96) << @intCast(6 * j);
        std.mem.writeInt(u24, out[3 * i ..][0..3], @intCast(four), .little);
    }
    return out;
}

/// An n-gram table: a row's codes and its one fp16 scale.
pub const Rows = struct {
    codes: Tensor,
    scales: Tensor,

    pub fn read(ck: *core.Checkpoint, name: []const u8, rows: usize, width: usize) !Rows {
        var buffer: [200]u8 = undefined;
        return .{
            .codes = try ck.expect(try std.fmt.bufPrint(&buffer, "{s}.q", .{name}), .u8, &.{ rows, width }),
            .scales = try ck.expect(try std.fmt.bufPrint(&buffer, "{s}.scales", .{name}), .f16, &.{rows}),
        };
    }

    /// Row `row` as the bf16 the engine gathers.
    pub fn decode(self: Rows, row: usize, out: []u16) !void {
        if (row >= self.codes.shape[0]) return error.BadEngramOutput;
        const s: f32 = @as(f16, @bitCast(std.mem.readInt(u16, self.scales.bytes[2 * row ..][0..2], .little)));
        for (self.codes.bytes[row * out.len ..][0..out.len], out) |q, *o| o.* = core.quant.convert.bf16(s * (@as(f32, @floatFromInt(q)) - 128));
    }
};

fn view(dtype: core.checkpoint_host.DType, rows: usize, width: usize, bytes: []const u8) Tensor {
    var t: Tensor = .{ .dtype = dtype, .rank = 2, .shape = @splat(1), .bytes = bytes };
    t.shape[0..2].* = .{ rows, width };
    return t;
}
