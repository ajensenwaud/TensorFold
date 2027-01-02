//! The 8-bit FITQ 2.0 records of `fitq2_golden/rows8`, written by fitq's own writer with the values they stand for.
const std = @import("std");
const core = @import("core");
const dense = @import("fitq2_dense.zig");
const t = std.testing;

const embed = "model.embed_tokens.weight";
const table = "model.layers.0.engram_layer.multi_head_embedding.embedding.weight";

fn open() !core.Checkpoint {
    return core.checkpoint_host.fitq_model.open(t.allocator, t.io, "zig/tests/fixtures/fitq2_golden/rows8");
}

test "a plain8 matrix is the affine one the engine runs, to the last bit" {
    var ck = try open();
    defer ck.close();
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const r = (try dense.find(&ck, embed)).?;
    const m = try dense.affine(arena.allocator(), r, 32, 128, 8);
    try t.expectEqual(r.parts.u8.ptr, m.words.bytes.ptr);
    const got = try core.quant.mlx.dequant(arena.allocator(), m.words, m.scales, m.biases, dense.group);
    try t.expectEqualSlices(u8, (try ck.expect("want.embed", .f32, &.{ 32, 128 })).bytes, std.mem.sliceAsBytes(got));
}

test "codes within 32 of the middle run at 6 bits with the same values, and wider ones are refused there" {
    var ck = try open();
    defer ck.close();
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try t.expectEqual(@as(?u8, 8), try dense.bits(&ck));
    const wide = (try dense.find(&ck, embed)).?;
    try t.expectError(error.Hy4Fitq2CodeNeeds8Bits, dense.affine(a, wide, 32, 128, 6));
    const codes = try a.dupe(u8, wide.parts.u8);
    for (codes) |*q| q.* = 96 + q.* % 64;
    var narrow = wide.*;
    narrow.parts.u8 = codes;
    var want: [2][]f32 = undefined;
    for (&want, [_]u8{ 8, 6 }) |*v, width| {
        const m = try dense.affine(a, &narrow, 32, 128, width);
        try t.expectEqual(@as(usize, 32 * 128) * width / 8, m.words.bytes.len);
        v.* = try core.quant.mlx.dequant(a, m.words, m.scales, m.biases, dense.group);
    }
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want[0]), std.mem.sliceAsBytes(want[1]));
}

test "a table's rows decode to the writer's values, a row of zeros included" {
    var ck = try open();
    defer ck.close();
    const want = (try ck.expect("want.table", .bf16, &.{ 10, 96 })).bytes;
    const rows = try dense.Rows.read(&ck, table, 10, 96);
    for (0..10) |row| {
        var got: [96]u16 = undefined;
        try rows.decode(row, &got);
        try t.expectEqualSlices(u8, want[row * 192 ..][0..192], std.mem.sliceAsBytes(&got));
    }
    var past: [96]u16 = undefined;
    try t.expectError(error.BadEngramOutput, rows.decode(10, &past));
}

test "8-bit records answer for the affine names at their own shapes only" {
    var ck = try open();
    defer ck.close();
    try t.expect(try dense.answers(&ck, embed, &.{ 32, 32 }, 8));
    try t.expect(try dense.answers(&ck, "model.embed_tokens.scales", &.{ 32, 2 }, 8));
    try t.expect(try dense.answers(&ck, "model.embed_tokens.biases", &.{ 32, 2 }, 8));
    try t.expect(try dense.answers(&ck, table, &.{ 10, 24 }, 8));
    try t.expect(try dense.answers(&ck, table[0 .. table.len - "weight".len] ++ "scales", &.{ 10, 3 }, 8));
    try t.expectError(error.UnexpectedTensor, dense.answers(&ck, embed, &.{ 32, 128 }, 8));
    try t.expect(!try dense.answers(&ck, "model.embed_tokens.bias", &.{32}, 8));
    try t.expect(!try dense.answers(&ck, "want.embed", &.{ 32, 128 }, 8));
    try t.expect(!try dense.answers(&ck, "missing.weight", &.{ 32, 32 }, 8));
}

test "a rotated matrix and a scale finer than bf16 are refused" {
    var ck = try open();
    defer ck.close();
    try t.expectError(error.Hy4Fitq2DenseRotated, dense.find(&ck, "turned.weight"));
    try t.expectError(error.Hy4Fitq2ScaleNotBf16, dense.affine(t.failing_allocator, (try dense.find(&ck, "fine.weight")).?, 16, 64, 8));
}
