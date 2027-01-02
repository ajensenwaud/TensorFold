//! Upload checkpoint weights in stages, retaining the Engram pages used after loading.
const std = @import("std");
const root = "model.layers.{d}.engram_layer.";

/// Collect every mapped dependency before the first eviction, including tables in later blocks.
pub fn retained(a: std.mem.Allocator, checkpoint: anytype, layers: []const u32, mapped_tables: bool, bf16_tables: bool) ![][]const u8 {
    const table = "multi_head_embedding.embedding.";
    const affine = [_][]const u8{ "lookup_table", table ++ "weight", table ++ "scales", table ++ "biases" };
    // a FITQ 2.0 table's codes and row scales, by their names in its shards
    const rows8 = [_][]const u8{ "lookup_table", table ++ "weight.q", table ++ "weight.scales" };
    const fitq2_tables = mapped_tables and !bf16_tables and layers.len != 0 and blk: {
        var name: [160]u8 = undefined;
        break :blk checkpoint.has(try std.fmt.bufPrint(&name, root ++ "{s}", .{ layers[0] - 1, rows8[1] }));
    };
    const suffixes: []const []const u8 = if (fitq2_tables) &rows8 else if (!mapped_tables) affine[0..1] else if (bf16_tables) affine[0..2] else &affine;
    const count = suffixes.len;
    const keep = try a.alloc([]const u8, layers.len * count);
    errdefer a.free(keep);
    for (layers, 0..) |layer, i| {
        for (suffixes, 0..) |suffix, j| {
            var name: [160]u8 = undefined;
            var full = try std.fmt.bufPrint(&name, root ++ "{s}", .{ layer - 1, suffix });
            // an EXL3 table's rows stand where a BF16 table's weight does
            if (bf16_tables and j == 1 and !checkpoint.has(full)) full = try std.fmt.bufPrint(&name, root ++ "multi_head_embedding.embedding.trellis", .{layer - 1});
            keep[i * count + j] = (try checkpoint.get(full)).bytes;
        }
    }
    return keep;
}

/// Uploads are synchronous copies; release only after each successful stage, before its successor.
pub fn run(checkpoint: anytype, keep: []const []const u8, ops: anytype, head: anytype, blocks: anytype) !void {
    head.* = try ops.uploadHead();
    errdefer head.deinit();
    checkpoint.releaseExcept(keep);
    var built: usize = 0;
    errdefer for (blocks[0..built]) |*block| block.deinit();
    for (blocks, 0..) |*block, i| {
        block.* = try ops.uploadBlock(@intCast(i));
        built += 1;
        checkpoint.releaseExcept(keep);
    }
}
