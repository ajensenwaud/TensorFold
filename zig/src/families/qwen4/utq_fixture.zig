//! A routed tiny Qwen4 pack with `utq.v1` experts, BF16 everywhere else and a BF16 MTP head, for engines opened on it.
const std = @import("std");
const cfg = @import("config.zig");
const reader_fixture = @import("reader_fixture.zig");

pub const quantization = "\"quantization_config\":{\"quant_method\":\"utq\",\"format\":\"utq.v1\"}";
const expert_shard = "model-utq.safetensors";
const dense_shard = "model-pt.safetensors";
const words = 24; // one 32 x 8 tile at 3 bits a weight

/// The pack's weights and manifest; `c` is its parsed config, `a` an arena.
pub fn write(dir: std.Io.Dir, io: std.Io, a: std.mem.Allocator, c: *const cfg.Config) !void {
    var header: std.Io.Writer.Allocating = .init(a);
    var kinds: std.Io.Writer.Allocating = .init(a);
    var tensors: std.Io.Writer.Allocating = .init(a);
    var at: usize = 0;
    for (0..c.layers) |layer| for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |part| {
        const down = std.mem.eql(u8, part, "down_proj");
        const n = if (down) c.hidden else c.intermediate;
        const k = if (down) c.intermediate else c.hidden;
        const name = try std.fmt.allocPrint(a, "model.layers.{d}.mlp.experts.{s}", .{ layer, part });
        const trellis = c.experts * (n / 32) * (k / 8) * words * 4;
        const scales = c.experts * n * 4;
        const signs = k / 32 * 4;
        try header.writer.print(",\"{s}.trellis\":{{\"dtype\":\"U32\",\"shape\":[{d},{d},{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ name, c.experts, n / 32, k / 8, words, at, at + trellis });
        at += trellis;
        try header.writer.print(",\"{s}.scales\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ name, c.experts, n, at, at + scales });
        at += scales;
        try header.writer.print(",\"{s}.signs\":{{\"dtype\":\"U32\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ name, k / 32, at, at + signs });
        at += signs;
        const comma = if (kinds.written().len == 0) "" else ",";
        try kinds.writer.print("{s}\\\"{s}\\\":\\\"moe\\\"", .{ comma, name });
        try tensors.writer.print("{s}\"{s}\":{{\"kind\":\"moe\",\"bpw_x2\":6,\"codebook_id\":0,\"shape\":[{d},{d},{d}],\"shard\":\"{s}\"}}", .{ comma, name, c.experts, n, k, expert_shard });
    };
    const head = try std.fmt.allocPrint(a, "{{\"__metadata__\":{{\"format\":\"utq.v1\",\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\"," ++
        "\"codebook_id\":\"0\",\"bpw_x2\":\"6\",\"min_reader_version\":\"1\",\"required_features_json\":\"[\\\"lsb_ring\\\"]\"," ++
        "\"kind_map_json\":\"{{{s}}}\"}}{s}}}", .{ kinds.written(), header.written() });
    const experts = try a.alloc(u8, 8 + head.len + at);
    std.mem.writeInt(u64, experts[0..8], head.len, .little);
    @memcpy(experts[8..][0..head.len], head);
    @memset(experts[8 + head.len ..], 0);
    try dir.writeFile(io, .{ .sub_path = expert_shard, .data = experts });
    const dense = try reader_fixture.denseImage(a, c, "{\"utq_role\":\"passthrough\"}");
    try dir.writeFile(io, .{ .sub_path = dense_shard, .data = dense });
    try dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = try std.fmt.allocPrint(a, "{{\"schema_version\":\"utq.v1\",\"min_reader_version\":1,\"mul_const\":\"0x6B859E4D\"," ++
        "\"bit_order\":\"lsb_ring\",\"tile_shape\":\"32x8\",\"hadamard_block\":128,\"rot_out\":false,\"tail_bite\":true," ++
        "\"signs_dtype\":\"packed_1bit_u32\",\"packaging_mode\":\"complete\",\"required_features\":[\"lsb_ring\"]," ++
        "\"passthrough_shards\":[\"{s}\"],\"shard_sha256\":{{\"{s}\":\"{s}\",\"{s}\":\"{s}\"}},\"tensors\":{{{s}}}}}", .{
        dense_shard, expert_shard, &sha(experts), dense_shard, &sha(dense), tensors.written(),
    }) });
    try dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{}" });
    try dir.writeFile(io, .{ .sub_path = "LICENSE", .data = "Apache-2.0\n" });
}

fn sha(bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}
