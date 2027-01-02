const std = @import("std");
const cfg = @import("config.zig");
const a = std.testing.allocator;
const Backend = @import("state_test.zig").Backend;
const State = @import("state.zig").State(Backend);
const Snap = @import("snapshot.zig").Snapshot(Backend);
test "Qwen4 split frames: orientation changes preserve independent stream ownership" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &problem);
    defer c.deinit();
    const layout = try @import("state_layout.zig").Layout.ofModeWindow(&c, 32, true, 4);
    var b: Backend = .{};
    var left = try State.openWithRotation(a, &b, &c, layout, 4, 4, std.math.maxInt(u64), true);
    defer left.close() catch unreachable;
    var right = try State.openWithRotation(a, &b, &c, layout, 4, 4, std.math.maxInt(u64), true);
    defer right.close() catch unreachable;
    try left.reset();
    try right.reset();
    for (0..2) |orientation| {
        left.frameRotation().?.recurrent_current_slot = orientation;
        const current = try left.currentRecurrent();
        @memset(current.buffer[current.offset..][0..current.len], @intCast(0x41 + orientation));
        const generic = try left.current(.{ .bytes = layout.state_bytes });
        @memset(generic.buffer[generic.offset..][0..generic.len], @intCast(0x31 + orientation));
        var snap = try Snap.open(a, &left, @splat(9), try Snap.charge(&left));
        var snap_open = true;
        defer if (snap_open) snap.close() catch unreachable;
        const saved_payload = try std.math.add(usize, (try layout.savedBytes(&c, left.pos)) - layout.history_bytes, try layout.recurrentPayloadBytes());
        const saved_device = try std.math.add(usize, saved_payload, c.vocab * 2);
        const saved_charge = try std.math.add(u64, try Backend.allocationBytes(saved_device), try std.math.add(u64, @sizeOf(Snap), left.pos * 4));
        try std.testing.expectEqual(saved_device, snap.bytes);
        try std.testing.expectEqual(saved_charge, snap.charged);
        const resident_before_snapshot = b.resident_device_bytes;
        try snap.capture(&left, @splat(9));
        try std.testing.expectEqual(resident_before_snapshot, b.resident_device_bytes);

        right.frameRotation().?.recurrent_current_slot = 1 - orientation;
        const dst = try right.currentRecurrent();
        @memset(dst.buffer[dst.offset..][0..dst.len], 0xee);
        const dst_generic = try right.current(.{ .bytes = layout.state_bytes });
        @memset(dst_generic.buffer[dst_generic.offset..][0..dst_generic.len], 0xee);
        try snap.restore(&right, @splat(9));
        try std.testing.expectEqual(1 - orientation, right.frameRotation().?.recurrent_current_slot);
        const restored = try right.currentRecurrent();
        for (restored.buffer[restored.offset..][0..restored.len]) |byte| try std.testing.expectEqual(@as(u8, @intCast(0x41 + orientation)), byte);
        const restored_generic = try right.current(.{ .bytes = layout.state_bytes });
        for (restored_generic.buffer[restored_generic.offset..][0..restored_generic.len]) |byte| try std.testing.expectEqual(@as(u8, @intCast(0x31 + orientation)), byte);
        try snap.close();
        snap_open = false;
        try right.reset();
    }
    try std.testing.expectEqual(@as(u64, 2 * (try layout.recurrentPayloadBytes())), left.rotationMetrics().recurrent_d2d_copy_bytes);
    try std.testing.expectEqual(@as(u64, 2 * (try layout.recurrentPayloadBytes())), right.rotationMetrics().recurrent_d2d_copy_bytes);
}

test "Qwen4 split frames: a snapshot of one recurrent layout refuses a stream of the other" {
    const t = std.testing;
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &problem);
    defer c.deinit();
    const Layout = @import("state_layout.zig").Layout;
    var b: Backend = .{};
    var split = try State.openWithRotation(a, &b, &c, try Layout.ofModeWindow(&c, 32, true, 4), 4, 4, std.math.maxInt(u64), false);
    defer split.close() catch unreachable;
    var resident = try State.openWithLayout(a, &b, &c, try Layout.of(&c, 32), 4, std.math.maxInt(u64), false);
    defer resident.close() catch unreachable;
    const key: [32]u8 = @splat(9);
    for ([_][2]*State{ .{ &split, &resident }, .{ &resident, &split } }) |pair| {
        for (pair) |s| try s.reset();
        var snap = try Snap.open(a, pair[0], key, std.math.maxInt(u64));
        defer snap.close() catch unreachable;
        try snap.capture(pair[0], key);
        try snap.admitRestore(pair[0], key);
        const copies = b.copies;
        try t.expectError(error.Qwen4SnapshotIdentity, snap.restore(pair[1], key));
        try t.expectError(error.Qwen4SnapshotIdentity, snap.capture(pair[1], key));
        try t.expectEqual(copies, b.copies);
        try t.expect(pair[1].phase == .ready);
    }
}

test "Qwen4 split frames: idle reclamation preserves reservation and restores atomically" {
    const t = std.testing;
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &problem);
    defer c.deinit();
    const layout = try @import("state_layout.zig").Layout.ofModeWindow(&c, 32, true, 4);
    var b: Backend = .{};
    var state = try State.openWithRotation(a, &b, &c, layout, 4, 4, std.math.maxInt(u64), true);
    defer state.close() catch unreachable;
    try state.reset();
    const reserved = state.rotationMetrics().device_reserved_bytes;
    const initial = b.resident_device_bytes;
    const generation = state.frameRotation().?.generation;
    try state.begin(4);
    try t.expect(state.frameRotation().?.rollback_projections != null);
    const peak = b.resident_device_bytes;
    const recurrent = state.frameRotation().?.recurrent_frames.?;
    @memset(recurrent, 0xa3);
    state.releaseIdleDrained();
    state.releaseIdleDrained();
    try t.expect(state.isReleased());
    try t.expect(state.hasFrameRotation());
    try t.expectEqual(@as(usize, 0), b.live);
    try t.expectEqual(@as(u64, 0), state.rotationMetrics().device_allocated_bytes);
    try t.expectEqual(@as(u64, 0), state.rotationMetrics().split_candidate_storage_bytes);
    try t.expectEqual(reserved, state.pendingDeviceReservation());
    try t.expectEqual(peak, state.rotationMetrics().allocated_high_water_by_window[4]);
    b.fail_alloc_at = b.allocs + 2;
    try t.expectError(error.PlantedAllocation, state.restoreIdle());
    try t.expect(state.isReleased());
    try t.expectEqual(@as(usize, 0), b.live);
    b.fail_alloc_at = 0;
    try state.restoreIdle();
    try state.reset();
    try t.expectEqual(initial, b.resident_device_bytes);
    try t.expectEqual(initial, state.rotationMetrics().device_allocated_bytes);
    try t.expectEqual(generation + 2, state.frameRotation().?.generation);
    try t.expect(state.frameRotation().?.rollback_projections == null);
    const current = try state.currentRecurrent();
    for (current.buffer[current.offset..][0..current.len]) |byte| try t.expectEqual(@as(u8, 0), byte);
    try state.begin(4);
    try t.expectEqual(peak, b.resident_device_bytes);
}
