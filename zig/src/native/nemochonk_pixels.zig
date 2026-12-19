//! Pixtral RGB bytes to normalized channel-first patches, as in mistral-common's transform_image.
const std = @import("std");

pub const patch = 14;
const mean = [3]f32{ 0.48145466, 0.4578275, 0.40821073 };
const deviation = [3]f32{ 0.26862954, 0.26130258, 0.27577711 };
const Taps = struct { at: [4]usize, weights: [4]f32 };

/// OpenCV INTER_CUBIC uses half-pixel centres, repeated edge pixels and a = -0.75.
fn taps(src: usize, dst: usize, i: usize) Taps {
    const scale = 1.0 / (@as(f64, @floatFromInt(dst)) / @as(f64, @floatFromInt(src)));
    const pos: f32 = @floatCast((@as(f64, @floatFromInt(i)) + 0.5) * scale - 0.5);
    const base = @floor(pos);
    const x = pos - base;
    const a: f32 = -0.75;
    const left = ((a * (x + 1) - 5 * a) * (x + 1) + 8 * a) * (x + 1) - 4 * a;
    const mid = ((a + 2) * x - (a + 3)) * x * x + 1;
    const right = ((a + 2) * (1 - x) - (a + 3)) * (1 - x) * (1 - x) + 1;
    var at: [4]usize = undefined;
    for (&at, 0..) |*p, k| {
        const index = @as(isize, @intFromFloat(base)) + @as(isize, @intCast(k)) - 1;
        p.* = @min(@as(usize, @intCast(@max(0, index))), src - 1);
    }
    return .{ .at = at, .weights = .{ left, mid, right, 1 - left - mid - right } };
}

/// Keep both resize passes in float32, including values outside the byte range.
pub fn prepare(a: std.mem.Allocator, rgb: []const u8, sw: usize, sh: usize, dw: usize, dh: usize) ![]f32 {
    std.debug.assert(sw > 0 and sh > 0 and rgb.len == sw * sh * 3);
    std.debug.assert(dw % patch == 0 and dh % patch == 0);
    const xs = try a.alloc(Taps, dw);
    defer a.free(xs);
    for (xs, 0..) |*t, x| t.* = taps(sw, dw, x);

    // The four source rows are consecutive before clamping, so distinct rows have distinct slots.
    const stride = dw * 3;
    const rows = try a.alloc(f32, 4 * stride);
    defer a.free(rows);
    var keys: [4]usize = @splat(std.math.maxInt(usize));
    const out = try a.alloc(f32, dh * stride);
    for (0..dh) |y| {
        const ys = taps(sh, dh, y);
        for (ys.at) |sy| {
            const slot = sy % 4;
            if (keys[slot] == sy) continue;
            keys[slot] = sy;
            const src = rgb[sy * sw * 3 ..][0 .. sw * 3];
            const row = rows[slot * stride ..][0..stride];
            for (xs, 0..) |t, x| for (0..3) |ch| {
                var v: f32 = 0;
                for (t.at, t.weights) |sx, w| v += @as(f32, @floatFromInt(src[sx * 3 + ch])) * w;
                row[x * 3 + ch] = v;
            };
        }
        for (0..dw) |x| for (0..3) |ch| {
            var v: f32 = 0;
            for (ys.at, ys.weights) |sy, w| v += rows[(sy % 4) * stride + x * 3 + ch] * w;
            const tile = (y / patch) * (dw / patch) + x / patch;
            const dst = ((tile * 3 + ch) * patch + y % patch) * patch + x % patch;
            out[dst] = (v / 255.0 - mean[ch]) / deviation[ch];
        };
    }
    return out;
}

test "nemochonk Pixtral RGB patches match OpenCV float cubic and mistral-common normalization" {
    const a = std.testing.allocator;
    var rgb: [71 * 57 * 3]u8 = undefined;
    for (&rgb, 0..) |*v, i| v.* = @truncate(i * 37 + 11);
    // OpenCV 4.11 CV_32FC3, INTER_CUBIC, then mistral-common 1.13.1 normalize and patch order.
    const up = try prepare(a, rgb[0..12], 2, 2, 28, 28);
    defer a.free(up);
    const down = try prepare(a, &rgb, 71, 57, 56, 28);
    defer a.free(down);
    const indices = [_]usize{ 0, 195, 196, 392, 588, 1176, 2020 };
    const up_ref = [_]f32{ -2.1548064, -0.18650606, -1.1472071, -0.380936, -0.87853384, 0.15868402, -0.05524027 };
    const down_ref = [_]f32{ -0.08304459, -0.00719104, 0.5818179, -0.7358164, 0.99125886, -0.52794886, 0.28197005 };
    for (indices, up_ref, down_ref) |i, u, d| {
        try std.testing.expectApproxEqAbs(u, up[i], 1e-5);
        try std.testing.expectApproxEqAbs(d, down[i], 1e-5);
    }
}

test "nemochonk Pixtral keeps a single RGB pixel across every patch" {
    const a = std.testing.allocator;
    const rgb = [3]u8{ 0, 127, 255 };
    const pixels = try prepare(a, &rgb, 1, 1, 28, 28);
    defer a.free(pixels);
    for (pixels, 0..) |v, i| {
        const ch = (i / (patch * patch)) % 3;
        const value: f32 = @floatFromInt(rgb[ch]);
        try std.testing.expectApproxEqAbs((value / 255.0 - mean[ch]) / deviation[ch], v, 1e-5);
    }
}
