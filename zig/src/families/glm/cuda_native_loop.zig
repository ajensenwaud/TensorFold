//! The glm_loop model type (GLM-5.4, text) on the GLM CUDA engine: full GLM-5.3's adapter with the loop's settings.
const std = @import("std");
const cuda = @import("cuda");
const native = @import("cuda_native.zig");
const sys = @import("sys");
const ranks = @import("cuda_ranks.zig");
const env = sys.env;

pub const model_type = @import("config_loop.zig").model_type;
pub const formats = @import("cuda_native_dsa.zig").formats;
pub const default_context = native.default_context;
pub const ceiling_switch = native.ceiling_switch;
pub const raisedCeiling = native.raisedCeiling;
pub const max_segments = native.max_segments;
pub const prompt_rows = native.prompt_rows;
pub const snap_grid = native.snap_grid;
pub const explains_open = native.explains_open;
pub const Room = native.Room;
pub const Options = native.Options;
pub const takes_drafter = true;
pub const Peer = native.Peer;
pub const LoneRun = native.LoneRun;
pub const Loaded = native.Loaded;
pub const benchmark = native.benchmark;
pub const attach = native.attach;
pub const share_states = native.share_states;
pub const priceWindows = native.priceWindows;
pub const fits = native.fits;
pub const refuse = native.refuse;
pub const kvPool = native.kvPool;
pub const Place = native.Place;
pub const place = native.place;
pub const weightShare = native.weightShare;
pub const capacity = native.capacity;
pub const window_rows = native.window_rows;
pub const snap_bytes = native.snap_bytes;
pub const snap_min_bytes = native.snap_min_bytes;
pub const snap_ready = native.snap_ready;
pub const snap_link = native.snap_link;
pub const snap_charged = native.snap_charged;
pub const snap_spare = native.snap_spare;
pub const snap_reuses = native.snap_reuses;
pub const snap_save = native.snap_save;
pub const snap_restore = native.snap_restore;
pub const share_pool = native.share_pool;
pub const share_attach = native.share_attach;
pub const share_kept_ppm = native.share_kept_ppm;
pub const share_salted = native.share_salted;
pub const snap_drop = native.snap_drop;
pub const startup_phase = native.startup_phase;

/// Defaults that carry a second key set; a value the operator set stands, and the loop refuses it by name.
const defaults = [_][2][:0]const u8{ .{ "TF_KV_PAGES", "off" }, .{ "TF_GLM_PROMPT_PAIR", "0" } };
/// Passes over several streams, which have one stream's second keys: off, and refused here, not in a request.
const together = [_][:0]const u8{ "TF_GLM_SHARED", "TF_GLM_MULTI_FILL", "TF_GLM_PROMPT_MANY" };

/// The environment a loop opens with, a blank value as an unset one; the setting it must refuse, if any.
fn settle() !?[]const u8 {
    for (defaults) |d| if (blank(d[0])) {
        _ = env.setenv(d[0], d[1], 1);
    };
    for (together) |name| {
        if (blank(name)) _ = env.setenv(name, "0", 1);
        if (try sys.environment.value(bool, name, ranks.environment(name), false)) return name;
    }
    return null;
}

fn blank(name: [:0]const u8) bool {
    return std.mem.trim(u8, ranks.environment(name) orelse "", " \t").len == 0;
}

/// The loop's own refusals in words, and the family's.
pub fn explain(ptr: ?*anyopaque, err: anyerror) ?[]const u8 {
    return switch (err) {
        error.LoopSetting => "GLM-5.4 runs each stream alone on BF16 KV rows: unset --kv-cache, TF_KV_PAGES and every TF_GLM_* setting for pages, pairs, solo chunks, graphs, shared rounds, batched prompts or packed weights",
        error.LoopCutShort => "TF_GLM_LAYERS cuts GLM-5.4 after its loop: give all its layers, or a number up to the loop's end",
        else => native.explain(ptr, err),
    };
}

/// Every rank's open: a window a stream, and prompts one at a time.
pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, kernels: ?[]const u8, o: Options) !Loaded {
    if (try settle()) |name| {
        std.log.err("{s}: GLM-5.4 runs no pass over several streams yet: unset it", .{name});
        return error.LoopSetting;
    }
    return native.open(gpa, io, ctx, dir, kernels, o);
}

test "GLM-5.4 config: a pass over several streams is refused at open by its setting; unset and blank are off" {
    const names = [_][:0]const u8{ "TF_KV_PAGES", "TF_GLM_PROMPT_PAIR", "TF_GLM_SHARED", "TF_GLM_MULTI_FILL", "TF_GLM_PROMPT_MANY" };
    const gpa = std.testing.allocator;
    var had: [names.len]?[:0]u8 = @splat(null);
    defer for (names, had) |name, v| if (v) |x| {
        _ = env.setenv(name, x, 1);
        gpa.free(x);
    } else {
        _ = env.unsetenv(name);
    };
    for (names, &had) |name, *v| if (sys.getenv(name)) |x| {
        v.* = try gpa.dupeSentinel(u8, x, 0);
    };
    for ([_]?[:0]const u8{ null, " ", "0" }) |v| {
        for (names) |name| _ = if (v) |x| env.setenv(name, x, 1) else env.unsetenv(name);
        try std.testing.expectEqual(null, try settle());
        for (names[2..]) |name| try std.testing.expectEqualStrings("0", sys.getenv(name).?);
    }
    for (names[2..]) |name| {
        _ = env.setenv(name, "1", 1);
        try std.testing.expectEqualStrings(name, (try settle()).?);
        _ = env.setenv(name, "0", 1);
    }
    try std.testing.expect(explain(null, error.LoopSetting) != null and explain(null, error.RankMismatch) != null);
}
