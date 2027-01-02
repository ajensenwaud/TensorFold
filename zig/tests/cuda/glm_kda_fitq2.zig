//! glm-kda-fitq2 (GPU): FITQ 2.0 q, k, v and o through the GLM loader and KDA block on 1 and 2 ranks, against core.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const check = @import("check.zig");
const glm = @import("glm_cuda");
const Rig = @import("exl3_candidate_tests.zig").Rig;
const codes = core.fitq.v2.codes;
const fitq = glm.fitq_load;
const dk = glm.kda.dk;

const model = "model.language_model.";
const names = [_][]const u8{ "q_proj", "k_proj", "v_proj", "o_proj" };
const most_rows = 130; // past the kernels' 128-row launch
const counts = [_]usize{ 1, 2, 17, most_rows };

/// One layer's stored projections, and their records as the manifest gives them.
const Source = struct {
    a: std.mem.Allocator,
    ck: core.Checkpoint,
    signs: core.Checkpoint,
    layer: u32,
    dims: usize,
    heads: usize,
    records: [4]fitq.Record = undefined,
    dense: [4][]f32 = undefined, // [n][k], decoded in FP64

    fn open(a: std.mem.Allocator, gpu: check.Gpu, dir: []const u8, layer: u32) !Source {
        const at = try std.fmt.allocPrint(a, model ++ "layers.{d}.self_attn.", .{layer});
        const signs = try std.fmt.allocPrint(a, "L{d}.in.self_attn.", .{layer});
        var s: Source = .{ .a = a, .ck = try core.Checkpoint.openModelPrefixes(gpu.gpa, gpu.io, dir, &.{at}), .signs = try core.Checkpoint.openModelPrefixes(gpu.gpa, gpu.io, dir, &.{signs}), .layer = layer, .dims = 0, .heads = 0 };
        errdefer s.close();
        for (names, &s.records, &s.dense) |name, *r, *out| {
            const full = try std.fmt.allocPrint(a, "{s}{s}.weight", .{ at, name });
            const tiles = try s.part(full, ".streams");
            const n = tiles.dim(1) * 16;
            const k = tiles.dim(0) * 16;
            const code: codes.Code = for ([_]codes.Code{ .fq4, .fq6 }) |c| {
                if (c.spec().W == tiles.dim(2)) break c;
            } else return error.UnsupportedCode;
            r.* = .{ .name = full, .kind = .@"packed", .layer = layer, .role = "linear_attn", .rank = 2, .shape = @splat(0), .code2 = code, .unit = code.spec().unit64(), .rot_in = 128, .rot_out = 128 };
            r.shape[0], r.shape[1] = .{ n, k };
            r.sign_in = try std.fmt.allocPrint(a, "{s}{s}", .{ signs, if (name[0] == 'o') "o_proj" else "q_proj" }); // q's are k's and v's too
            const in = try s.signs.get(try std.fmt.allocPrint(a, "{s}.signs", .{r.sign_in.?}));
            out.* = try a.alloc(f32, n * k);
            const scratch = try gpu.gpa.alloc(f64, n * k);
            defer gpu.gpa.free(scratch);
            codes.decodeMatrixOriginal(code, tiles.bytes, (try s.part(full, ".s_row")).bytes, in.bytes, (try s.part(full, ".out_signs")).bytes, n, k, 128, 128, code.spec().unit32(), out.*, scratch);
            std.debug.print("layer {d} {s}: {t} {d} x {d}\n", .{ layer, name, code, n, k });
        }
        s.dims = s.records[0].shape[1];
        s.heads = s.records[0].shape[0] / dk;
        std.mem.sort(fitq.Record, &s.records, {}, less);
        return s;
    }

    fn close(s: *Source) void {
        s.ck.close();
        s.signs.close();
    }

    fn part(s: *Source, full: []const u8, suffix: []const u8) !core.checkpoint.Tensor {
        return s.ck.get(try std.mem.concat(s.a, u8, &.{ full, suffix }));
    }

    fn less(_: void, x: fitq.Record, y: fitq.Record) bool {
        return std.mem.lessThan(u8, x.name, y.name);
    }
};

/// One KDA layer of random tiles named as in GLM-5.3-Flash: 64 heads, where half the columns would plan other K splits.
fn synthetic(gpu: check.Gpu, a: std.mem.Allocator, dir: []const u8) !void {
    const dims = 1024;
    const heads = 64;
    const at = model ++ "layers.0.self_attn.";
    const Part = struct { []const u8, []const u8, []const usize };
    const n = heads * dk;
    const parts = [_]Part{
        .{ "L0.in.self_attn.q_proj.signs", "U32", &.{dims / 32} },              .{ "L0.in.self_attn.o_proj.signs", "U32", &.{n / 32} },
        .{ at ++ "q_proj.weight.streams", "U32", &.{ dims / 16, n / 16, 32 } }, .{ at ++ "k_proj.weight.streams", "U32", &.{ dims / 16, n / 16, 32 } },
        .{ at ++ "v_proj.weight.streams", "U32", &.{ dims / 16, n / 16, 48 } }, .{ at ++ "o_proj.weight.streams", "U32", &.{ n / 16, dims / 16, 48 } },
        .{ at ++ "q_proj.weight.out_signs", "U32", &.{n / 32} },                .{ at ++ "k_proj.weight.out_signs", "U32", &.{n / 32} },
        .{ at ++ "v_proj.weight.out_signs", "U32", &.{n / 32} },                .{ at ++ "o_proj.weight.out_signs", "U32", &.{dims / 32} },
        .{ at ++ "q_proj.weight.s_row", "F32", &.{n} },                         .{ at ++ "k_proj.weight.s_row", "F32", &.{n} },
        .{ at ++ "v_proj.weight.s_row", "F32", &.{n} },                         .{ at ++ "o_proj.weight.s_row", "F32", &.{dims} },
        .{ at ++ "f_a_proj.weight", "BF16", &.{ dk, dims } },                   .{ at ++ "g_a_proj.weight", "BF16", &.{ dk, dims } },
        .{ at ++ "f_b_proj.weight", "BF16", &.{ n, dk } },                      .{ at ++ "g_b_proj.weight", "BF16", &.{ n, dk } },
        .{ at ++ "b_proj.weight", "BF16", &.{ heads, dims } },                  .{ at ++ "o_norm.weight", "BF16", &.{dk} },
        .{ at ++ "q_conv1d.weight", "BF16", &.{ n, 1, 4 } },                    .{ at ++ "k_conv1d.weight", "BF16", &.{ n, 1, 4 } },
        .{ at ++ "v_conv1d.weight", "BF16", &.{ n, 1, 4 } },                    .{ at ++ "A_log", "F32", &.{heads} },
        .{ at ++ "dt_bias", "F32", &.{n} },
    };
    var random: std.Random.DefaultPrng = .init(13224);
    var head: std.ArrayList(u8) = .empty;
    var data: std.ArrayList(u8) = .empty;
    try head.append(a, '{');
    for (parts, 0..) |p, i| {
        const from = data.items.len;
        var count: usize = 1;
        for (p[2]) |v| count *= v;
        for (0..count) |_| {
            const v: f32 = 0.01 + 0.02 * random.random().float(f32);
            const word: u32 = if (p[1][0] == 'U') random.random().int(u32) else @bitCast(v);
            try data.appendSlice(a, if (p[1][0] == 'B') std.mem.asBytes(&word)[2..4] else std.mem.asBytes(&word));
        }
        try head.print(a, "{s}\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ if (i == 0) "" else ",", p[0], p[1] });
        for (p[2], 0..) |v, j| try head.print(a, "{s}{d}", .{ if (j == 0) "" else ",", v });
        try head.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ from, data.items.len });
    }
    try head.append(a, '}');
    try head.appendNTimes(a, ' ', std.mem.alignForward(usize, head.items.len, 8) - head.items.len);
    const length: u64 = head.items.len;
    var folder = try std.Io.Dir.cwd().createDirPathOpen(gpu.io, dir, .{});
    defer folder.close(gpu.io);
    try folder.writeFile(gpu.io, .{ .sub_path = "model.safetensors", .data = try std.mem.concat(a, u8, &.{ std.mem.asBytes(&length), head.items, data.items }) });
}

fn bf(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

/// The relative error (by norm) of `got` against `w` [n][k] times `x` [rows][k] in FP64.
fn off(got: anytype, w: []const f32, x: []const u16, rows: usize, n: usize, k: usize) f64 {
    var wrong: f64 = 0;
    var all: f64 = 0;
    for (0..rows) |r| for (0..n) |j| {
        var sum: f64 = 0;
        for (w[j * k ..][0..k], x[r * k ..][0..k]) |a, b| sum += @as(f64, a) * bf(b);
        const g: f64 = got.at(r, j);
        wrong += (g - sum) * (g - sum);
        all += sum * sum;
    };
    return @sqrt(wrong / all);
}

const Columns = struct { // bf16 [rows][stride], from column `from`
    v: []const u16,
    stride: usize,
    from: usize,
    fn at(c: Columns, r: usize, j: usize) f64 {
        return bf(c.v[r * c.stride + c.from + j]);
    }
};
const Sums = struct { // the ranks' fp32 partials added up
    v: []const []const f32,
    n: usize,
    fn at(c: Sums, r: usize, j: usize) f64 {
        var s: f64 = 0;
        for (c.v) |x| s += x[r * c.n + j];
        return s;
    }
};

/// Every rank of `world`: [rows][3 heads 128] bf16 columns in the one-rank order, and the o_proj partials.
const Out = struct { qkv: []u16, o: []const []const f32 };

fn project(gpu: check.Gpu, a: std.mem.Allocator, s: *Source, m: *glm.forward.Modules, st: cuda.Stream, world: usize, rows: usize, x: []const u16, y: []const u16) !Out {
    const n_all = s.heads * dk;
    const out: Out = .{ .qkv = try a.alloc(u16, rows * 3 * n_all), .o = undefined };
    const partials = try a.alloc([]const f32, world);
    for (partials, 0..) |*partial, rank| {
        var c: glm.config.Config = .{};
        c.hidden = @intCast(s.dims);
        c.kda_heads = @intCast(s.heads);
        c.layers = s.layer + 1;
        c.exl3, c.exl3_mul1, c.fitq = .{ true, true, true };
        var pack: fitq.Pack = .{ .header = .{ .arena = undefined, .head = undefined }, .signs = s.signs };
        pack.header.head.records = &s.records;
        pack.header.head.skipped = &.{};
        var w: glm.weights.Weights = .{ .gpa = gpu.gpa, .config = c, .share = try glm.shard.Share.of(&c, rank, world) };
        defer w.deinit();
        defer s.signs = pack.signs; // what it mapped stays the source's to close
        var L: glm.weights.Loader = .{ .gpa = gpu.gpa, .d = gpu.d, .stream = st, .pack_dense = m.pack_dense, .tools = .{ .pack_dense = m.pack_dense, .lane = &m.lane, .mul1 = &m.mul1.? }, .w = &w, .ck = &s.ck, .fitq = &pack };
        defer L.host.deinit(gpu.gpa);
        const l = try L.kda(s.layer);
        glm.kda_block.pad_to = glm.kda_block.alignedWidth(l.heads);
        var r: Rig = .{ .gpu = gpu };
        defer r.deinit();
        const n = l.heads * dk;
        const stride = l.matWidth();
        // the padded stack as Engine.open leaves it, and the scratch as Buffers sizes it
        var held = [1]glm.weights.Layer{undefined};
        held[0].mixer = .{ .kda = l };
        w.layers = &held;
        defer w.layers = &.{};
        try glm.tile.padKdaInputs(&w, gpu.d, st);
        const ready = held[0].mixer.kda;
        try check.expect(ready.split(), "glm-kda-fitq2: a FITQ layer's scratch has no room for its bf16 rest", .{});
        const scratch: glm.kda_block.Scratch = .{ .p = try r.zeros(rows * stride * 2), .ka = try r.zeros(rows * n * 2), .kg = try r.zeros(rows * n * 2), .saves = .{ .out = 0, .state_out = 0, .k = 0, .v = 0, .g = 0, .b = 0 }, .wide = undefined, .mm_part = try r.zeros(rows * @max(stride, s.dims) * 4 * 64), .tmp = try r.zeros(rows * @max(3 * n, stride - 3 * n) * 2) };
        const set: glm.glue.Set = .{ .glue = &m.glue, .linear = .{ .lane = &m.lane }, .copy_rows = m.copy_rows, .mul1 = &m.mul1.?, .prompt = rows >= 128 };
        try glm.kda_block.project(set, st, ready, scratch, try r.put(x[0 .. rows * s.dims]), s.dims, rows);
        // o_proj reads this rank's own columns of `y`, as the chain leaves them
        const lo = w.share.kda.lo * dk;
        const mine = try a.alloc(u16, rows * n);
        for (0..rows) |i| @memcpy(mine[i * n ..][0..n], y[i * n_all + lo ..][0..n]);
        var fill = scratch;
        fill.saves.out = try r.put(mine);
        const sums = try r.zeros(rows * s.dims * 4);
        try glm.kda_block.fill(set, st, ready, fill, 0, rows, sums);
        try st.synchronize();
        const got = try a.alloc(u16, rows * stride);
        try r.get(scratch.p, std.mem.sliceAsBytes(got));
        for (0..rows) |i| for (0..3) |j| @memcpy(out.qkv[(i * 3 + j) * n_all + lo ..][0..n], got[i * stride + j * n ..][0..n]);
        const part = try a.alloc(f32, rows * s.dims);
        try r.get(sums, std.mem.sliceAsBytes(part));
        partial.* = part;
    }
    return .{ .qkv = out.qkv, .o = partials };
}

pub fn run(gpu: check.Gpu, args: []const [:0]const u8) !void {
    var arena: std.heap.ArenaAllocator = .init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const own = ".zig-cache/tmp/glm-kda-fitq2";
    if (args.len < 2) try synthetic(gpu, a, own);
    var s = try Source.open(a, gpu, if (args.len < 2) own else args[0], if (args.len < 2) 0 else try std.fmt.parseInt(u32, args[1], 10));
    defer s.close();
    var m = try glm.forward.Modules.load(gpu.d, gpu.ctx, null, false, false, null);
    defer m.deinit();
    m.mul1 = try glm.mul1.Runtime.init(gpu.d);
    defer glm.kda_block.pad_to = 0;
    var st = try cuda.Stream.init(gpu.d, true);
    defer st.deinit();
    const n = s.heads * dk;
    var random: std.Random.DefaultPrng = .init(5);
    const x = try a.alloc(u16, most_rows * s.dims);
    const y = try a.alloc(u16, most_rows * n);
    for ([_][]u16{ x, y }) |v| for (v) |*e| {
        e.* = core.bf16_round.bits(random.random().floatNorm(f32));
    };
    const near = 2; // rows held against FP64; the rest are held to their own bytes at other row counts
    const whole = try project(gpu, a, &s, &m, st, 1, most_rows, x, y);
    for ([_]usize{ 1, 2 }) |world| {
        const most = if (world == 1) whole else try project(gpu, a, &s, &m, st, world, most_rows, x, y);
        for (counts) |rows| {
            const got = try project(gpu, a, &s, &m, st, world, rows, x, y);
            try check.sameBytes("glm-kda-fitq2: q, k and v by ranks and rows against one rank's longest run", std.mem.sliceAsBytes(got.qkv), std.mem.sliceAsBytes(whole.qkv[0 .. rows * 3 * n]));
            for (got.o, most.o) |part, all| try check.sameBytes("glm-kda-fitq2: o's partial by rows against the longest run's", std.mem.sliceAsBytes(part), std.mem.sliceAsBytes(all[0 .. rows * s.dims]));
            const few = @min(rows, near);
            var worst: f64 = 0;
            for (0..3) |j| {
                const c: Columns = .{ .v = got.qkv, .stride = 3 * n, .from = j * n };
                worst = @max(worst, off(c, s.dense[j], x, few, n, s.dims));
                const other = off(c, s.dense[(j + 1) % 3], x, few, n, s.dims); // the control: another projection's columns
                try check.expect(other > 0.5, "glm-kda-fitq2: {s} reads as {s} too", .{ names[j], names[(j + 1) % 3] });
            }
            const o = off(Sums{ .v = got.o, .n = s.dims }, s.dense[3], y, few, s.dims, n);
            try check.expect(worst < 4e-3 and o < 4e-3, "glm-kda-fitq2: {d} ranks, {d} rows: q, k, v off by {e}, o by {e}", .{ world, rows, worst, o });
            std.debug.print("{d} ranks, {d} rows: q, k, v within {e} of FP64, o within {e}\n", .{ world, rows, worst, o });
        }
    }
    check.pass("glm-kda-fitq2: layer {d}, {d} heads: q, k and v are one rank's bytes on two ranks and at every row count, within bf16 rounding of core's decoder", .{ s.layer, s.heads });
}
