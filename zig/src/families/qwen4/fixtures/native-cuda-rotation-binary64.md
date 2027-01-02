# CUDA rotation oracle provenance

The 16-row rotation oracle is a separate fixture so the established 12-row
`native-cuda-binary64.json` contract remains unchanged.

Regenerate it from the repository root with:

```sh
python3 -I tools/zig/qwen4_reference.py \
  --config zig/src/families/qwen4/fixtures/native-dense.json \
  --tokens 3,5,8,2,13,21,7,9,11,4,6,15,18,10,22,14 \
  --probability cuda --native-scalars
```

The sequence is exactly 16 rows, the full production verification window.
The generator's SHA-256 is
`ebd24c111c584d44c3ed6bdbe733b3244a00c2743a16407ff0d79a20902ae1a8`.
The generated oracle SHA-256 is
`d6cc64e0e4566848c6446923c111ab038abccfd7f65b185dc3a5b72564c6dedd`.

The device gate creates its deterministic nonzero synthetic checkpoint at
runtime from `native-dense.json` using `reader_fixture.writeDir(..., false,
true, false)`, which takes every BF16 value from `source` in
`tests/qwen4/math.zig`. The inputs that fix those values are:

| Input | SHA-256 |
| --- | --- |
| `fixtures/native-dense.json` | `bc5c45008914ee57fb3b2ef865d07996f3cb3b26fb7c2275c84d2f8caf45e35c` |
| `tests/qwen4/math.zig` | `3d55f2d825bbc188c6f32990fc694e84b2d3043f73ad0421427034b933405e01` |

The oracle generator and synthetic checkpoint writer use the same deterministic
name-based BF16 source values. The oracle remains an independent binary64
execution with explicit CUDA BF16 exponential and FP32 scalar nodes.
