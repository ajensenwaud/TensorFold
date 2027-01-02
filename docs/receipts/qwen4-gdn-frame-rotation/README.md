# Qwen4 CUDA recurrent-frame rotation (#6556)

**Status: not yet qualified on this head.** `TF_QWEN4_GDN_FRAME_ROTATION` stays off by default.
Results are added here only from runs of the reviewed head; earlier builds are not evidence for it.

## What a run records

- Head and base commits, binary SHA-256, GPU and SM, driver, nvcc and Zig versions.
- Checkpoint name, immutable revision, and the SHA-256 of `config.json` and the weight index.
- Exact commands, exit codes and raw logs.

## Released-checkpoint exactness

Build `compile-qwen4-cuda-device` for the head. The baseline is the same runner on `main`, which has neither the layout
options nor a split mode; it prints the same `RELEASE_CASE` lines. `MODEL` is the checkpoint directory.

```sh
BASE/tf-qwen4-cuda-device MODEL resident > main.log 2>&1
python3 tools/zig/qwen4_rotation_receipt.py reference main.log main.json
HEAD/tf-qwen4-cuda-device MODEL resident main.json > off.log 2>&1
HEAD/tf-qwen4-cuda-device MODEL split main.json > on.log 2>&1
python3 tools/zig/qwen4_rotation_receipt.py compare main.log off.log off.json --mode resident
python3 tools/zig/qwen4_rotation_receipt.py compare main.log on.log on.json
```

Each run has 102 scored cases and two warmups: two token sequences, three repeats and every accepted count from 0 to 16.
The verification logits and picks are checked before the commit, then the committed state and the next decode.

### The baseline build

[`baseline-runner.diff`](baseline-runner.diff) is everything added to `main`, at
`74b65c675ce7b4a354528c0a33f1c9c128ba41c1`. It changes no engine, state or kernel source:

- `zig/tests/cuda/qwen4_released_rotation.zig` (new): the head's runner without its split mode and layout options.
- `zig/tests/cuda/qwen4_device_main.zig` (new): an entry point that accepts only `MODEL resident`.
- `zig/build/qwen4_device.zig` and `zig/build/cuda.zig`: the head's `compile-qwen4-cuda-device` step, 13 lines.

```sh
git worktree add --detach ../baseline 74b65c675ce7b4a354528c0a33f1c9c128ba41c1
git -C ../baseline apply "$PWD/docs/receipts/qwen4-gdn-frame-rotation/baseline-runner.diff"
# the same two commands in the head's tree and in ../baseline
zig build compile-qwen4-cuda-device -Doptimize=ReleaseFast -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121
zig build native -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121
```

They write `zig-out/bin/tf-qwen4-cuda-device` and `zig-out/native/bin/tensorfold-native`.

## Speed comparisons

CUDA decode-graph replay is off while rotation is on, for one-row decodes and verifies of 2 to 8 rows. A served speed
comparison therefore measures both changes together, and must say so.

## MTP admission at one tight memory budget

`TENSORFOLD_CUDA_MEMORY_LIMIT_GB` fixes the budget. Start the server once per setting and change nothing else:

```sh
for flag in 0 1; do
  TENSORFOLD_CUDA_MEMORY_LIMIT_GB=GIB TF_QWEN4_GDN_FRAME_ROTATION=$flag TF_QWEN4_GDN_FRAME_ROTATION_METRICS=1 \
    tensorfold-native serve MODEL --context 1024 --parallel 1 --prompt-cache-gib 0 > mtp-$flag.log 2>&1
done
```

The server needs the pinned Qwen4 tokenizer files in `share/tensorfold/tokenizers/qwen4-ultra/` beside its `bin/`.
The `serving ... drafts:` line names the selected mode: `MTP + copies` when the head was admitted, `copies only` when not.
A refused head also logs `Qwen4: MTP drafting is off`. Stop each server cleanly so that it prints its frame memory.

## Results

This receipt covers SM121 (GB10) only. We did not run SM120.

| Gate | SM121 |
|---|---|
| Flag off against `main` | pending |
| Flag on against `main` | pending |
| MTP admission, flag off and on | pending |
