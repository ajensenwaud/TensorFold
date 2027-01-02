# Qwen4 CUDA recurrent-frame rotation (#6556)

**Status: not yet qualified on this head.** `TF_QWEN4_GDN_FRAME_ROTATION` stays off by default.
Results are added here only from runs of the reviewed head; earlier builds are not evidence for it.

## What a run records

- Head and base commits, binary SHA-256, GPU and SM, driver, nvcc and Zig versions.
- Checkpoint name, immutable revision, and the SHA-256 of `config.json` and the weight index.
- Exact commands, exit codes and raw logs.

## Released-checkpoint exactness

Build `compile-qwen4-cuda-device` for the head. The baseline is the same runner on unmodified `main`, which has neither
the layout options nor a split mode; it prints the same `RELEASE_CASE` lines. `MODEL` is the checkpoint directory.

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
