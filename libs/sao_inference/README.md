# sao_inference

C++ ONNX Runtime wrappers for Zenon / Whale pipelines.

## FP16 (`whale_cli`)

- **CLI:** `--fp16` or environment variable `SAO_WHALE_FP16=1`.
- **Manifest** (`whale_pipeline_manifest.json`), optional keys under `onnx_files` (paths relative to the manifest directory):
  - `t5_encoder_fp16`, `dit_fp16`, `vae_encoder_fp16`, `vae_decoder_fp16`
- When `--fp16` is set, non-empty `*_fp16` paths are preferred; otherwise the default ONNX path is used and **input/output dtypes are inferred** from each session (float32 vs float16 tensors).
- **NumberEmbedder** uses FP16 weights (cast from fp32 at load) and FP16 linear matmul when FP16 mode is on.
- CUDA EP usually benefits most; CPU FP16 is not always faster.

Parity tests: configure with `-DSAO_BUILD_TESTS=ON`, then `ctest` from the build directory.
