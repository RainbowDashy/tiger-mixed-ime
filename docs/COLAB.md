# Google Colab GPU and TPU engineering guide

Practical rules for running PyTorch, JAX/XLA, Transformers, and large CPU/RAM jobs on Google Colab without burning Compute Units (CUs), hitting silent OOM crashes, stalling on XLA recompilations, or losing multi-hour runs to disconnects.

## 1. Picking the right machine, shape, and region

### GPU tiers and compute-unit trade-offs

Ranked pick order for LLM inference, sequence scoring, and training:

| Rank | GPU | VRAM and arch | Burn rate | When to pick |
| :---: | :--- | :--- | :---: | :--- |
| 1 | `G4` (`RTX PRO 6000 Blackwell`) | `96 GB` GDDR7 (`sm_120`) | `~8.9 CU/hr` | Top all-around pick. Fits `30B-36B` or multiple `9B-14B` models in native BF16 without slow 4-bit dequantization. Faster than `A100`, half the CU burn of `H100`, and less contested than `A100` pools. |
| 2 | `A100` (`High-RAM 80 GB` -> `Standard 40 GB`) | `80 / 40 GB` HBM2e (`sm_80`) | `~5.3-8.9 CU/hr` | Best prebuilt wheel compatibility. `FlashAttention-2`, `flash-linear-attention`, and `causal-conv1d` ship prebuilt `sm_80` wheels with zero source compilation. |
| 3 | `H100` | `80 GB` HBM3 (`sm_90`, `3.35 TB/s`) | `~18+ CU/hr` | Fastest wall-clock throughput. Promote to `#1` when wall-clock time matters more than CU budget; keep at `#3` otherwise so `pip install` and `25+ GB` weight downloads do not burn `18+ CU/hr`. |
| 4 | `L4` | `24 GB` GDDR6 (`sm_89` Ada) | `~1.7 CU/hr` | Best value per CU. Native BF16, `FlashAttention-2`, and modern Triton kernels at nearly `T4` cost. Top pick for `<=9B` BF16 runs and `<1B` model training. |
| 5 | `T4` *(last resort)* | `15 GB` GDDR6 (`sm_75` Turing) | `~1.3 CU/hr` | Avoid unless higher tiers are exhausted. Lacks hardware BF16 and Ampere+ (`sm_80+`) Triton kernels. |

### Two severe `T4` (`sm_75`) performance cliffs

- `T4` has no hardware BF16 (`9.1x` slowdown), emulating BF16 in software at `2.3 TFLOPS` vs `21 TFLOPS` in native FP16. Always check hardware capability and force `torch.float16` on `T4`:
  ```python
  use_bf16 = torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8
  dtype = torch.bfloat16 if use_bf16 else torch.float16
  ```
- `T4` lacks `sm_80+` Triton kernels (`10x-20x` slowdown), so hybrid linear-attention, Mamba, and DeltaNet layers (such as `Qwen3.5`) silently fall back to sequential Python recurrence on `sm_75`.

### Colab TPU (`v6e-1` Trillium / `v5e-1`) and XLA execution rules

`TPU v6e-1` (`Trillium`: `32 GB` HBM at `1,600 GB/s`, `918 TFLOPS` BF16, `~172 GB` host RAM; `v5e-1`: `16 GB` HBM) is provisioned from deep US/EU TPU pods even when regional GPU pools (such as `asia-southeast1`) return `FAILED_PRECONDITION`. Programmatic `create_runtime` requests can occasionally return transient `UNAVAILABLE` on `V6E1`, so fall back cleanly across `G4 / A100 / L4 / V6E1`.

Follow three XLA rules on every TPU run:

1. Use static shapes via bucket padding. Never feed variable `(B, T)` dimensions to `@jax.jit` or `torch_xla`, because every unseen shape triggers a `30-90s` XLA compilation stall. Pad sequences into `2-3` fixed `(B, T)` buckets (for example `T = 32, 64`) and slice valid rows and positions afterward.
2. Align `d_model`, `d_ff`, and `batch_size` to multiples of `128` or `256` for the `256x256` systolic MXU, run matmuls and activations in `jnp.bfloat16` (accumulating in `float32`), and keep master weights and optimizer state in `float32`.
3. Prefer pure `JAX` + `safetensors` over `torch_xla` or CUDA-only ops. Colab TPU VMs have no CUDA runtime (`bitsandbytes`, `flash-attn`, and custom Triton kernels fail on import or dispatch). Loading dense HuggingFace `.safetensors` shards directly into a static-shape `jax.jit` forward pass (folding homogeneous layers with `jax.lax.scan` and evaluating large-vocabulary output heads via row-chunked `logsumexp` inside `jax.lax.scan` or `jax.lax.map`) avoids `torch_xla` bridge overhead and runs unchanged on TPU and CUDA JAX backends.

### CPU workloads, host-RAM shapes, and region capacity

- Pick `CPU` + `High-RAM` (`50+ GB` RAM) for KenLM counting/pruning, corpus tokenization, and archive builds rather than burning GPU CUs at `0%` GPU utilization.
- `Standard` Colab VMs only allocate `~12.7 GB` of system CPU RAM even when paired with a GPU, so select `High-RAM` whenever loading `>7B` checkpoints or multi-gigabyte datasets.
- Colab assigns GCP zones from your egress IP at runtime creation. Asian egress routes to `asia-southeast1`, where `A100` and `L4` pools frequently dry up at peak hours, whereas US West/Central egress (`us-west1`, `us-central1`) has `10x+` deeper `G4`, `A100`, `H100`, and `L4` capacity.
- Shut down and disconnect the runtime immediately after downloading outputs, because attached idle VMs burn CUs continuously until timeout.

---

## 2. Preventing OOMs (host RAM, GPU VRAM, and disk)

### 1. Host-RAM OOM (`12.7 GB` Linux OOM-killer silent crash)

Calling `from_pretrained` without `low_cpu_mem_usage=True`, defaulting to FP32 weights on CPU, instantiating `from_config(cfg)` directly on CPU, or loading unused vision/audio towers from multimodal checkpoints triggers the Linux OOM-killer (`ABORTED` with zero Python traceback). Pass `low_cpu_mem_usage=True`, an explicit `dtype`, and `device_map="auto"`, load text-only causal classes (`AutoModelForCausalLM` or `cfg.text_config`), and wrap dry-run config checks in `with torch.device("meta"):`:

```python
with torch.device("meta"):
    dry_model = AutoModelForCausalLM.from_config(cfg)  # 0 bytes allocated

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    dtype=dtype,
    low_cpu_mem_usage=True,
    device_map="auto",
).eval()
```

### 2. Output-head logit explosion (`[B, T, V]` VRAM OOM)

Large vocabularies (`152K-262K` tokens) make the output logits tensor larger than the model weights: calling `F.log_softmax(logits.float(), dim=-1)` at `B=256, T=64, V=256K` allocates `16.7 GB` of FP32 memory in one op, and slicing `logits[:, :-1, :].reshape(-1, V)` copies another `8.3 GB` because the sliced tensor is non-contiguous. Pass `use_cache=False` whenever KV cache is unneeded, wrap evaluation in `torch.inference_mode()`, take a zero-copy `.view(B * T, V)`, and chunk `logsumexp` along flattened rows (`2,048` rows per slice) while gathering only target token IDs:

```python
@torch.inference_mode()
def score_sequences(model, input_ids: torch.Tensor, attention_mask: torch.Tensor, row_chunk: int = 2048) -> torch.Tensor:
    logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
    B, T, V = logits.shape
    flat_logits = logits.view(B * T, V)
    targets = torch.nn.functional.pad(input_ids[:, 1:], (0, 1), value=0).reshape(B * T, 1)
    valid = torch.nn.functional.pad(attention_mask[:, :-1] & attention_mask[:, 1:], (0, 1), value=0).bool()

    token_logp = torch.empty(B * T, dtype=torch.float32, device=logits.device)
    for i in range(0, B * T, row_chunk):
        sl = flat_logits[i : i + row_chunk]
        token_logp[i : i + row_chunk] = (
            sl.gather(1, targets[i : i + row_chunk]).squeeze(1).float()
            - torch.logsumexp(sl.float(), dim=-1)
        )
    return (token_logp.view(B, T) * valid).sum(dim=-1)
```

### 3. Jupyter and IPython hidden reference leaks (`del model` keeps VRAM pinned)

IPython caches cell return values in `_`, `__`, `___`, and `_oh`, and retains exception frames in `sys.last_traceback`. A single caught CUDA OOM or bare `model` expression at the end of a cell keeps `10+ GB` pinned in VRAM even after `del model; gc.collect(); torch.cuda.empty_cache()`.

1. Set `os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"` before `import torch` to curb allocator fragmentation.
2. Never leave a model or GPU tensor as the bare final expression of a cell; end cells with `pass` or a scalar print.
3. Clear IPython history and `sys.last_traceback = None` before `empty_cache()`, or restart the kernel session when swapping large models (`~2s`, preserving `/content` and `~/.cache/huggingface` on disk):
```python
import gc, sys
sys.last_traceback = None
if (ip := globals().get("get_ipython", lambda: None)()) is not None:
    ip.user_ns["_oh"].clear()
    for k in ("_", "__", "___"):
        ip.user_ns[k] = None
del model
gc.collect()
torch.cuda.empty_cache()
```

### 4. Sequence-length outliers and padding blowup

One 80-token sequence in an unsorted batch pads 255 12-token sequences by `6.6x`, multiplying activation memory and compute. Sort inputs by token length before batching (inverting the permutation afterward), pack batches dynamically by token budget (`batch_size * max_seq_len <= max_tokens`), and wrap batch execution in half-batch OOM backoff:

```python
step = len(batch_items)
while idx < len(batch_items):
    sub = batch_items[idx : idx + step]
    try:
        out.extend(run_subbatch(sub))
        idx += step
    except torch.cuda.OutOfMemoryError:
        sys.last_traceback = None
        torch.cuda.empty_cache()
        if step == 1:
            raise
        step = max(1, step // 2)
```

### 5. The `bitsandbytes` 4-bit NF4 batch-throughput cliff

`bitsandbytes` 4-bit NF4 fits larger checkpoints onto `15 GB` cards, but unpacks and dequantizes weights on every GEMM, running `5x-15x` slower than native BF16/FP16 at `batch_size >= 64`. Prefer native BF16 on `G4`, `A100`, or `L4` over 4-bit NF4 on `T4` for batched workloads. When 4-bit NF4 is unavoidable, set `bnb_4bit_compute_dtype` to match native hardware (`torch.float16` on `T4`, `torch.bfloat16` on `sm_80+`).

### 6. Local disk exhaustion (`~/.cache/huggingface`)

Pulling two or three `14B-36B` checkpoints (`25-70 GB` each) fills Colab's `~100-200 GB` root disk mid-job. Check `shutil.disk_usage("/")` before every download, and `shutil.rmtree` finished `~/.cache/huggingface/hub/models--*` directories before fetching the next large model.

---

## 3. Timeout-proof execution and pre-flight sanity checks

### 1. Separate weight downloads from GPU initialization

Pre-fetch checkpoints in a standalone step before constructing GPU tensors so slow hub transfers never time out mid-load, and disable Xet when chunked downloads stall:

```python
import os, shutil
from huggingface_hub import snapshot_download

os.environ["HF_HUB_DISABLE_XET"] = "1"
assert shutil.disk_usage("/").free > 40 * 1024**3, "Low root disk (<40 GB free)"
snapshot_download(repo_id=model_id, ignore_patterns=["*.msgpack", "*.h5", "original/*"])
```

### 2. Keep the model resident and chunk the dataset (`~90-120s` per step)

Load the model once into a persistent variable, then process the dataset in `1-2` minute checkpointed slices. Append results to disk (`f.flush(); os.fsync(f.fileno())`) after every slice and skip already-completed IDs on restart so timeouts or disconnects lose at most two minutes of work.

When driving cells programmatically (such as via Colab MCP), pass an explicit `session` and UUID `executionId` so client-side RPC timeouts can reattach to in-flight executions, transfer data files directly over authenticated runtime HTTP rather than base64-encoding blobs inside notebook cells, restart kernel sessions to reclaim leaked VRAM between models, and delete any self-created runtime as soon as artifacts are downloaded.

### 3. Mandatory 64-sample pre-flight probe (5 seconds before any long job)

Run a 5-second probe before any multi-thousand-batch job to verify hardware throughput, project runtime, and catch silent tokenizer or numerical bugs (such as missing `<bos>` attention sinks or accidental FP16 overflow):

```python
import shutil, time, torch

def preflight_probe(model, tok, dataset_texts: list[str], sanity_pairs: list[tuple[str, str]], batch_size: int = 32):
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    free_vram, total_vram = torch.cuda.mem_get_info()
    free_disk = shutil.disk_usage("/").free
    cap = torch.cuda.get_device_capability()
    dtype = next(model.parameters()).dtype

    a = torch.randn((4096, 4096), device="cuda", dtype=dtype)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        _ = a @ a
    torch.cuda.synchronize()
    tflops = (10 * 2 * 4096**3) / (time.perf_counter() - t0) / 1e12
    del a
    print(f"GPU={torch.cuda.get_device_name(0)} sm_{cap[0]}{cap[1]} dtype={dtype} matmul={tflops:.1f} TFLOPS")
    print(f"VRAM free={free_vram / 1e9:.1f}/{total_vram / 1e9:.1f} GB | Disk free={free_disk / 1e9:.1f} GB")
    assert tflops > 8.0, f"Low matmul throughput ({tflops:.1f} TFLOPS); check dtype vs GPU arch"

    by_len = sorted(dataset_texts, key=len)
    sample_64 = by_len[:: max(1, len(by_len) // 64)][:64]
    enc_warm = tok(sample_64[:4], return_tensors="pt", padding=True).to("cuda")
    _ = score_sequences(model, input_ids=enc_warm["input_ids"], attention_mask=enc_warm["attention_mask"])
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    scores = []
    for i in range(0, len(sample_64), batch_size):
        enc = tok(sample_64[i : i + batch_size], return_tensors="pt", padding=True).to("cuda")
        scores.append(score_sequences(model, input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    assert torch.isfinite(torch.cat(scores)).all(), "NaN/Inf detected in pre-flight scores"
    proj_min = (elapsed / len(sample_64)) * len(dataset_texts) / 60.0
    print(f"64 samples in {elapsed:.2f}s -> projected full run ({len(dataset_texts)} items): {proj_min:.1f} min")

    for good, bad in sanity_pairs:
        enc = tok([good, bad], return_tensors="pt", padding=True).to("cuda")
        s_good, s_bad = score_sequences(model, input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).tolist()
        assert s_good > s_bad, f"Sanity pair inverted: {good!r} ({s_good:.2f}) <= {bad!r} ({s_bad:.2f})"
```
