# Google Colab GPU & TPU Engineering Guide

Practical rules for running PyTorch, JAX/XLA, Transformers, and large CPU/RAM jobs on Google Colab without burning Compute Units (CUs), hitting silent OOM crashes, stalling on XLA recompilations, or losing multi-hour runs to disconnects.

## 1. Picking the Right Machine, Shape & Region

### GPU Tiers & Compute-Unit Trade-offs

Ranked pick order for LLM inference, sequence scoring, and training:

| Rank | GPU | VRAM & Arch | Burn Rate | When to Pick |
| :---: | :--- | :--- | :---: | :--- |
| **1** | **`G4`** (`RTX PRO 6000 Blackwell`) | `96 GB` GDDR7 (`sm_120`) | `~8.9 CU/hr` | **Top all-around pick.** Fits `30B–36B` or multiple `9B–14B` models in native BF16 without slow 4-bit dequantization. Faster than `A100`, half the CU burn of `H100`, and less contested than `A100` pools. |
| **2** | **`A100`** (`High-RAM 80 GB` -> `Standard 40 GB`) | `80 / 40 GB` HBM2e (`sm_80`) | `~5.3–8.9 CU/hr` | **Gold-standard wheel compatibility.** `FlashAttention-2`, `flash-linear-attention`, and `causal-conv1d` all ship prebuilt `sm_80` wheels with zero source compilation. |
| **3** | **`H100`** | `80 GB` HBM3 (`sm_90`, `3.35 TB/s`) | `~18+ CU/hr` | **Fastest wall-clock throughput.** Promote to `#1` when wall-clock time matters more than CU budget; keep at `#3` otherwise so `pip install` and `25+ GB` weight downloads do not burn `18+ CU/hr`. |
| **4** | **`L4`** | `24 GB` GDDR6 (`sm_89` Ada) | `~1.7 CU/hr` | **Best value per CU.** Native BF16, `FlashAttention-2`, and modern Triton kernels at nearly `T4` cost. `#1` pick for `<=9B` BF16 runs and `<1B` model training. |
| **5** | **`T4`** *(last resort)* | `15 GB` GDDR6 (`sm_75` Turing) | `~1.3 CU/hr` | **Avoid unless higher tiers are exhausted.** Lacks hardware BF16 and Ampere+ (`sm_80+`) Triton kernels (see cliffs below). |

### Two Severe `T4` (`sm_75`) Performance Cliffs

* **No hardware BF16 (`9.1×` slowdown):** `T4` emulates BF16 in software at `2.3 TFLOPS` vs `21 TFLOPS` in native FP16. Always check hardware support and force `torch.float16` on `T4`:
  ```python
  use_bf16 = torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8
  dtype = torch.bfloat16 if use_bf16 else torch.float16
  ```
* **Missing `sm_80+` Triton kernels (`10×–20×` slowdown):** Hybrid linear-attention, Mamba, and DeltaNet layers (such as `Qwen3.5`) require Ampere+ kernels and silently fall back to sequential Python recurrence on `sm_75`.

### Colab TPU (`v6e-1` Trillium / `v5e-1`) & XLA Execution Rules

* **Hardware & region-routing advantage:** **`TPU v6e-1`** (`Trillium`: `32 GB` HBM at `1,600 GB/s`, `918 TFLOPS` BF16, `~172 GB` host RAM; `v5e-1`: `16 GB` HBM) is provisioned from deep US/EU TPU pods even when regional GPU pools (such as `asia-southeast1`) return `FAILED_PRECONDITION`. Programmatic `create_runtime` requests can occasionally return transient `UNAVAILABLE` on `V6E1`, so fall back cleanly across `G4 / A100 / L4 / V6E1`.
* **Three non-negotiable XLA rules:**
  1. **Static shapes only (bucket padding):** Never feed variable `(B, T)` batch dimensions to `@jax.jit` or `torch_xla`—every unseen shape triggers a `30–90s` XLA compilation stall. Pad sequences into `2–3` fixed `(B, T)` buckets (e.g., `T = 32, 64`) and slice valid rows/positions afterward.
  2. **`256×256` Systolic MXU alignment & `bfloat16`:** Align `d_model`, `d_ff`, and `batch_size` to multiples of `128` or `256`, run matmuls and activations in `jnp.bfloat16` (accumulating in `float32`), and keep master weights and optimizer state in `float32`.
  3. **Pure `JAX` + `safetensors` over `torch_xla` / CUDA-only ops:** Colab TPU VMs have no CUDA runtime (`bitsandbytes`, `flash-attn`, and custom Triton kernels fail on import or dispatch). Loading dense HuggingFace `.safetensors` shards directly into a static-shape `jax.jit` forward pass—folding homogeneous layers with `jax.lax.scan` and evaluating large-vocabulary output heads via row-chunked `logsumexp` inside `jax.lax.scan` / `jax.lax.map`—avoids `torch_xla` bridge overhead and runs unchanged on both TPU and CUDA JAX backends.

### CPU Workloads, Host-RAM Shapes & Region Capacity

* **Pure CPU/RAM workloads:** Pick **`CPU` + `High-RAM` (`50+ GB` RAM)** for KenLM counting/pruning, corpus tokenization, and archive builds rather than burning GPU CUs at `0%` GPU utilization.
* **The `Standard` shape cliff (`12.7 GB` host RAM):** `Standard` Colab VMs only allocate **`~12.7 GB` of system CPU RAM**, even when paired with a GPU. Always select **`High-RAM`** when loading `>7B` checkpoints or multi-gigabyte datasets.
* **Region assignment:** Colab assigns GCP zones from your **egress IP at runtime creation**. Asian egress routes to `asia-southeast1`, where `A100` and `L4` pools frequently dry up at peak hours. US West/Central egress (`us-west1`, `us-central1`) has `10×+` deeper `G4`, `A100`, `H100`, and `L4` capacity.
* **Zero idle bleed:** Shut down and disconnect the runtime immediately after downloading outputs. Attached idle VMs burn CUs continuously until timeout.

---

## 2. Preventing OOMs (Host RAM, GPU VRAM & Disk)

### 1. Host-RAM OOM (`12.7 GB` Linux OOM-Killer Silent Crash)

* **Cause:** Calling `from_pretrained` without `low_cpu_mem_usage=True`, defaulting to FP32 weights on CPU, instantiating `from_config(cfg)` directly on CPU, or loading unused vision/audio towers from unified multimodal checkpoints triggers the Linux OOM-killer (`ABORTED` with zero Python traceback).
* **Fix:** Pass `low_cpu_mem_usage=True`, an explicit `dtype`, and `device_map="auto"`. Load text-only causal classes (`AutoModelForCausalLM` or `cfg.text_config`) instead of multimodal wrappers, and wrap dry-run config checks in `with torch.device("meta"):`:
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

### 2. Output-Head Logit Explosion (`[B, T, V]` VRAM OOM)

* **Cause:** Large vocabularies (`152K–262K` tokens) make the output logits tensor larger than the model weights. Calling `F.log_softmax(logits.float(), dim=-1)` at `B=256, T=64, V=256K` allocates **`16.7 GB` of FP32 memory** in one op, and slicing `logits[:, :-1, :].reshape(-1, V)` copies another `8.3 GB` because the sliced tensor is non-contiguous.
* **Fix:** Pass `use_cache=False` whenever KV cache is unneeded (sequence scoring or teacher-forced training), wrap eval in `torch.inference_mode()`, take a zero-copy `.view(B * T, V)`, and **chunk `logsumexp` along flattened rows** (`2,048` rows per slice) while gathering only target token IDs:
  ```python
  @torch.inference_mode()
  def score_sequences(model, input_ids: torch.Tensor, attention_mask: torch.Tensor, row_chunk: int = 2048) -> torch.Tensor:
      logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
      B, T, V = logits.shape
      flat_logits = logits.view(B * T, V)  # zero-copy view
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

### 3. Jupyter / IPython Hidden Reference Leaks (`del model` Keeps VRAM Pinned)

* **Cause:** IPython caches cell return values in `_`, `__`, `___`, and `_oh`, and retains exception frames in `sys.last_traceback`. A single caught CUDA OOM or bare `model` expression at the end of a cell keeps `10+ GB` pinned in VRAM even after `del model; gc.collect(); torch.cuda.empty_cache()`.
* **Fix:**
  1. Set `os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"` **before** `import torch` to curb allocator fragmentation.
  2. Never leave a model or GPU tensor as the bare final expression of a cell (end cells with `pass` or a scalar print).
  3. Clear IPython history and `sys.last_traceback = None` before `empty_cache()`, or **restart the kernel session** when swapping large models (frees `100%` of VRAM in `~2s` while preserving `/content` and `~/.cache/huggingface` on disk):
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

### 4. Sequence-Length Outliers & Padding Blowup

* **Cause:** One 80-token sequence in an unsorted batch pads 255 12-token sequences by `6.6×`, multiplying both activation memory and compute.
* **Fix:** Sort inputs by token length before batching (inverting the permutation afterward), pack batches dynamically by token budget (`batch_size * max_seq_len <= max_tokens`), and wrap batch execution in automatic half-batch OOM backoff:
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

### 5. The `bitsandbytes` 4-bit NF4 Batch-Throughput Cliff

* **Cause:** `bitsandbytes` 4-bit NF4 fits larger checkpoints onto `15 GB` cards, but unpacks and dequantizes weights on every GEMM. At `batch_size >= 64`, dequantization overhead makes 4-bit NF4 **`5×–15×` slower** than native BF16/FP16.
* **Fix:** Prefer native BF16 on `G4`, `A100`, or `L4` over 4-bit NF4 on `T4` for batched workloads. When 4-bit NF4 is unavoidable, set `bnb_4bit_compute_dtype` to match native hardware (`torch.float16` on `T4`, `torch.bfloat16` on `sm_80+`).

### 6. Local Disk Exhaustion (`~/.cache/huggingface`)

* **Cause:** Pulling two or three `14B–36B` checkpoints (`25–70 GB` each) fills Colab's `~100–200 GB` root disk mid-job.
* **Fix:** Check `shutil.disk_usage("/")` before every download, and `shutil.rmtree` finished `~/.cache/huggingface/hub/models--*` directories before fetching the next large model.

---

## 3. Timeout-Proof Execution & Pre-Flight Sanity Checks

### 1. Separate Weight Downloads from GPU Initialization

Pre-fetch checkpoints in a standalone step before constructing GPU tensors so slow hub transfers never time out mid-load. Disable Xet when chunked downloads stall:

```python
import os, shutil
from huggingface_hub import snapshot_download

os.environ["HF_HUB_DISABLE_XET"] = "1"
assert shutil.disk_usage("/").free > 40 * 1024**3, "Low root disk (<40 GB free)"
snapshot_download(repo_id=model_id, ignore_patterns=["*.msgpack", "*.h5", "original/*"])
```

### 2. Keep the Model Resident, Chunk the Dataset (`~90–120s` per Step)

Load the model once into a persistent variable, then process the dataset in `1–2` minute checkpointed slices. Append results to disk (`f.flush(); os.fsync(f.fileno())`) after every slice and skip already-completed IDs on restart so timeouts or disconnects lose at most two minutes of work.

*Automation & teardown hygiene:* When driving cells programmatically (such as via Colab MCP), pass an explicit `session` and UUID `executionId` so client-side RPC timeouts can reattach to in-flight executions, transfer data files directly over authenticated runtime HTTP rather than base64-encoding blobs inside notebook cells, restart kernel sessions to reclaim leaked VRAM between models, and tear down any runtime you created as soon as artifacts are downloaded.

### 3. Mandatory 64-Sample Pre-Flight Probe (5 Seconds Before Any Long Job)

Never launch a multi-thousand-batch job blind. Run a 5-second probe first to verify hardware throughput, project exact runtime, and catch silent tokenizer or numerical bugs (such as missing `<bos>` attention sinks on `Gemma-4` or accidental FP16 overflow):

```python
import shutil, time, torch

def preflight_probe(model, tok, dataset_texts: list[str], sanity_pairs: list[tuple[str, str]], batch_size: int = 32):
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    free_vram, total_vram = torch.cuda.mem_get_info()
    free_disk = shutil.disk_usage("/").free
    cap = torch.cuda.get_device_capability()
    dtype = next(model.parameters()).dtype

    # 1. Matmul TFLOPS check (catches emulated BF16 on T4 ~2.3 TFLOPS vs native >=20 TFLOPS)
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
    assert tflops > 8.0, f"Abnormally low matmul throughput ({tflops:.1f} TFLOPS); check dtype vs GPU arch"

    # 2. 64-sample stratified timing (match true dataset mean length, not head/tail outliers)
    by_len = sorted(dataset_texts, key=len)
    stride = max(1, len(by_len) // 64)
    sample_64 = by_len[::stride][:64]
    enc_warm = tok(sample_64[:4], return_tensors="pt", padding=True).to("cuda")
    _ = score_sequences(model, enc_warm.input_ids, enc_warm.attention_mask)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    scores = []
    for i in range(0, len(sample_64), batch_size):
        enc = tok(sample_64[i : i + batch_size], return_tensors="pt", padding=True).to("cuda")
        scores.append(score_sequences(model, enc.input_ids, enc.attention_mask))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    scores_t = torch.cat(scores)
    assert torch.isfinite(scores_t).all(), "NaN/Inf detected in pre-flight scores"
    proj_min = (elapsed / len(sample_64)) * len(dataset_texts) / 60.0
    print(f"64 samples in {elapsed:.2f}s -> projected full run ({len(dataset_texts)} items): {proj_min:.1f} min")

    # 3. Sanity-pair separation check (catches missing <bos>, bad padding side, or wrong label shift)
    for good, bad in sanity_pairs:
        enc = tok([good, bad], return_tensors="pt", padding=True).to("cuda")
        s_good, s_bad = score_sequences(model, enc.input_ids, enc.attention_mask).tolist()
        assert s_good > s_bad, f"Sanity pair inverted: {good!r} ({s_good:.2f}) <= {bad!r} ({s_bad:.2f})"
```
