# Distributed Multi-Mac Inference (GGUF RPC & Asymmetric MLX Pipeline)

**heylookitsanllm** supports splitting large models across multiple Apple Silicon Macs connected over Thunderbolt Bridge using two engine-specific mechanisms:

1. **GGUF (`llama.cpp` `ggml-rpc`)**: Offloads a proportion of decoder layers from the primary `llama-server` process to one or more remote `ggml-rpc-server` workers over TCP (`--rpc` and `--tensor-split`).
2. **MLX (`mx.distributed` Asymmetric Pipeline)**: Partitions any native MLX decoder's `layers` list asymmetrically across ranks (`pipeline_ratios`), filtering `.safetensors` shards before `sanitize_weights` so worker ranks materialize only their assigned layer slice and execute in lockstep with Rank 0.

---

## 1. Network Setup (Thunderbolt Bridge)

Connect a Thunderbolt 4 or Thunderbolt 5 cable between the primary Mac (Rank 0 / `llama-server` host) and the secondary Mac (Rank 1 / `ggml-rpc-server` worker).

### Single-Cable Static Subnet (`bridge0`)

Assign static `/24` IPv4 addresses on the `Thunderbolt Bridge` interface (`bridge0`) so discovery does not depend on mDNS or link-local addressing:

```bash
# On the primary Mac:
sudo networksetup -setmanual "Thunderbolt Bridge" <primary-ip> 255.255.255.0

# On the secondary Mac:
sudo networksetup -setmanual "Thunderbolt Bridge" <worker-ip> 255.255.255.0
```

Verify connectivity and local binaries from the primary Mac using [`scripts/distributed_probe.py`](../../scripts/distributed_probe.py):

```bash
uv run python scripts/distributed_probe.py preflight --peer <worker-ip>:50052
```

### Multi-Cable Note (Why RSTP Blocks a Second Cable in `bridge0`)

By default, macOS places all Thunderbolt Ethernet ports (`en2`, `en3`, …) into a single virtual switch (`bridge0`) with Rapid Spanning Tree Protocol (RSTP) enabled. Connecting a second Thunderbolt cable between the same two Macs creates a Layer-2 loop, so macOS places the second link into `blocking` state.

To use two physical Thunderbolt cables simultaneously:
1. Remove the two Thunderbolt ports from `Thunderbolt Bridge` in macOS Network Settings on both machines.
2. Assign two separate point-to-point `/30` subnets (one per cable).
3. For `mlx.launch` (`ring` backend), list both IPs in the `"ips"` array of `hosts.json`: `mlx.core.distributed` opens parallel TCP sockets per IP and stripes ring sends across both cables.

---

## 2. Distributed GGUF via `ggml-rpc` (`rpc` & `tensor_split`)

### How It Works

- **Build**: [`scripts/build_llama.py`](../../scripts/build_llama.py) configures `llama.cpp` with `-DGGML_RPC=ON` and builds both `llama-server` and `ggml-rpc-server` into `~/.heylook/llama.cpp/build/bin/`.
- **Worker Daemon**: [`scripts/rpc_worker.sh`](../../scripts/rpc_worker.sh) launches `ggml-rpc-server` on the secondary Mac with `-c` (local SSD tensor caching keyed by FNV-1a hash) enabled by default, so subsequent model reloads read cached tensors from the worker's local SSD instead of re-streaming weights over the wire.
- **Device Ordering (`src/llama.cpp`)**: `llama.cpp` enumerates `ggml-rpc` endpoints **before** the local Metal GPU. Consequently, in a 2-device setup (`rpc` + local Metal), the **first** number in `tensor_split` is the remote RPC worker's share and the **last** number is the local Metal GPU's share (e.g., `tensor_split = "20,80"` puts 20% of offloaded layers on the remote RPC worker and 80% on local Metal).
- **Pre-Flight & Memory Fit**:
  - [`LlamaServerProvider._load_once`](../../src/heylook_llm/providers/llama_server_provider.py) verifies TCP reachability to every `host:port` in `rpc` before spawning `llama-server`, raising a descriptive `RuntimeError` if a worker is unreachable.
  - [`ram_fit.local_weight_fraction`](../../src/heylook_llm/ram_fit.py) scales the primary model weights by `weights[-1] / sum(weights)` when `rpc` and `tensor_split` are set, while keeping `mmproj_path` and `draft_model_path` sidecars at 100% local weight.

### Step-by-Step Guide (GGUF RPC)

1. **On the secondary Mac**, build (once) and start the RPC worker:
   ```bash
   uv run python scripts/build_llama.py
   ./scripts/rpc_worker.sh --host <worker-ip> --port 50052
   ```
2. **On the primary Mac**, probe reachability and local memory fit before editing config:
   ```bash
   uv run python scripts/distributed_probe.py gguf-rpc \
     --peer <worker-ip>:50052 \
     --model <model-id-or-gguf-path> \
     --tensor-split 20,80
   ```
3. **Configure `rpc` in `heylook.toml`** (inside a `[[models]]` entry, because `rpc` is `file_only=True` and stripped from untrusted `model.heylook.toml` sidecars at discovery; `tensor_split` may live in either `heylook.toml` or `model.heylook.toml`):
   ```toml
   [[models]]
   id = "<model-id>"
   provider = "gguf"
   [models.config]
   model_path = "/path/to/model.gguf"
   rpc = "<worker-ip>:50052"
   tensor_split = "20,80"
   ```
   *(Note: `rpc` is `file_only=True` and `ui="hidden"` because it directs `llama-server` to open outbound TCP connections; `tensor_split` is `ui="advanced"` and can be adjusted live in the web UI's **Models $\to$ Configure** panel with real-time **Memory fit** feedback.)*

---

## 3. Asymmetric MLX Pipeline Parallelism (`pipeline_ratios`)

### How It Works

Upstream `mlx-lm` and `mlx-vlm` assume homogeneous tensor parallelism (`all_sum` on every attention and MLP block) or equal 50/50 pipeline splits. On an asymmetric pair (such as a high-memory primary Mac and a smaller secondary Mac), tensor parallelism throttles the faster GPU to the slower GPU and fires two collectives per layer.

Instead, [`src/heylook_llm/providers/common/mlx_pipeline.py`](../../src/heylook_llm/providers/common/mlx_pipeline.py) implements **model-agnostic asymmetric pipeline parallelism**:

- **Fast Metal Synchronization**: [`enable_fast_metal_synch`](../../src/heylook_llm/providers/common/mlx_pipeline.py) sets `MLX_METAL_FAST_SYNCH=1` before Metal device initialization so cross-stream synchronization uses 4-byte shared-memory atomic fences (`Fence` in `mlx/backend/metal/fence.cpp`) rather than `MTLSharedEvent` command-buffer splits.
- **Pre-Sanitize Selective Shard Loading**: [`selective_pipeline_load`](../../src/heylook_llm/providers/common/mlx_pipeline.py) wraps `mx.load` inside [`selective_safetensors_load_scope`](../../src/heylook_llm/providers/common/mlx_pipeline.py) during model loading through `models/registry.py`. Shards and tensor keys belonging to off-rank decoder layers (`layers.{i}`) or Rank-0-only modules (`vision_tower`, `embed_tokens`, `lm_head`, `norm`) are dropped *before* `sanitize_weights` runs, preventing worker ranks from materializing or evaluating Rank 0's weights.
- **Zero-Parameter Off-Rank Layers & Prefix-Cache Stubs**:
  - [`apply_asymmetric_pipeline`](../../src/heylook_llm/providers/common/mlx_pipeline.py) replaces off-rank entries in `language_model.model.layers` with [`_PassThroughLayer`](../../src/heylook_llm/providers/common/mlx_pipeline.py) (preserving `self_attn.rotary_emb` stubs for models that inspect rotary embeddings on layer 0), replaces worker `embed_tokens`/`norm`/`lm_head` with [`_IdentityEmbed`](../../src/heylook_llm/providers/common/mlx_pipeline.py), and repoints architecture probe indices (`fa_idx`, `ssm_idx`, `swa_idx`) into the rank's owned layer slice.
  - Off-rank cache slots use [`_OffsetStubCache`](../../src/heylook_llm/providers/common/mlx_pipeline.py), which integrates with `b1_runner` and `PrefixCacheStore` (`nbytes = 0`) with zero GPU memory allocation.
- **DAG-Safe Point-to-Point Hand-Offs (`mx.depends`)**:
  - Neither `mx.distributed.send` nor `mx.distributed.recv_like` adds an edge to its reference input in MLX's C++ computation graph (`mlx/distributed/ops.cpp`). [`attach_send_dependency`](../../src/heylook_llm/providers/common/mlx_pipeline.py) and [`_FinalStageRecvWrapper`](../../src/heylook_llm/providers/common/mlx_pipeline.py) bind both the boundary `Send` and the final-stage `Recv` into Rank 0's last owned layer cache (`caches[end_layer - 1]`) via `mx.depends` (via a weakref on Rank 0's final `_OffsetStubCache`, refreshed by `_coordinated_call` after `PrefixCacheStore.lookup_full()` restores a fresh stub) so `b1_runner` chunked prefill (`mx.eval([c.state for c in prompt_cache])`, which discards `logits`) can never dead-code-eliminate `Recv(h)`.
- **Lockstep Rank 0 $\to$ Rank 1 Coordinator & Multi-Turn APC Sync (`B=1` Undrafted)**:
  - [`install_rank0_step_coordinator`](../../src/heylook_llm/providers/common/mlx_pipeline.py) broadcasts a compact `int32` control header (carrying batch size, sequence length, cache offset, and optional M-RoPE `position_ids` / `rope_deltas`) from Rank 0 before each `language_model` forward pass so [`run_pipeline_worker_loop`](../../src/heylook_llm/providers/common/mlx_pipeline.py) on Rank 1 executes its layer slice (`layers[K..L-1]`) in lockstep without running tokenization, the vision tower, or sampling.
  - **Undrafted `B=1` Pipeline Contract (`v2.0.497`):** Multi-rank distributed MLX runs strictly `B=1` and **undrafted** — `MLXProvider._load_drafter()` skips loading any configured drafter (`drafter_skipped`) when `_pipeline_group.size() > 1`, and `vlm_engine.drafting_blocker_info(..., pipeline_parallel=True)` enforces `"pipeline_parallel"` in `b1_runner`. Cross-rank speculative opcodes and dead `B > 1` `BatchGenerator` stub methods were removed to eliminate ring ordering deadlocks and simplify the lockstep protocol. If `MLXProvider.load_model()` fails after Rank 0 initializes the pipeline group, it best-effort sends `CMD_UNLOAD_MODEL` so Rank 1 unwinds cleanly instead of staying wedged. Control-port transfers use bounded socket timeouts (`CONTROL_STREAM_TIMEOUT_S = 300.0`).
  - [`install_rank0_apc_sync`](../../src/heylook_llm/providers/common/mlx_pipeline.py) and [`_WorkerSnapshotStore`](../../src/heylook_llm/providers/common/mlx_pipeline.py) synchronize Rank 0's `PrefixCacheStore` (`store` and `lookup_full`) with Rank 1 via `CMD_SAVE_SNAPSHOT` and `CMD_RESTORE_SNAPSHOT` headers, keeping both KV and hybrid-recurrent (`ArraysCache` / Gated DeltaNet) states aligned across multi-turn conversations and branched histories.
- **Persistent Worker Daemon, Live Worker Memory Ceilings, Bidirectional Heal, & `[scan].folders` Catalog Sync**:
  - [`local_worker_ceilings`](../../src/heylook_llm/providers/common/mlx_pipeline.py) and [`probe_worker_ceilings`](../../src/heylook_llm/providers/common/mlx_pipeline.py): the worker control port (`32423`) returns the worker Mac's live Metal working set, max buffer, and reclaimable RAM in `ping` and `prepare_model` replies; [`ram_fit.fit_for_config`](../../src/heylook_llm/ram_fit.py) queries the worker ceiling when sizing a model with `pipeline_ratios` + `pipeline_peers`, adding a `worker_metal_working_set` fit line so the Models page **Memory fit** meter verifies both Rank 0 and Rank 1 before loading.
  - `MLXModelConfig.pipeline_ratios` is exposed as `ui="advanced"` in `/v1/admin/model-options` (while keeping `pipeline_peers` and `rpc` as `file_only=True`, `ui="hidden"`), so you can tune split ratios (e.g. `0.8, 0.2`) directly in the Models $\to$ Configure panel with live dual-node memory fit feedback.
  - [`resolve_default_models_root`](../../src/heylook_llm/providers/common/mlx_pipeline.py) reads `[scan].folders` from each machine's `heylook.toml` so synced files always land in the exact relative folder hierarchy (`<scan_folder>/<vendor>/<model_dir>/...`) configured on that machine.
  - Before entering C++ `mx.distributed.init`, Rank 0 connects to the worker's TCP control socket (`DEFAULT_CONTROL_PORT = 32423` in [`prepare_worker_via_control_port`](../../src/heylook_llm/providers/common/mlx_pipeline.py)). Both machines bidirectionally heal each other's `<scan_folder>/<model_rel_path>` directory: if Rank 0 is missing a `tokenizer_config.json`, `vision_tower`, or `.safetensors` shard that the worker has (`offer_files`), the worker streams it to Rank 0 first; if the worker is missing `config.json`, `tokenizer*`, or Rank 1's assigned `.safetensors` shards (`need_files`), Rank 0 streams them to the worker.
  - [`sync_scan_folders_with_peer`](../../src/heylook_llm/providers/common/mlx_pipeline.py) (invoked via `uv run python scripts/worker_node.py --sync-peer <peer-ip>`) bidirectionally synchronizes missing MLX and GGUF models, `mmproj` projectors, drafters, tokenizers, and `model.heylook.toml` files across both machines' `[scan].folders[0]` trees.
  - [`resolve_host_ordered_peers`](../../src/heylook_llm/providers/common/mlx_pipeline.py) automatically places whichever Mac started `heylookllm` at Rank 0 (`index 0` of `pipeline_peers`).
  - If the worker Mac is unplugged or unreachable, [`can_fallback_to_single_node`](../../src/heylook_llm/ram_fit.py) checks whether the full 100% model fits in the current host's Metal working-set / RAM ceiling: if it fits, `MLXProvider` and `LlamaServerProvider` automatically fall back to single-node execution with a warning; if the model exceeds the current host's solo capacity, model load fails fast with a clear `RuntimeError`.

### Step-by-Step Guide (Daily Single-User Workflow)

1. **On the secondary Mac**, start the unified worker node supervisor (launches both `ggml-rpc-server -c` on `:50052` and `scripts/mlx_pipeline_worker.py --daemon` on `:32423`, auto-detecting the `bridge0` Thunderbolt IP and `[scan].folders[0]` from `heylook.toml`):
   ```bash
   uv run python scripts/worker_node.py
   ```
   *(To bidirectionally sync all missing MLX and GGUF models, tokenizers, vision towers, and `model.heylook.toml` files with the other Mac's `[scan].folders[0]`, add `--sync-peer <other-mac-ip>`, or `--sync-peer <other-mac-ip> --sync-metadata-only` to sync folder structure/configs/tokenizers immediately and stream weight shards on demand.)*
2. **Configure `pipeline_peers` in `heylook.toml`** (or via `HEYLOOK_MLX_PEERS`, because `pipeline_peers` is `file_only=True` and stripped from untrusted `model.heylook.toml` sidecars at discovery; `pipeline_ratios` may live in either `model.heylook.toml` or `heylook.toml`):
   ```toml
   [[models]]
   id = "<model-id>"
   provider = "mlx"
   [models.config]
   model_path = "/path/to/model"
   pipeline_ratios = [0.8, 0.2]
   pipeline_peers = ["<primary-ip>", "<worker-ip>"]
   ```
3. **Start `heylookllm` on whichever Mac you are using as the host**:
   - When you select the model in the Web UI or API, `heylookllm` contacts `<worker-ip>:32423`, streams any missing Rank-1 `.safetensors` shards to the worker's `--models-root` cache (`~/.cache/heylook/models`), and runs distributed inference across both Macs.
   - When you switch models or unload, `heylookllm` sends `CMD_UNLOAD_MODEL` so the worker frees its GPU weights and returns to idle while keeping the daemon and ring ready for the next model.
   - If the secondary Mac is asleep or unplugged, `heylookllm` automatically falls back to single-node mode whenever the full model fits in the host Mac's RAM/Metal budget.

### One-Shot / Diagnostic CLI Modes

1. **Run a 2-rank local parity check on a single Mac**:
   ```bash
   uv run python scripts/distributed_probe.py mlx-local \
     --model Qwen3.5-0.8B-MLX-8bit \
     --ratios 0.8,0.2
   ```
2. **One-shot manual worker mode (`--model-path`)**:
   - On the secondary Mac (`<worker-ip>`, Rank 1):
     ```bash
     uv run python scripts/mlx_pipeline_worker.py \
       --rank 1 --peers <primary-ip>,<worker-ip> \
       --model-path <mlx-model-path> \
       --ratios 0.8,0.2
     ```
   - On the primary Mac (`<primary-ip>`, Rank 0):
     ```bash
     uv run python scripts/mlx_pipeline_worker.py \
       --rank 0 --peers <primary-ip>,<worker-ip> \
       --model-path <mlx-model-path> \
       --ratios 0.8,0.2 \
       --smoke-prompt "The capital of France is"
     ```
3. **Alternative: Launch both ranks from Rank 0 via `mlx.launch` (`hosts.json`, requires passwordless SSH)**:
   ```json
   [
     {"ssh": "localhost", "ips": ["<primary-ip>"]},
     {"ssh": "<worker-ip>", "ips": ["<worker-ip>"]}
   ]
   ```
   ```bash
   uv run python scripts/distributed_probe.py mlx-cluster \
     --hostfile hosts.json \
     --model <mlx-model-id-or-path> \
     --ratios 0.8,0.2
   ```
