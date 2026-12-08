# `tiger-mixed-ime`

跨平台「虎码二三四码 + 英文混输」整句输入引擎与可视化调参沙盒（纯安全 Rust `#![forbid(unsafe_code)]` 核心）。

参考并融合了 [LeafHW/hufu-ime-rust](https://github.com/LeafHW/hufu-ime-rust) 与 [tyrchen/chime](https://github.com/tyrchen/chime) 的思路。完整架构见 [docs/DESIGN.md](docs/DESIGN.md)，端到端解码方法论与因果归因见 [docs/METHODOLOGY.md](docs/METHODOLOGY.md)，语言模型与神经重排训练手册见 [docs/TRAINING.md](docs/TRAINING.md)。

## 核心特性

1. 全码 2 / 3 / 4 前缀变长派生、4 键复合桥接与柔性兜底：
   - 提供常用字前 2 码 / 前 3 码 / 4 码全码三级入口；26 个一简字的 2 码 `stem`（`我=tu`、`的=un`、`是=ot` 等）支持零开关自动识别：常规 `2/3/4` 混打下携带柔性降权以防误触，连续二码输入时自动切入内部 `2code` 解码通道零惩罚放行。
   - 支持全程 2 码盲打（如 `tutyzhmnxhgjyjjuabziwigg` -> `我用虎码整句输入效率很高`），在 2 码模式下通过零失真 4 键（`2+2`）复合词格网桥接（`ZhCompound2`）与可选开发者扩展词库（`data/packs/developer/`）保住句中冷门字词，也可在句中任意位置补第 3/4 码消歧，或忘记简码时直接打 4 码全码兜底。
2. 双轨英文混输与方案 A 边界键（`'` 与 `;`）：
   - 3+ 字母常用与技术英文（`rust` -> `Rust`、`github` -> `GitHub`、`macos` -> `macOS`、`review`）免切换自动与虎码同轨竞争，支持后文反向消歧。
   - 单引号 `'` 支持纯小写短词刚性包裹（`写个'go'服务`）、大写生造标识符显式收尾（`调用MyRpc'接口`）以及句末免闭合（`提交'pr` + 空格）。
   - 段末敲分号 `;` 钉住 `#2`（连敲轮换 `#3 -> #4 -> #1`），不中断整句连打。
3. 整句冻结窗、五阶 LM、BPE 神经重排与可抢占异步引擎：
   - 整句留在预编辑区按空格一次性上屏，默认 8 键冻结窗（2 码模式 12 键）锁定稳定前文防跳动，自动插入中英边界半角空格，并内置 96 字滚动上下文缓存提升跨句专名连贯性。
   - 支持 `TGRLM05` 紧凑倒序上下文前缀树五阶模型（`26.5 MiB` `trie25m` / `48.1 MiB` `trie48m` / `96.9 MiB` `TGRLM05-Max` `trie98m`，兼容 `TGRLM04`）与 `TGRNN02` 多领域 BPE 二阶段神经重排模型（紧凑默认挂载 `Tiger-Qwen-BPE-8L-v3` `21.2 MB` `e4_l4` Exact-Z、`10L` `25.2 MB`、`16L-768` `77.0 MB`，以及 `8L` `28.8 MB` SNLM 与无损全宽 `Tiger-Qwen3-0.6B-16L` `191.6 MB` / `28L` `309.6 MB` Exact-Z 大容量模型；`Group-64 4-bit` 词嵌入与线性层 + 前缀树 `4x16` / 纯整数 `4x4` `i32` 批量推理 + 跨键位因果 KV 缓存复用），配合 `TGRDCT01` v4 量化零拷贝核心词典（`core.tigerdict` `9.19 MiB`）。当模型文件存在于 `data/` 时自动挂载，也可用 `TIGER_FIVEGRAM_BIN` / `TIGER_NEURAL_BIN` 切换。
   - 内置 `AsyncEngineHost` 两阶段可抢占异步运行时（Rust `process_key_fast`/`poll_refined`、IPC `ProcessKeyFast`/`PollRefined`、HTTP `/api/key_fast` & `/api/poll_refined`、C FFI `tiger_process_key_fast_json`/`tiger_poll_refined_json`）：预编辑击键立即返回一阶段候选并在后台最新覆盖精排，空格与选词上屏同步执行完整二阶段重排（`100%` 上屏精度一致），将交互击键 `p99` 降至 `0.15–0.39 ms`（`std`）/ `<= 2.91 ms`（`2code`）。
4. 本地 `SQLite (WAL)` 个人习惯自学习、扩展领域词库与配套工具链（`crates/tiger-store`）：
   - 内存 `RwLock` 热缓存（`< 100 ns`）+ `SQLite WAL` 持久化，按上屏句数逻辑时钟（`commit_tick` EMA，`habit_half_life_ticks` 默认 `10_000`）衰减、零被动强化（仅记录显式选重、`;` 锁词与纠偏）、保护单字肌肉记忆，并支持上屏后按 `⌫` 降权纠偏、按词遗忘（`POST /api/habits/forget` / `tiger-cli habits forget <query>`）及 `.tigersync` v2 跨设备同步。
   - 领域扩展词库位于 `data/packs/`（如 `data/packs/developer/` 技术中英词表），默认按需开启，支持在设置页、`GET /api/packs` & `POST /api/packs/toggle`、`tiger-cli packs` 以及 `sentence-bench --pack developer` 中热切换与评测。
   - 支持空态（`` `taotie ``）与句中内联反查（`` tuty`tao' ``），提示读音、简全码与按键标注的虎码拆解（如 `我 -> wǒ · tu/tupg · 丿[t] 扌[u] 戈[pg]`），并配备中文智能配对标点（豁免 `3.14`、`12:30`、`snake_case` 与 URL）、`;a`-`;z` 快符及 `/rq`、`/sj`、`/xq` 动态宏。

## 仓库目录结构

```text
tiger-mixed-ime/
├── crates/
│   ├── tiger-types/    # 跨模块共享数据结构与配置契约
│   ├── tiger-mmap/     # 隔离式只读 mmap 缓冲抽象（使上层核心 crate 全程保持 #![forbid(unsafe_code)]）
│   ├── tiger-store/    # SQLite (WAL) 自学习库、拼音拆根反查、智能标点、快符短语引擎
│   ├── tiger-core/     # 虎码分层字典 (TGRDCT01 v4)、TGRLM05/TGRLM04/TCSKNM03 五阶与 TGRNN02/TGRNN01 神经重排、束搜索、状态机与 AsyncEngineHost
│   ├── tiger-ipc/      # 面向跨平台输入法外壳的 JSON IPC 协议与传输层（含 ProcessKeyFast / PollRefined）
│   ├── tiger-ffi/      # 面向 Windows TSF / macOS IMK / Linux Fcitx5 / Android JNI 的 C ABI 封装（include/tiger_ffi.h）
│   ├── tiger-server/   # 后台守护进程（tiger-mixed-ime-daemon）与开发调参沙盒（tiger-sandbox）
│   ├── tiger-cli/      # 命令行配置、自学习词条管理（habits forget）与领域扩展包（packs）控制工具
│   └── tiger-wasm/     # 纯安全 Rust WebAssembly (SIMD128) 浏览器端运行时，支持五阶与神经重排分片热挂载
├── platform/           # 原生输入法外壳（windows/ TSF、macos/ InputMethodKit、linux/ Fcitx5、android/ JNI+IME）
├── web/                # Cloudflare Pages 纯静态 WASM 演示站 Web Worker 与响应头配置
├── data/               # 虎码词表、英文主流词库、三阶/词凝聚度基线、领域扩展包（packs/developer/）、拆根、拼音反查与快符表
├── benchmarks/         # 内置中英混输评测套件（sentences_suite.tsv）与外部评测语料拉取目录
├── colab/              # Google Colab 五阶 LM 构建、Teacher 上界归因与 TGRNN01 GPU/TPU 训练 Notebooks
├── docs/               # DESIGN.md（架构规范）、METHODOLOGY.md（解码方法论）、TRAINING.md（训练手册）、COLAB.md
└── tools/              # 词表/反查表构建、三阶蒸馏、静态站点打包、评测拉取与 Colab 训练脚本
```

## 快速运行

```bash
cargo test --release

# 下载紧凑默认模型组合：TGRLM05 (26.5 MiB) + Tiger-Qwen-BPE-8L-v3 (20.2 MiB, e4_l4 Exact-Z)
hf download p0ny/tiger-mixed-ime \
  tiger-fivegram-trie25m.bin tiger-qwen-bpe-8l-v3.tgrnn \
  --local-dir data/

# 启动本地可视化实打与调参沙盒 (默认监听 http://127.0.0.1:4399)
cargo run --release --bin tiger-sandbox
```

`tiger-sandbox` 也支持通过 `--fivegram <path>` / `--no-fivegram`、`--neural <path>` / `--no-neural`（或 `TIGER_FIVEGRAM_BIN` / `TIGER_NEURAL_BIN`）覆盖默认模型。

### Cloudflare Pages (`*.pages.dev`) 纯静态 WASM 部署

Demo site 可编译为纯静态 WebAssembly（Web Worker + SIMD128）直接部署到 Cloudflare Pages（Build command: `bash tools/build_pages_site.sh`，Build output directory: `pages-dist`）：

```bash
bash tools/build_pages_site.sh
npx wrangler pages deploy pages-dist --project-name tiger-mixed-ime
```

首次访问先以 `core.tigerdict`（`9.19 MiB` `TGRDCT01` v4）秒开基础引擎，后台拉取并缓存 `TGRLM05`（`26.5 MiB` `tiger-fivegram-trie25m.bin`）与 `Tiger-Qwen-BPE-8L-v3`（`20.2 MiB` `tiger-qwen-bpe-8l-v3.tgrnn`）分片后热挂载；二次访问直接命中浏览器 Cache Storage。

## 基准评测

仓库内置两套评测 CLI（均默认 `NOLEARN`，不污染用户自学习库）：

- `sentence-bench`（[crates/tiger-core/src/bin/sentence-bench.rs](crates/tiger-core/src/bin/sentence-bench.rs)）：整句首选率（Top-1 / Wilson 95% CI）、Hit@5、字准确率（CER）、平均码长与逐键延迟（p50 / p99），支持 `--waterfall` 11 阶段因果归因。
- `ime-bench`（[crates/tiger-core/src/bin/ime-bench.rs](crates/tiger-core/src/bin/ime-bench.rs)）：冷启动耗时、RSS 内存占用、逐键/上屏微基准与退格编辑流吞吐。

```bash
python3 tools/fetch_external_benchmarks.py

hf download p0ny/tiger-mixed-ime \
  tiger-fivegram-trie25m.bin tiger-fivegram-trie98m.bin \
  tiger-qwen-bpe-8l-v3.tgrnn tiger-qwen3-0.6b-28l.tgrnn \
  --local-dir data/

# 1. 纯内置 3-gram 评测
TIGER_FIVEGRAM_BIN=/nonexistent cargo run --release --bin sentence-bench -- \
  --no-neural --corpus benchmarks/external/chime_holdout.tsv

# 2. TGRLM05 (26.5 MiB) + Tiger-Qwen-BPE-8L-v3 (20.2 MiB, e4_l4 Exact-Z) 紧凑组合评测并记录 JSONL 历史
TIGER_FIVEGRAM_BIN=data/tiger-fivegram-trie25m.bin cargo run --release --bin sentence-bench -- \
  --neural data/tiger-qwen-bpe-8l-v3.tgrnn \
  --corpus benchmarks/external/chime_holdout.tsv \
  --record benchmarks/history.jsonl --tag tgrlm05-qwen-8l-v3

# 3. 高容量 TGRLM05-Max (96.9 MiB) + Tiger-Qwen3-0.6B-28L (309.6 MB, Exact-Z) 全二码评测
TIGER_FIVEGRAM_BIN=data/tiger-fivegram-trie98m.bin cargo run --release --bin sentence-bench -- \
  --neural data/tiger-qwen3-0.6b-28l.tgrnn --code-mode 2code \
  --fast-seq --corpus benchmarks/external/chime_holdout.tsv

# 4. 微基准（冷启动 / RSS / 延迟分布）
cargo run --release --bin ime-bench
```

### 当前基准结果（`NOLEARN`，整句 Top-1 / 括号内未标注后缀项为 Hit@5）

| 评测集 | 3-gram (`core.tigerdict` v4 `9.2 MiB`) | 3-gram + `8L-v3` (`+20.2 MiB`) | `TGRLM05 trie25m` + `8L-v3` (`46.7 MiB` *紧凑默认*) | `TGRLM05 trie48m` + `10L` / `16L-768` (`72.1–121.5 MiB`) | `TGRLM05-Max` (`96.9 MiB`) + `Qwen-8L` | `TGRLM05-Max` + `Qwen3-0.6B-28L` (`+295.3 MiB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Chime Holdout `std` (`1,010`) | `96.53%` (`99.60%`) | `98.91%` (`99.41%`) | `99.21%` (`100.00%`) | `99.01%` / `99.41%` (`100.00%`) | `99.41%` (`100.00%`) | `99.50%` (`100.00%`) |
| Chime Holdout `2code` (`1,010`) | `71.29%` (`89.01%`) | `84.06%` (`89.11%`) | `92.48%` (`98.51%`) | `93.56%` (`98.91%`) / `93.66%` | `94.46%` (`98.71%`) | `97.13%` (`98.61%` / `97.62%` ctx) |
| 万象语料 `std` (`399`) | `95.99%` (`100.00%`) | `99.25%` (`100.00%`) | `98.25%` (`99.75%`) | `98.75%` / `98.50%` (`99.75%`) | `97.74%` (`100.00%`) | `98.50%` (`100.00%` / `92.73%` `2code`) |
| 虎符 100 `std` (`99`) | `91.92%` (`100.00%`) | `95.96%` (`100.00%`) | `96.97%` (`100.00%`) | `97.98%` / `96.97%` (`100.00%`) | `97.98%` (`100.00%`) | `97.98%` (`100.00%`) |
| 内置混合套件 `std` (`91`) | `93.41%` (`98.90%` / `94.51%` no-case) | `98.90%` (`100.00%`) | `98.90%` (`100.00%`) | `98.90%` / `100.00%` (`100.00%`) | `97.80%` (`98.90%` no-case) | `97.80%` (`98.90%` no-case) |

大体积二进制模型均已 `.gitignore`，预构建权重托管于 Hugging Face [`p0ny/tiger-mixed-ime`](https://huggingface.co/p0ny/tiger-mixed-ime)，从零构建与复现流程见 [docs/TRAINING.md](docs/TRAINING.md) 与 [docs/COLAB.md](docs/COLAB.md)。
