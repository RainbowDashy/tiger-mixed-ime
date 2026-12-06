# `tiger-mixed-ime`

跨平台「虎码二三四码 + 英文混输」整句输入引擎与可视化调参沙盒（Windows First，纯安全 Rust `#![forbid(unsafe_code)]` 核心）。

参考并融合了 [LeafHW/hufu-ime-rust](https://github.com/LeafHW/hufu-ime-rust) 与 [tyrchen/chime](https://github.com/tyrchen/chime) 的思路。完整架构见 [docs/DESIGN.md](docs/DESIGN.md)，端到端解码方法论与因果归因见 [docs/METHODOLOGY.md](docs/METHODOLOGY.md)，语言模型与神经重排训练手册见 [docs/TRAINING.md](docs/TRAINING.md)。

## 核心特性

1. **全码 2 / 3 / 4 前缀变长派生、4 键复合桥接与柔性兜底**：
   - 提供常用字前 2 码 / 前 3 码 / 4 码全码三级入口；26 个一简字的 2 码 `stem`（`我=tu`、`的=un`、`是=ot` 等，`enable_1jian_stem2`）在 `standard` 模式下默认关闭（`false`），在 `2code` 模式下启用。
   - 支持全程 2 码盲打（如 `tutyzhmnxhgjyjjuabziwigg` -> `我用虎码整句输入效率很高`），在 2 码模式下通过零失真 4 键（`2+2`）复合词格网桥接（`ZhCompound2`）与可选开发者扩展词库（`data/packs/developer/`）保住句中冷门字词，也可在句中任意位置补第 3/4 码消歧，或忘记简码时直接打 4 码全码兜底。
2. **双轨英文混输与方案 A 边界键（`'` 与 `;`）**：
   - **免切换同轨识别**：3+ 字母常用与技术英文（`rust` -> `Rust`、`github` -> `GitHub`、`macos` -> `macOS`、`review`）自动与虎码同轨竞争，支持后文反向消歧。
   - **单引号 `'` 刚性包裹与显式收尾**：纯小写短词包裹（`写个'go'服务`）、大写生造标识符显式收尾（`调用MyRpc'接口`）、句末免闭合（`提交'pr` + 空格）。
   - **分号 `;` 句中选重锁**：段末敲 `;` 钉住 `#2`（连敲轮换 `#3 -> #4 -> #1`），不中断整句连打。
3. **整句冻结窗、紧凑五阶 LM、多领域 BPE 神经重排与可抢占异步引擎**：
   - 整句留在预编辑区按空格一次性上屏，默认 8 键冻结窗（2 码模式 12 键）锁定已稳定前文防跳动，自动插入中英边界半角空格，并内置 96 字滚动上下文缓存提升跨句专名连贯性。
   - 支持 `TGRLM04` 倒序上下文前缀树五阶模型（`37.8 MB` 紧凑版 / `138.0 MB` `TGRLM04-Max` 高容量版）与 `TGRNN02` 多领域 BPE 二阶段神经重排模型（同步交互默认挂载 `Tiger-Qwen-BPE-8L` `28.8 MB`，以及无损全宽 `Tiger-Qwen3-0.6B-16L` `191.6 MB` / `28L` `309.6 MB` Exact-Z 大容量模型；`Group-64 4-bit` 量化 + 前缀树 `4x16` FMA3/NEON 批量推理 + 跨键位因果 KV 缓存复用，中英子词直接消歧）。当模型文件存在于 `data/` 时自动挂载，也可用 `TIGER_FIVEGRAM_BIN` / `TIGER_NEURAL_BIN` 切换。
   - 内置 `AsyncEngineHost` 两阶段可抢占异步运行时（Rust `process_key_fast`/`poll_refined`、IPC `ProcessKeyFast`/`PollRefined`、HTTP `/api/key_fast` & `/api/poll_refined`、C FFI `tiger_process_key_fast_json`/`tiger_poll_refined_json`）：预编辑击键立即返回一阶段候选并在后台最新覆盖精排，空格与选词上屏同步执行完整二阶段重排（`100%` 上屏精度一致），将交互击键 `p99` 降至 **`0.39 ms`**（`std`）/ **`2.91 ms`**（`2code`）。
4. **本地 `SQLite (WAL)` 个人习惯自学习、扩展领域词库与配套工具链（`crates/tiger-store`）**：
   - **自学习、逻辑衰减与可控遗忘**：内存 `RwLock` 热缓存（`< 100 ns`）+ `SQLite WAL` 持久化，按上屏句数逻辑时钟（`commit_tick` EMA，`habit_half_life_ticks` 默认 `10_000`）衰减、零被动强化（仅记录显式选重、`;` 锁词与纠偏）、保护单字肌肉记忆，并支持上屏后立刻按 `⌫` 降权纠偏、按词遗忘（`POST /api/habits/forget` / `tiger-cli habits forget <query>`）以及 `.tigersync` v2 跨设备同步。
   - **可选扩展词库（`data/packs/`）**：核心词库保持通用洁净，领域词汇（如 `data/packs/developer/` 技术中英词表）默认按需开启，支持在设置页「扩展词库 (Domain Packs)」、`GET /api/packs` & `POST /api/packs/toggle`、`tiger-cli packs` 以及 `sentence-bench --pack developer` 中热切换与评测。
   - **`` ` `` 引导拼音反查与键位拆根**：支持空态（`` `taotie ``）与句中内联反查（`` tuty`tao' ``），提示读音、简全码与按键标注的虎码拆解（如 `我 -> wǒ · tu/tupg · 丿[t] 扌[u] 戈[pg]`），并自动收入生字拆法本。
   - **中文智能标点与数字豁免**：自动配对 `“”`（空态双击 `''` 配对 `‘’`），中文句末标点顶屏，自动豁免 `3.14`、`12:30`、`snake_case` 与 URL。
   - **快符与自定义短语**：空态 `;a`-`;z` 快符直出，`/rq`、`/sj`、`/xq` 动态日期时间宏，支持在线管理自定义短语。

## 仓库目录结构

```text
tiger-mixed-ime/
├── crates/
│   ├── tiger-types/    # 跨模块共享数据结构与配置契约
│   ├── tiger-store/    # SQLite (WAL) 自学习库、拼音拆根反查、智能标点、快符短语引擎
│   ├── tiger-core/     # 虎码分层字典、TGRLM04/TCSKNM03 五阶与 TGRNN02/TGRNN01 神经重排、束搜索、状态机与 AsyncEngineHost
│   ├── tiger-ipc/      # 面向跨平台输入法外壳的 JSON IPC 协议与传输层（含 ProcessKeyFast / PollRefined）
│   ├── tiger-ffi/      # 面向 Windows TSF / macOS IMK / fcitx5 的 C ABI 封装（include/tiger_ffi.h）
│   └── tiger-server/   # 后台守护进程（`tiger-mixed-ime-daemon`：IPC + 精简设置页 + 托盘）与开发调参沙盒（`tiger-sandbox`）
├── data/               # 虎码词表、英文技术词库、三阶/词凝聚度基线、拆根与反查表
├── docs/               # DESIGN.md（架构规范）、METHODOLOGY.md（解码方法论）、TRAINING.md（训练手册）、COLAB.md
└── tools/              # 语料构建、评测拉取与 Colab 训练脚本
```

## 快速运行

```bash
# 运行全工作区单元测试
cargo test --release

# 下载 demo site 默认模型组合：TGRLM04 (37.8 MB) + Tiger-Qwen-BPE-8L (28.8 MB)
hf download p0ny/tiger-mixed-ime \
  tiger-fivegram-trie35m.bin tiger-qwen-bpe-8l.tgrnn \
  --local-dir data/

# 启动本地可视化实打与调参沙盒 (默认监听 http://127.0.0.1:4399，自动优先挂载 TGRLM04 + Tiger-Qwen-BPE-8L)
cargo run --release --bin tiger-sandbox
```

> `tiger-sandbox` 也支持通过 `--fivegram <path>` / `--no-fivegram`、`--neural <path>` / `--no-neural`（或 `TIGER_FIVEGRAM_BIN` / `TIGER_NEURAL_BIN`）覆盖默认模型。

### Cloudflare Pages (`*.pages.dev`) 纯静态 WASM 部署

Demo site 支持编译为纯静态 WebAssembly（Web Worker + SIMD128），零后端服务器直接部署到 Cloudflare Pages：

```bash
# 一键构建静态产物到 pages-dist/（自动拉取 TGRLM04 + Tiger-Qwen-BPE-8L 并切片至 < 25 MiB）
bash tools/build_pages_site.sh

# 通过 Wrangler 直接部署到 *.pages.dev
npx wrangler pages deploy pages-dist --project-name tiger-mixed-ime
```

也可以在 Cloudflare Pages 控制台关联本 Git 仓库：
- **Build command**: `bash tools/build_pages_site.sh`
- **Build output directory**: `pages-dist`

浏览器首次打开时会先用 `core.tigerdict` 秒开基础引擎，后台自动拉取并缓存 `TGRLM04`（`37.8 MB`）与 `Tiger-Qwen-BPE-8L`（`28.8 MB`）分片后热挂载；二次访问直接命中浏览器 Cache Storage。

## 基准评测

仓库内置两套评测 CLI（均默认 `NOLEARN`，不污染用户自学习库）：

- `sentence-bench`（[crates/tiger-core/src/bin/sentence-bench.rs](crates/tiger-core/src/bin/sentence-bench.rs)）：整句首选率（Top-1 / Wilson 95% CI）、Hit@5、字准确率（CER）、平均码长与逐键延迟（p50 / p99），支持 `--waterfall`（11 阶段因果归因，见 [docs/METHODOLOGY.md](docs/METHODOLOGY.md)）、内置 [benchmarks/sentences_suite.tsv](benchmarks/sentences_suite.tsv) 及外部语料。
- `ime-bench`（[crates/tiger-core/src/bin/ime-bench.rs](crates/tiger-core/src/bin/ime-bench.rs)）：冷启动耗时、RSS 内存占用、逐键/上屏微基准与退格编辑流吞吐。

```bash
# 拉取外部开源语料（Chime holdout、万象、虎符 100/50k）到 benchmarks/external/（已 gitignore）
python3 tools/fetch_external_benchmarks.py

# 从 Hugging Face 下载预构建五阶与二阶段神经重排模型到 data/（已 gitignore）
hf download p0ny/tiger-mixed-ime \
  tiger-fivegram-trie135m.bin tiger-qwen-bpe-8l.tgrnn tiger-qwen3-0.6b-28l.tgrnn \
  --local-dir data/

# 1. 纯内置 3-gram 评测
TIGER_FIVEGRAM_BIN=/nonexistent cargo run --release --bin sentence-bench -- \
  --no-neural --corpus benchmarks/external/chime_holdout.tsv

# 2. TGRLM04 (37.8 MB) + Tiger-Qwen-BPE-8L (28.8 MB) 评测，并记录到 JSONL 历史
TIGER_FIVEGRAM_BIN=data/tiger-fivegram-trie35m.bin cargo run --release --bin sentence-bench -- \
  --neural data/tiger-qwen-bpe-8l.tgrnn \
  --corpus benchmarks/external/chime_holdout.tsv \
  --record benchmarks/history.jsonl --tag tgrlm04-qwen-8l

# 3. 高容量 TGRLM04-Max (138.0 MB) + Tiger-Qwen3-0.6B-28L (309.6 MB, Exact-Z) 全二码评测
TIGER_FIVEGRAM_BIN=data/tiger-fivegram-trie135m.bin cargo run --release --bin sentence-bench -- \
  --neural data/tiger-qwen3-0.6b-28l.tgrnn --code-mode 2code \
  --fast-seq --corpus benchmarks/external/chime_holdout.tsv

# 4. 运行微基准（冷启动 / RSS / 延迟分布）
cargo run --release --bin ime-bench
```

### 当前基准结果（`NOLEARN`，整句 Top-1 / 括号内为 Hit@5）

| 评测集 | 3-gram (`11 MB`) | 3-gram + `Qwen-8L` (`+28.8 MB`) | `TGRLM04` (`37.8 MB`) + `Qwen-8L` | `TGRLM04-Max` (`138 MB`) + `Qwen-8L` *(交互默认)* | `TGRLM04-Max` + `Qwen3-0.6B-16L` (`+191.6 MB`) | `TGRLM04-Max` + `Qwen3-0.6B-28L` (`+309.6 MB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Chime Holdout `std`** (`1,010`) | `96.53%` (`99.60%`) | `98.81%` (`99.70%`) | `99.11%` (`100.00%`) | `99.41%` (`100.00%`) | `99.41%` (`100.00%`) | **`99.50%`** (`100.00%`) |
| **Chime Holdout `2code`** (`1,010`) | `71.29%` (`89.01%`) | `85.74%` (`90.30%`) | `92.87%` (`97.92%`) | `94.46%` (`98.71%`) | `95.45%` (`98.71%` / `96.04%` ctx) | **`97.13%`** (`98.61%` / **`97.62%`** ctx) |
| **万象语料 `std`** (`399`) | `95.99%` (`100.00%`) | **`99.50%`** (`100.00%`) | `98.50%` (`99.75%`) | `97.74%` (`100.00%`) | `98.25%` (`100.00%`) | `98.50%` (`100.00%` / **`92.73%`** `2code`) |
| **虎符 100 `std`** (`99`) | `91.92%` (`100.00%`) | `96.97%` (`100.00%`) | `97.98%` (`100.00%`) | `97.98%` (`100.00%`) | **`98.99%`** (`100.00%`) | `97.98%` (`100.00%`) |
| **内置混合套件 `std`** (`91`) | `93.41%` (`98.90%` / `94.51%` no-case) | **`97.80%`** (`98.90%`) | **`97.80%`** (`98.90%`) | **`97.80%`** (`98.90%`) | **`97.80%`** (`98.90%`) | **`97.80%`** (`98.90%`) |

> **可选模型挂载**：大体积二进制模型均被 `.gitignore` 忽略，预构建权重托管于 Hugging Face [`p0ny/tiger-mixed-ime`](https://huggingface.co/p0ny/tiger-mixed-ime)。从零构建、裁剪、量化蒸馏与评测复现流程见 [docs/TRAINING.md](docs/TRAINING.md) 与 [docs/COLAB.md](docs/COLAB.md)（支持 `TIGER_FIVEGRAM_BIN` 挂载 `TGRLM04-Max` `138.0 MB`、`TGRLM04` `37.8 MB` 或 `TCSKNM03` 五阶模型，及 `TIGER_NEURAL_BIN` 挂载 `TGRNN02` `Tiger-Qwen3-0.6B-28L` `309.6 MB` / `16L` `191.6 MB`、`Tiger-Qwen-BPE-8L` `28.8 MB` 或轻量 `TGRNN01` `Tiger-Micro-4L/6L` 二阶段重排模型）。
