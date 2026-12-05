# Tiger Mixed IME (`tiger-mixed-ime`)

跨平台「虎码二三四码 + 英文混输」整句输入引擎与可视化调参沙盒（Windows First，纯安全 Rust `#![forbid(unsafe_code)]` 核心）。

参考并融合了 [LeafHW/hufu-ime-rust](https://github.com/LeafHW/hufu-ime-rust) 与 [tyrchen/chime](https://github.com/tyrchen/chime) 的思路。完整架构见 [docs/DESIGN.md](docs/DESIGN.md)，端到端解码方法论与因果归因见 [docs/METHODOLOGY.md](docs/METHODOLOGY.md)，语言模型与神经重排训练手册见 [docs/TRAINING.md](docs/TRAINING.md)。

## 核心特性

1. **全码 2 / 3 / 4 前缀变长派生、4 键复合桥接与柔性兜底**：
   - 默认启用 26 个一简字 2 码 `stem`（`我=tu`、`的=un`、`是=ot` 等）及常用字前 2 码 / 前 3 码 / 4 码全码三级入口。
   - 支持全程 2 码盲打（如 `tutyzhmnxhgjyjjuabziwigg` -> `我用虎码整句输入效率很高`），在 2 码模式下通过零失真 4 键（`2+2`）复合词格网桥接（`ZhCompound2`）与现代技术词表（`CURATED_TECH_COMPOUNDS`）保住句中冷门字词，也可在句中任意位置补第 3/4 码消歧，或忘记简码时直接打 4 码全码兜底。
2. **双轨英文混输与方案 A 边界键（`'` 与 `;`）**：
   - **免切换同轨识别**：3+ 字母常用与技术英文（`rust` -> `Rust`、`github` -> `GitHub`、`macos` -> `macOS`、`review`）自动与虎码同轨竞争，支持后文反向消歧。
   - **单引号 `'` 刚性包裹与显式收尾**：纯小写短词包裹（`写个'go'服务`）、大写生造标识符显式收尾（`调用MyRpc'接口`）、句末免闭合（`提交'pr` + 空格）。
   - **分号 `;` 句中选重锁**：段末敲 `;` 钉住 `#2`（连敲轮换 `#3 -> #4 -> #1`），不中断整句连打。
3. **整句冻结窗、紧凑五阶 LM、多领域 BPE 神经重排与可抢占异步引擎**：
   - 整句留在预编辑区按空格一次性上屏，默认 8 键冻结窗（2 码模式 12 键）锁定已稳定前文防跳动，自动插入中英边界半角空格，并内置 96 字滚动上下文缓存提升跨句专名连贯性。
   - 支持 `TGRLM04` 倒序上下文前缀树五阶模型（`37.8 MB`）与 `TGRNN02` 多领域 BPE 二阶段神经重排模型（默认 `Tiger-Qwen-BPE-8L`，`28.8 MB`，`Group-64 4-bit` 量化 + 前缀树批量 SIMD 推理，中英子词直接消歧）。当 `data/tiger-qwen-bpe-8l.tgrnn` 存在时由引擎自动挂载，也可用 `TIGER_FIVEGRAM_BIN` / `TIGER_NEURAL_BIN` 切换。
   - 内置 `AsyncEngineHost` 两阶段可抢占异步运行时（Rust `process_key_fast`/`poll_refined`、IPC `ProcessKeyFast`/`PollRefined`、HTTP `/api/key_fast` & `/api/poll_refined`、C FFI `tiger_process_key_fast_json`/`tiger_poll_refined_json`）：预编辑击键立即返回一阶段候选并在后台最新覆盖精排，空格与选词上屏同步执行完整二阶段重排（`100%` 上屏精度一致），将 `TGRLM04 + Tiger-Qwen-BPE-8L` 交互击键 `p99` 从 `36.90 ms` 降至 **`0.39 ms`**（`std`，`94×`）、从 `90.31 ms` 降至 **`2.91 ms`**（`2code`，`31×`）。
4. **本地 `SQLite (WAL)` 个人习惯自学习与配套工具链（`crates/tiger-store`）**：
   - **自学习与退格负反馈**：内存 `RwLock` 热缓存（`< 100 ns`）+ `SQLite WAL` 持久化，记住 `;` 锁词、候选选重与中英同码偏好；上屏后立刻按 `⌫` 自动降权纠偏。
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
│   └── tiger-server/   # 本地零外部框架 HTTP 服务与单文件可视化实打调参沙盒 UI
├── data/               # 虎码词表、英文技术词库、三阶/词凝聚度基线、拆根与反查表
├── docs/               # DESIGN.md（架构规范）、METHODOLOGY.md（解码方法论）、TRAINING.md（训练手册）、COLAB.md
└── tools/              # 语料构建、评测拉取与 Colab 训练脚本
```

## 快速运行

```powershell
# 运行全工作区单元测试
cargo test --release

# 启动本地可视化实打与调参沙盒 (默认监听 http://127.0.0.1:4399)
cargo run --release -p tiger-server
```

## 基准评测

仓库内置两套评测 CLI（均默认 `NOLEARN`，不污染用户自学习库）：

- `sentence-bench`（[crates/tiger-core/src/bin/sentence-bench.rs](crates/tiger-core/src/bin/sentence-bench.rs)）：整句首选率（Top-1 / Wilson 95% CI）、Hit@5、字准确率（CER）、平均码长与逐键延迟（p50 / p99），支持 `--waterfall`（11 阶段因果归因，见 [docs/METHODOLOGY.md](docs/METHODOLOGY.md)）、内置 [benchmarks/sentences_suite.tsv](benchmarks/sentences_suite.tsv) 及外部语料。
- `ime-bench`（[crates/tiger-core/src/bin/ime-bench.rs](crates/tiger-core/src/bin/ime-bench.rs)）：冷启动耗时、RSS 内存占用、逐键/上屏微基准与退格编辑流吞吐。

```bash
# 拉取外部开源语料（Chime holdout、万象、虎符 100/50k）到 benchmarks/external/（已 gitignore）
python3 tools/fetch_external_benchmarks.py

# 从 Hugging Face 下载预构建五阶与二阶段神经重排模型到 data/（已 gitignore）
hf download p0ny/tiger-mixed-ime tiger-qwen-bpe-8l.tgrnn tiger-fivegram-trie35m.bin --local-dir data/

# 1. 纯内置 3-gram 评测
TIGER_FIVEGRAM_BIN=/nonexistent cargo run --release --bin sentence-bench -- \
  --no-neural --app-profile general --corpus benchmarks/external/chime_holdout.tsv

# 2. TGRLM04 (37.8 MB) + Tiger-Qwen-BPE-8L (28.8 MB) 评测，并记录到 JSONL 历史
TIGER_FIVEGRAM_BIN=data/tiger-fivegram-trie35m.bin cargo run --release --bin sentence-bench -- \
  --neural data/tiger-qwen-bpe-8l.tgrnn --app-profile general \
  --corpus benchmarks/external/chime_holdout.tsv \
  --record benchmarks/history.jsonl --tag tgrlm04-qwen-8l

# 3. 运行微基准（冷启动 / RSS / 延迟分布）
cargo run --release --bin ime-bench
```

### 当前基准结果（`AppProfile::General`，`NOLEARN`，整句 Top-1 / 括号内为 Hit@5）

| 评测集 | 3-gram (`11 MB`) | 3-gram + `Tiger-Qwen-BPE-8L` (`+28.8 MB`) | `TGRLM04` (`37.8 MB`) + `Tiger-Qwen-BPE-8L` *(默认推荐)* | `TGRLM04` + `Tiger-Micro-6L` (`+7.9 MB`) | `387 MB` 5-gram + `Tiger-Micro-6L` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Chime Holdout `std`** (`1,010`) | `96.53%` (`99.60%`) | `98.81%` (`99.70%`) | **`99.21%`** (`100.00%`) | `98.81%` (`100.00%`) | **`99.70%`** (`100.00%`) |
| **Chime Holdout `2code`** (`1,010`) | `71.29%` (`89.01%`) | `85.74%` (`90.30%`) | **`92.87%`** (`97.92%`) | `90.79%` (`97.82%`) | **`95.64%`** (`99.60%`) |
| **万象语料 `std`** (`399`) | `95.99%` (`100.00%`) | **`99.50%`** (`100.00%`) | `98.50%` (`99.75%`) | `98.25%` (`99.75%`) | `98.75%` (`100.00%`) |
| **虎符 100 `std`** (`99`) | `91.92%` (`100.00%`) | `96.97%` (`100.00%`) | **`97.98%`** (`100.00%`) | `95.96%` (`100.00%`) | **`97.98%`** (`100.00%`) |
| **内置混合套件 `std`** (`91`) | `93.41%` (`98.90%` / `94.51%` no-case) | **`97.80%`** (`98.90%`) | **`97.80%`** (`98.90%`) | **`97.80%`** (`98.90%`) | **`97.80%`** (`98.90%`) |
| **单核逐键延迟 `p50`（异步 `p99`）** | `~0.12-0.16 ms`（`2code` `0.92 ms`） | `~0.33-0.58 ms`（`2code` 异步 `< 2.9 ms`） | `~0.23-0.31 ms`（`2code` `1.96 ms`；异步 `p99` `0.39` / `2.91 ms`） | `~0.55-0.74 ms` | `~1.78-2.49 ms` |

> **可选模型挂载**：大体积二进制模型均被 `.gitignore` 忽略，预构建权重托管于 Hugging Face [`p0ny/tiger-mixed-ime`](https://huggingface.co/p0ny/tiger-mixed-ime)。从零构建、裁剪、量化蒸馏与评测复现流程见 [docs/TRAINING.md](docs/TRAINING.md) 与 [docs/COLAB.md](docs/COLAB.md)（支持 `TIGER_FIVEGRAM_BIN` 挂载 `TGRLM04` `37.8 MB` 或 `TCSKNM03` `387 MB` 五阶模型，及 `TIGER_NEURAL_BIN` 挂载 `TGRNN02` `Tiger-Qwen-BPE-8L` `28.8 MB` / `12L` `77.4 MB` 或轻量 `TGRNN01` `Tiger-Micro-4L/6L` 二阶段重排模型）。
