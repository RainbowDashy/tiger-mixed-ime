# Tiger Mixed IME (`tiger-mixed-ime`)

跨平台「虎码二三四码 + 英文混输」整句输入方案核心引擎与可视化调参沙盒（Windows First，纯安全 Rust `#![forbid(unsafe_code)]` 核心）。

参考并融合了 [LeafHW/hufu-ime-rust](https://github.com/LeafHW/hufu-ime-rust) 与 [tyrchen/chime](https://github.com/tyrchen/chime) 的核心思路，完整架构见 [docs/DESIGN.md](docs/DESIGN.md)，端到端解码方法论与因果归因见 [docs/METHODOLOGY.md](docs/METHODOLOGY.md)。

## 核心特性

1. **全码 2 / 3 / 4 前缀自由变长派生 + 柔性降权兜底**：
   - 默认启用 26 个一简字 2 码 `stem`（`我=tu`、`的=un`、`是=ot` 等）及常用字前 2 码 / 前 3 码 / 4 码全码三级入口。
   - 支持全程 2 码极速盲打（如 `tutyzhmnxhgjyjjuabziwigg` → `我用虎码整句输入效率很高`），也可在句中任意位置补第 3/4 码精准消歧，或忘记简码时直接打 4 码全码柔性兜底。
2. **双轨英文混输 + 方案 A 轻量边界键（`'` 与 `;`）**：
   - **免切换同轨识别**：3+ 字母常用/技术英文（`rust` → `Rust`、`github` → `GitHub`、`macos` → `macOS`、`review`）自动与虎码同轨竞争，支持后文反向消歧与 5+ 字母拼写微纠错。
   - **单引号 `'` 刚性包裹与显式收尾**：纯小写短词包裹（`写个'go'服务`）、大写生造标识符显式收尾（`调用MyRpc'接口`）、句末免闭合（`提交'pr` + 空格）。
   - **分号 `;` 句中选重锁**：段末敲 `;` 钉住 `#2`（连敲轮换 `#3 -> #4 -> #1`），不中断整句连打。
3. **Chime 式整句预编辑冻结窗 + 盘古空格 + 可选 `TCSKNM03` 五阶语言模型**：
   - 整句留在预编辑区按空格一次性上屏，默认 8 键视野冻结窗锁定已稳定前文防跳动，自动插入中英边界半角空格。
   - 若 `data/sentence-fivegram-mobile.bin`（或环境变量 `TIGER_FIVEGRAM_BIN`）存在，自动激活 `TCSKNM03` 五阶模型（盲测 `test_holdout_10k` 零选重首选率 **97.03%**，中英混输 **94.95%**）。
4. **本地 `SQLite (WAL)` 个人习惯自学习与常用配套工具链（`crates/tiger-store`）**：
   - **自学习与退格负反馈**：内存 `RwLock` 热缓存（`< 100 ns` 零查询开销）+ `SQLite WAL` 持久化，记住 `;` 锁词、候选选重与中英同码偏好；上屏后立刻按 `⌫` 退格自动记录负反馈降权。
   - **`` ` `` 引导拼音反查 + 带键位字根拆解**：支持空态（`` `taotie ``）与句中内联不断流反查（`` tuty`tao' ``），实时提示读音、简全码与按键标注的虎码拆解（如 `我 → wǒ · tu/tupg · 丿[t] 扌[u] 戈[pg]`），并自动收入生字拆法本。
   - **中文智能标点配对与数字豁免**：自动配对 `“”`（空双击 `''` 配对 `‘’`），中文句末标点顶屏，自动豁免 `3.14`、`12:30`、`snake_case` 与 URL。
   - **快符与自定义短语**：空态 `;a`–`;z` 快符直出，`/rq`、`/sj`、`/xq` 动态日期时间宏，支持在线管理自定义短语。

## 仓库目录结构

```text
tiger-mixed-ime/
├── crates/
│   ├── tiger-types/    # 跨模块共享数据结构与配置契约
│   ├── tiger-store/    # SQLite (WAL) 自学习库、拼音拆根反查、智能标点、快符短语引擎
│   ├── tiger-core/     # 虎码分层字典、TCSKNM03 五阶/混合双语 LM、双轨束搜索与会话状态机
│   └── tiger-server/   # 本地零外部框架 HTTP 服务与单文件可视化实打调参沙盒 UI
├── data/               # 虎码官方词表、英文技术词库、三阶/词凝聚度基线、拆根与反查表
├── docs/               # DESIGN.md（架构规范）、METHODOLOGY.md（解码方法论）、TRAINING.md（训练手册）
└── tools/              # 数据构建脚本
```

## 快速运行

```powershell
# 运行全工作区单元测试
cargo test --release

# 启动本地可视化实打与调参沙盒 (默认监听 http://127.0.0.1:4399)
cargo run --release -p tiger-server
```

## 基准评测（Benchmarking）

仓库内置两套评测 CLI（均默认 `NOLEARN`，不污染用户自学习库）：

- `sentence-bench`（[crates/tiger-core/src/bin/sentence-bench.rs](crates/tiger-core/src/bin/sentence-bench.rs)）：整句首选率（Top-1 / Wilson 95% CI）、Hit@5、字准确率（CER）、平均码长与逐键延迟（p50 / p99），支持 `--waterfall`（11 阶段因果归因，详见 [docs/METHODOLOGY.md](docs/METHODOLOGY.md)）、内置 [benchmarks/sentences_suite.tsv](benchmarks/sentences_suite.tsv) 及外部语料。
- `ime-bench`（[crates/tiger-core/src/bin/ime-bench.rs](crates/tiger-core/src/bin/ime-bench.rs)）：冷启动耗时、RSS 内存占用、逐键/上屏微基准与退格编辑流吞吐。

```bash
# 拉取外部开源语料（Chime holdout、万象、虎符 100/50k）到 benchmarks/external/（已 gitignore）
python3 tools/fetch_external_benchmarks.py

# 强制 3-gram 内置模型评测（即使 data/sentence-fivegram-mobile.bin 存在）
TIGER_FIVEGRAM_BIN=/nonexistent cargo run --release --bin sentence-bench -- \
  --app-profile general --corpus benchmarks/external/chime_holdout.tsv

# 5-gram 模式评测（自动挂载 data/sentence-fivegram-mobile.bin），并记录到 JSONL 历史
cargo run --release --bin sentence-bench -- \
  --app-profile general --corpus benchmarks/external/hufu_100.txt \
  --record benchmarks/history.jsonl --tag main-5g

# 运行微基准（冷启动 / RSS / 延迟分布）
cargo run --release --bin ime-bench
```

### 当前基准结果（`AppProfile::General`，`NOLEARN`，整句 Top-1 / 括号内为 Hit@5）

| 评测集 | 3-gram (`11 MB`) | 3-gram + `Tiger-Micro-6L` (`+7.94 MB`) | `TGRLM04` (`37.8 MB`) + `Tiger-Micro-6L` | `387 MB` 5-gram + `Tiger-Micro-6L` |
| :--- | :---: | :---: | :---: | :---: |
| **Chime Holdout `std`** (`1,010`) | `96.53%` (`99.60%`) | `98.51%` (`99.70%`) | **`98.81%`** (`100.00%`) | **`99.70%`** (`100.00%`) |
| **Chime Holdout `2code`** (`1,010`) | `71.29%` (`88.91%`) | `80.40%` (`90.10%`) | **`90.79%`** (`97.82%`) | **`95.64%`** (`99.60%`) |
| **万象语料 `std`** (`399`) | `95.99%` (`100.00%`) | **`98.75%`** (`100.00%`) | `98.25%` (`99.75%`) | **`98.75%`** (`100.00%`) |
| **虎符 100 `std`** (`99`) | `91.92%` (`100.00%`) | **`96.97%`** (`100.00%`) | `95.96%` (`100.00%`) | **`97.98%`** (`100.00%`) |
| **内置混合套件 `std`** (`91`) | `93.41%` (`98.90%` / `94.51%` no-case) | **`97.80%`** (`98.90%`) | **`97.80%`** (`98.90%`) | **`97.80%`** (`98.90%`) |

> **可选五阶与神经重排模型挂载**：大体积二进制模型均被 `.gitignore` 忽略。完整从零构建、裁剪、量化蒸馏与评测复现流程见 [docs/TRAINING.md](docs/TRAINING.md) 与 [docs/COLAB.md](docs/COLAB.md)（支持 `TIGER_FIVEGRAM_BIN` 挂载 `TGRLM04` `37.8 MB` 或 `TCSKNM03` `387 MB` 五阶模型，及 `TIGER_NEURAL_BIN` 挂载 `TGRNN01` `int8` `Tiger-Micro-4L/6L` 二阶段重排模型）。
