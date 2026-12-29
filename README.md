<p align="center">
  <img src="assets/logo-mascot.png" alt="tiger-mixed-ime mascot" width="144" height="144" />
</p>

# `tiger-mixed-ime`

跨平台「虎码二三四码 / 魔虎·自然码 + 英文混输」整句输入引擎与可视化调参沙盒（纯安全 Rust `#![forbid(unsafe_code)]` 核心）。

参考并融合了 [LeafHW/hufu-ime-rust](https://github.com/LeafHW/hufu-ime-rust) 与 [tyrchen/chime](https://github.com/tyrchen/chime) 的思路。完整架构见 [docs/DESIGN.md](docs/DESIGN.md)，端到端解码方法论与因果归因见 [docs/METHODOLOGY.md](docs/METHODOLOGY.md)，语言模型与神经重排训练手册见 [docs/TRAINING.md](docs/TRAINING.md)，用户学习架构与在线评测方法论见 [docs/LEARNING.md](docs/LEARNING.md)，智能隔空补码与整句回改规范见 [docs/AMEND.md](docs/AMEND.md)，桌面三端原生外壳规范见 [docs/SHELL_DESKTOP.md](docs/SHELL_DESKTOP.md)，Android 原生外壳规范见 [docs/SHELL_ANDROID.md](docs/SHELL_ANDROID.md)。

## 核心特性

1. 双方案变长派生（虎码 + 魔虎·自然码）、4 键复合桥接与精准快词：
   - **虎码（`tiger`，默认）**：提供常用字前 2 码 / 前 3 码 / 4 码全码三级入口；26 个一简字的 2 码 `stem`（`我=tu`、`的=un`、`是=ot` 等）支持零开关自动识别：常规 `2/3/4` 混打下携带柔性降权以防误触，连续二码输入时自动切入内部 `2code` 解码通道零惩罚放行。支持全程 2 码盲打（如 `tutyzhmnxhgjyjjuabziwigg` -> `我用虎码整句输入效率很高`），在 2 码模式下通过零失真 4 键（`2+2`）复合词格网桥接（`ZhCompound2`）与可选开发者扩展词库（`data/packs/developer/`）保住句中冷门字词，也可在句中任意位置补第 3/4 码消歧，或忘记简码时直接打 4 码全码兜底。
   - **魔虎·自然码（`mohu_zrm`）**：内置音形双拼整句方案（[data/mohu_zrm.dict.yaml](data/mohu_zrm.dict.yaml)），由 4 码 `YYXX` 自动派生 `YY` / `YYX` / `YYXX` 三级入口，带读音先验权重与生僻多音节隔离（`cruise_only_prefix` 防止二码误劫持同时保留三四码直达）、更宽槽位上限 `(64, 16, 10)`，以及独立 `mohu_zrm:` SQLite 习惯命名空间，支持在设置页、命令行 `--scheme mohu-zrm` 与全平台外壳切换。
   - **固定快词与简快码（`FastPhraseTable`）**：按输入方案严格隔离，仅在整串精确命中时于解码后注入候选（不污染词图与个人习惯库；`DecodeConfig.enable_fast_phrases` 默认开启，`sentence-bench` 评测默认关闭）。虎码内置 [data/fast_phrases.tsv](data/fast_phrases.tsv)（`2,577` 条：104 条虎码首根 1 键固定词/字含 `b/h/i/l/p/w` 6 个弱一简置顶 `#1`，以及自然码 3/4 键通用快词）；魔虎·自然码内置 [data/mohu_zrm_fast_phrases.tsv](data/mohu_zrm_fast_phrases.tsv)（`16,849` 条 1–4 键简快码）。两者均支持 `<user_dir>/{fast_phrases,mohu_zrm_fast_phrases}.tsv` 按码覆写或 `code<TAB>-` 禁用。
2. 双轨英文混输与方案 A 边界键（`'` 与 `;`）：
   - 3+ 字母常用与技术英文（`rust` -> `Rust`、`github` -> `GitHub`、`macos` -> `macOS`、`review`）免切换自动与当前中文方案同轨竞争，支持后文反向消歧。
   - 单引号 `'` 支持纯小写短词刚性包裹（`写个'go'服务`）、大写生造标识符显式收尾（`调用MyRpc'接口`）以及句末免闭合（`提交'pr` + 空格）。
   - 空态 `;` 触发快符模式（`;a`–`;z` 直出符号、`; + 空格` 直出 `；`、`;;` 直出 `：`）；句中 `;` 自动顶屏 `#1` 整句并上屏中文分号 `；`（句中消歧直接补打第 3/4 码不断流）。
3. 整句预编辑、五阶 LM、BPE 神经重排与可抢占异步引擎：
   - 整句留在预编辑区按空格一次性上屏，全程保留后文语义反向消歧前文的能力，自动插入中英边界半角空格，并内置 96 字滚动上下文缓存提升跨句专名连贯性。
   - 支持 `TGRLM06` 零头部 `G_2` 秩位打包紧凑五阶前缀树（`21.55 MiB` `tgrlm06-21m` / `26.88 MiB` `TGRLM06-Max` `tgrlm06-max`，`100%` 二阶闭环早退 + `ArenaNode` 提升式 `resolve_ctx`，兼容 `TGRLM05` `trie25m`/`trie48m`/`trie98m` 与 `TGRLM04`）与 `TGRNN03` 硬件分块多架构 SIMD BPE 神经重排模型（紧凑默认挂载 `Tiger-Qwen3-TGRNN03-10L` `22.66 MiB` `10L-512` `24K` BPE，高容量天花板 `Tiger-Qwen3-TGRNN03-20L` `145.10 MiB` `20L-1024` `32K` BPE，以及可选 `12L-640` `~35.2 MiB`；`272 B` `Tile4x128` 统一 `sdot.4s`/`vpmaddwd`/`simd128` 微核 + `WHT-128` 离群旋转 + 四工况 5 折 CV 校准 `Exact-Z` + `ComputeTeam` 行块并行与两阶段 KV-Trie slab 缓存复用，支持 `TIGER_NEURAL_THREADS` 控制线程数；同时兼容 `TGRNN02` 与 `TGRNN01`），配合 `TGRDCT01` v5 量化零拷贝全合一核心词典（`core.tigerdict` `9.27 MiB`，内嵌零拷贝 `TGRCMP01` 拆根、拼音反查与快符表）。当模型文件存在于 `data/` 时自动挂载，也可用 `TIGER_FIVEGRAM_BIN` / `TIGER_NEURAL_BIN` 切换。
   - 内置 `AsyncEngineHost` 两阶段可抢占异步运行时（Rust `process_key_fast`/`poll_refined`、HTTP `/api/key_fast` & `/api/poll_refined`、`platform/wind` 异步推送回调）：预编辑击键走极窄 `fast_preedit` 束宽立即返回一阶段候选并在后台最新覆盖精排；通过 2 槽 LRU `FullCachePool`、同代 Join、跨代热缓存接管与奇数键 `IncompleteTail` 豁免衔接前后台缓存；空格、首页 `#1` 选词与标点顶屏均保证完整二阶段上屏精度（翻页或 `#2+` 选词保持所见即所得），交互击键 `fast_p99` 低至 `0.132 ms`（`TGRLM06-Max + TGRNN03-10L`）/ `0.133 ms`（`TGRLM06-Max + TGRNN03-20L`）。
4. 本地 `SQLite (WAL)` 个人习惯自学习、扩展领域词库与配套工具链（`crates/tiger-store`）：
   - 内存 `RwLock` 热缓存（`< 100 ns`）+ `SQLite WAL` 持久化，按上屏句数逻辑时钟（`commit_tick` EMA，`habit_half_life_ticks` 默认 `10_000`）衰减、零被动强化（仅记录显式选重、退格重打与句中补码纠偏）、保护单字肌肉记忆、按输入方案隔离（`mohu_zrm:` 前缀），支持三关卡词图救援与 Stage-2 BPE 续段 NLL 地板保护已确认个人专名，提供候选栏显式固顶（`Pin-at-N`）与分域隐藏（`Hide`，永不复活且可覆盖内置快词，`GET /api/overrides` & `POST /api/overrides/{pin,unpin,hide,unhide}` / Web 沙盒 / `tiger-cli overrides`），以及上屏后 `⌫` 原子 CAS 撤回、按词遗忘（`POST /api/habits/forget` / `tiger-cli habits forget <query> [--scheme tiger|mohu-zrm]`）与 `.tigersync` v5（向后兼容 v1–v4，含删除墓碑）跨设备同步。
   - 领域扩展词库位于 `data/packs/`（如 `data/packs/developer/` 技术中英词表），默认按需开启，支持在设置页、`GET /api/packs` & `POST /api/packs/toggle`、`tiger-cli packs` 以及 `sentence-bench --pack developer` 中热切换与评测。
   - 支持空态独立拼音反查（如 `` `taotie ``、`` `tao'tie ``，完整列出所有精确同音候选并支持翻页），提示读音、简全码与按键标注的虎码拆解（如 `我 -> wǒ · tu/tupg · 丿[t] 扌[u] 戈[pg]`），内置简繁输出后置过滤（`traditional_output`），并配备中文智能配对标点（豁免 `3.14`、`12:30`、`snake_case` 与 URL）、`;a`-`;z` 快符及 `/rq`、`/sj`、`/dt`、`/xq` 动态宏。

## 仓库目录结构

```text
tiger-mixed-ime/
├── crates/
│   ├── tiger-types/    # 跨模块共享数据结构与配置契约
│   ├── tiger-mmap/     # 隔离式只读 mmap 缓冲抽象（使上层核心 crate 全程保持 #![forbid(unsafe_code)]）
│   ├── tiger-store/    # SQLite (WAL) 自学习库、拼音拆根反查、智能标点、快符短语引擎
│   ├── tiger-core/     # 虎码/魔虎双方案分层字典 (TGRDCT01 v5)、快词引擎、简繁过滤、TGRLM06/05/04/TCSKNM03 五阶、TGRNN03/02/01 并行神经重排、束搜索、状态机与 AsyncEngineHost
│   ├── tiger-server/   # 本地可视化开发调参沙盒（tiger-sandbox）与静态前端资源
│   ├── tiger-cli/      # 命令行字典编译、解码回放、自学习词条（habits）、候选栏硬控（overrides）与领域扩展包（packs）控制工具
│   └── tiger-wasm/     # 纯安全 Rust WebAssembly (SIMD128) 浏览器端运行时，支持五阶与神经重排分片热挂载
├── platform/wind/      # 跨平台 WindInput 前端外壳（wind_macos/ IMK、wind_tsf/ Windows TSF、wind_linux/ Fcitx5、wind_android/ UniFFI+Miuix+Hex 5.5+FUTO Swipe）
├── web/                # Cloudflare Pages 纯静态 WASM 演示站 Web Worker 与响应头配置
├── data/               # 虎码与魔虎词表、固定快词/简快码表、英文主流词库、三阶/词凝聚度基线、领域扩展包（packs/developer/）、拆根、拼音反查与快符表
├── benchmarks/         # 内置中英混输评测套件（sentences_suite.tsv）与外部评测语料拉取目录
├── colab/              # Google Colab 五阶 LM 构建、Teacher 上界归因与 TGRNN01 GPU/TPU 训练 Notebooks（TGRNN02/03 见 tools/colab_train_tgrnn*.py）
├── docs/               # DESIGN.md（架构规范）、METHODOLOGY.md（解码方法论）、TRAINING.md（训练手册）、LEARNING.md（用户学习架构与评测）、AMEND.md（智能隔空补码与整句回改规范）、SHELL_DESKTOP.md（桌面三端外壳规范）、SHELL_ANDROID.md（Android 原生外壳规范）、COLAB.md
└── tools/              # 词表/魔虎字典/快词/反查表构建、三阶蒸馏、静态站点打包、评测拉取与 Colab 训练脚本
```

## 快速运行

```bash
cargo test --release

# 下载紧凑默认模型组合：TGRLM06-Max (26.88 MiB) + Tiger-Qwen3-TGRNN03-10L (22.66 MiB, Tile4x128 WHT-128 Exact-Z)
hf download p0ny/tiger-mixed-ime \
  tiger-fivegram-tgrlm06-max.bin tiger-qwen3-tgrnn03-10l.tgrnn \
  --local-dir data/

# 启动本地可视化实打与调参沙盒 (默认监听 http://127.0.0.1:4399)
cargo run --release --bin tiger-sandbox
```

`tiger-sandbox` 也支持通过 `--scheme tiger|mohu-zrm`、`--fivegram <path>` / `--no-fivegram`、`--neural <path>` / `--no-neural`（或 `TIGER_FIVEGRAM_BIN` / `TIGER_NEURAL_BIN`）覆盖默认方案与模型。

### Cloudflare Pages (`*.pages.dev`) 纯静态 WASM 部署

Demo site 可编译为纯静态 WebAssembly（Web Worker + SIMD128）直接部署到 Cloudflare Pages（Build command: `bash tools/build_pages_site.sh`，Build output directory: `pages-dist`）：

```bash
bash tools/build_pages_site.sh
npx wrangler pages deploy pages-dist --project-name tiger-mixed-ime
```

首次访问先以 `core.tigerdict`（`9.27 MiB` `TGRDCT01` v5，含零拷贝反查/拆根/快符）秒开基础引擎，后台拉取并缓存 `TGRLM06`（`21.55 MiB` `tiger-fivegram-tgrlm06-21m.bin` 或 `26.88 MiB` `tgrlm06-max.bin`）与 `Tiger-Qwen3-TGRNN03-10L`（`22.66 MiB` `tiger-qwen3-tgrnn03-10l.tgrnn`）分片后热挂载；二次访问直接命中浏览器 Cache Storage。

## 基准评测

仓库内置两套评测 CLI（均默认 `NOLEARN`，不污染用户自学习库）：

- `sentence-bench`（[crates/tiger-core/src/bin/sentence-bench.rs](crates/tiger-core/src/bin/sentence-bench.rs)）：整句首选率（Top-1 / Wilson 95% CI）、Hit@5、字准确率（CER）、平均码长与逐键延迟（p50 / p99），默认关闭个人习惯学习与固定快词（`NOLEARN` + `enable_fast_phrases=false`），支持 `--scheme tiger|mohu-zrm` 与 `--waterfall` 10 阶段因果归因。
- `ime-bench`（[crates/tiger-core/src/bin/ime-bench.rs](crates/tiger-core/src/bin/ime-bench.rs)）：冷启动耗时、RSS 内存占用、逐键/上屏微基准、`--code-mode 2code --paced-ms <ms>` 异步节奏上屏（Join / takeover / odd-key 统计）与退格编辑流吞吐。

```bash
python3 tools/fetch_external_benchmarks.py

hf download p0ny/tiger-mixed-ime \
  tiger-fivegram-tgrlm06-21m.bin tiger-fivegram-tgrlm06-max.bin \
  tiger-qwen3-tgrnn03-10l.tgrnn tiger-qwen3-tgrnn03-20l.tgrnn \
  --local-dir data/

# 1. 纯内置 3-gram 评测
TIGER_FIVEGRAM_BIN=/nonexistent cargo run --release --bin sentence-bench -- \
  --no-neural --corpus benchmarks/external/chime_holdout.tsv

# 2. TGRLM06-Max (26.88 MiB) + Tiger-Qwen3-TGRNN03-10L (22.66 MiB, 49.54 MiB 紧凑默认) 评测并记录 JSONL 历史
TIGER_FIVEGRAM_BIN=data/tiger-fivegram-tgrlm06-max.bin cargo run --release --bin sentence-bench -- \
  --neural data/tiger-qwen3-tgrnn03-10l.tgrnn \
  --corpus benchmarks/external/chime_holdout.tsv \
  --record benchmarks/history.jsonl --tag tgrlm06-max-tgrnn03-10l

# 3. 高容量 TGRLM06-Max (26.88 MiB) + Tiger-Qwen3-TGRNN03-20L (145.10 MiB, Exact-Z) 全二码评测
TIGER_FIVEGRAM_BIN=data/tiger-fivegram-tgrlm06-max.bin cargo run --release --bin sentence-bench -- \
  --neural data/tiger-qwen3-tgrnn03-20l.tgrnn --code-mode 2code \
  --fast-seq --corpus benchmarks/external/chime_holdout.tsv

# 4. 微基准（冷启动 / RSS / 延迟分布）
cargo run --release --bin ime-bench
```

### 当前基准结果（`NOLEARN`，整句 Top-1 / 括号内未标注后缀项为 Hit@5）

| 评测集 | 3-gram (`9.27 MiB`) | 3-gram + `TGRNN03-10L` (`+22.66 MiB`) | `TGRLM06-21m` + `TGRNN03-10L` (`44.21 MiB`) | `TGRLM06-Max` + `TGRNN03-10L` (`49.54 MiB` *紧凑默认*) | `TGRLM06-Max` + `TGRNN03-20L` (`171.98 MiB`) | `TGRLM05-Max` + `TGRNN03-20L` (`241.95 MiB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Chime Holdout `std` (`1,010`) | `95.84%` (`99.31%`) | `99.01%` (`99.41%`) | `98.91%` (`99.90%`) | `98.91%` (`99.90%`) | **`99.60%`** (`99.90%`) | **`99.50%`** (`100.00%`) |
| Chime Holdout `2code` (`1,010`) | `70.40%` (`87.72%`) | `84.75%` (`88.91%`) | `92.67%` (`98.12%` / `93.37%` ctx) | `93.27%` (`98.32%` / `93.86%` ctx) | **`95.74%`** (`98.32%` / `96.44%` ctx) | **`96.44%`** (`98.71%` / `97.13%` ctx) |
| 万象语料 `std` (`399`) | `95.99%` (`100.00%`) | `99.25%` (`100.00%`) | `98.25%` (`99.75%` / `89.47%` `2code`) | `98.25%` (`99.50%` / `90.23%` `2code`) | **`99.00%`** (`99.50%` / `93.48%` `2code`) | — |
| 虎符 100 `std` (`99`) | `91.92%` (`100.00%`) | `96.97%` (`100.00%`) | `96.97%` (`100.00%`) | `96.97%` (`100.00%`) | **`98.99%`** (`100.00%`) | — |
| 内置混合套件 `std` (`91`) | `91.21%` (`98.90%` / `92.31%` nc) | `97.80%` (`98.90%`) | `97.80%` (`98.90%` nc) | `97.80%` (`98.90%` nc) | `97.80%` (`98.90%`) | — |
| Chime `std` `key_p50` / Async `fast_p99` | `0.125 ms` / — | `2.397 ms` / — | `0.234 ms` / `0.143 ms` | `0.217 ms` / **`0.132 ms`** | `0.251 ms` / **`0.133 ms`** | `0.242 ms` / — |

- `TGRLM06-Max` (`26.88 MiB`) + `TGRNN03-10L` (`22.66 MiB`) 相比 `TGRLM05 trie25m + 8L-v3` (`46.71 MiB`)：`2code` 精度高 `+0.79pp`（`93.27%` vs `92.48%`），Chime `2code` `key_p99` 快 `2.28×`（`47.26 ms` vs `107.71 ms`），`AsyncEngineHost` 交互 `fast_p99 = 0.132 ms`。
- `TGRNN03-20L-1024` (`145.10 MiB`) 相比 `TGRNN02-0.6B-28L` (`295.30 MiB` / `309.64 MB`)：体积缩小 `2.04×`，同 Stage-1 格网端到端 `2code` 提速 `4.4×–9.6×`（`Sent p50` 快 `9.58×`、`key_p99` 快 `4.88×`），并实现 `TGRLM06-Max` 组合 `99.60%` Chime `std`、`99.00%` 万象 `std` 与 `98.99%` 虎符 100 的零回归突破。

### 模型权重与校验

| 资产文件 | 大小 | 架构与格式 | SHA-256 |
| :--- | :---: | :--- | :--- |
| `data/tiger-fivegram-tgrlm06-max.bin` | `26.88 MiB` (`28,184,974 B`) | `TGRLM06-Max` (`19.5K` vocab, `2.52M` 4+5-grams, `G_2`-rank) | `9e35815681108c9a59045758d85588b4197ac0c3553e0e074cbf21101feb1062` |
| `data/tiger-fivegram-tgrlm06-21m.bin` | `21.55 MiB` (`22,592,103 B`) | `TGRLM06` (`19.5K` vocab, `1.85M` 4+5-grams, `G_2`-rank) | `96acd4e47c8c4ac999d9d361fed2379c28d1bafdba979b5206a58d2240643bfe` |
| `data/tiger-qwen3-tgrnn03-10l.tgrnn` | `22.66 MiB` (`23,763,632 B`) | `TGRNN03` `10L` `d=512` `24K` BPE `Tile4x128` `WHT-128` `Exact-Z` | `255bf4f59be80b324b588ae3994d0a0ee3d457405135570c2f5998b99ab8f034` |
| `data/tiger-qwen3-tgrnn03-20l.tgrnn` | `145.10 MiB` (`152,148,672 B`) | `TGRNN03` `20L` `d=1024` `d_ff=2048` `32K` BPE `Tile4x128` `WHT-128` `Exact-Z` | `7b8fb6f96ab24ac0dea903809e85c7913e5ecb4f420663c7621c0a39b23dbd28` |

完整历史矩阵（含 `TGRLM05`/`TGRLM04` 与 `TGRNN02`/`TGRNN01` 参考基线）见 [docs/TRAINING.md](docs/TRAINING.md)。大体积二进制模型均已 `.gitignore`，预构建权重托管于 Hugging Face [`p0ny/tiger-mixed-ime`](https://huggingface.co/p0ny/tiger-mixed-ime)，从零构建与复现流程见 [docs/TRAINING.md](docs/TRAINING.md) 与 [docs/COLAB.md](docs/COLAB.md)。

## 开源许可 (License)

本仓库采用 **GNU General Public License v3.0 (`GPL-3.0-only`)** 开源许可（全文见 [LICENSE](LICENSE)）。其中 `platform/wind/` 桌面前端外壳改编自开源项目 [WindInput](https://github.com/huanfeng/WindInput)（GPL-3.0），第三方署名与修改声明见 [platform/wind/NOTICE.md](platform/wind/NOTICE.md)。
