# 智能隔空补码与整句回改设计规范

> [!IMPORTANT]
> 核心设计基线与依赖前提：
> 1. **架构前提**：本规范建立在 **Wave 0 彻底移除 `frozen_prefix` 冻结窗**与 **Wave 1 落地 `SchemeLearningAdapter` + `LearningWriteGate`** 的干净架构之上，无冻结致盲与局部解冻状态机，且全句回改修正直接闭环进入用户学习系统。
> 2. **核心交互定案**：采用 **「候选栏 Diff 高亮（1 键）」+「`Tab` 一次性原子隔空补码槽（方案 B 为主，最多吃 2 码，满 2 码自动闭合回流）」+「方案 A 静默预警与空槽兜底」+「`←`/`→` 物理位置通道」** 四层协同设计。**`Space` 与标点在全输入法中永远保持“整句上屏”语义**，零粘性模式冲突。
> 3. **双方案全覆盖**：同时覆盖 `InputScheme::Tiger`（纯形码二/三/四码）与 `InputScheme::MohuZrm`（双拼声韵 `YY` + 虎码形码 `XX`），并在 Top-K 粗筛上限、常用字分级与第 2 码胶囊护栏上针对实证差异做方案特化。
> 4. **工程红线**：核心实现位于 `tiger-core`（`#![forbid(unsafe_code)]`、零平台耦合），未触发回改键时对 `NOLEARN` 全基准保持 **`0.00%` 准确率漂移**；所有耗时 `TGRNN03` 重排（含 `aux1` 与多碰撞 `aux2`）走 `AsyncEngineHost` 可抢占异步通路，严禁阻塞按键主线程。
> 5. **Wave 2 交付范围**：`tiger-types` 协议扩展、`tiger-core` 补码引擎与 FSM、Wave 1 `LearningWriteGate` 闭环对接、`tiger-wasm` + `web/` Web 演示交互、`tiger-cli` 调试命令，以及桌面三端（[docs/SHELL_DESKTOP.md](SHELL_DESKTOP.md)）与 Android 原生外壳（[docs/SHELL_ANDROID.md](SHELL_ANDROID.md)）完整集成。（注：历史原型 `crates/tiger-server` 已于 Wave C1 退役并归档于 `archive/pre-cleanup-817b426`。）

相关规范：
- 虎码编码层与方案 A 零冲突键位：[docs/DESIGN.md](DESIGN.md)
- 端到端解码管线与因果瀑布流归因：[docs/METHODOLOGY.md](METHODOLOGY.md)
- 模型训练、量化与 `NOLEARN` 基线矩阵：[docs/TRAINING.md](TRAINING.md)
- 用户学习系统与 `LearningWriteGate` 契约：[docs/LEARNING.md](LEARNING.md)

---

## 1. 调研背景与多方案离线实证基线

### 1.1 问题定义与协同分工

整句全二码输入（`Tiger 2code` 与 `MohuZrm`）大幅降低了击键长度，但在 8–20 字的长句中仍难免出现局部单字或相邻双字误判。由于整句预编辑下用户往往已完成整句输入，传统左移光标回改平均需要 `5.46–7.97` 次跳转（单字回改平均按键成本高达 `7.07–10.29` 键/错）。

我们在默认紧凑生产配置（`TGRLM06-Max` `26.88 MiB` + `TGRNN03-10L` `22.66 MiB`，`NOLEARN`）及退化体制（纯 `5-gram`、纯 `3-gram`）下，跨三套盲测/验证语料（`chime_dev` `N=1,258`、`chime_holdout` `N=1,010`、`wanxiang_suite` `N=399`）系统评估了三层机制：

1. **第 0 层 — 候选栏 Diff 高亮（0 算力）**：在 `Tiger 2code` 默认基线下，`chime_holdout` 错误中有 **`76.8%`**（`53/69`，其中 `#2` 占 `34/69 = 49.3%`）、`wanxiang` 错误中有 **`69.2%`**（`27/39`，其中 `#2` 占 `18/39 = 46.2%`）已在 Top-5 整句候选中。对 `#2..#N` 相对 `#1` 的差异字做局部高亮，可让近半数错误在句末直接按 `2`/`3`（1 键）上屏。
2. **方案 A — 零计算 N-best 混淆网络不确定性定位**：复用解码器既有 Top-K 候选构造字位级混淆网络（Confusion Network），计算每个 span 的后验分歧度 $D_i = 1 - P_{\text{top1}}(c_i)$。实测表明其定位能力全面超越单向/双向 `5-gram` 与 `TGRNN03` surprisal，但受限于 `Out24` 盲区，定位应退居**“视觉弱预警 + 空 `Tab` 槽兜底 + 方案 B 粗筛软先验”**的助攻位。
3. **方案 B — 全局隔空补码（Auxiliary-Code Teleportation）**：用户无需移动光标，按 `Tab` 后直接敲出错字的第 3 码（`aux1`）或第 3+4 码（`aux2`），引擎在全句候选汉字 span 上扫描词典前缀碰撞，结合局部 5-gram + 邻字级联 + `TGRNN03` 共享前缀重排自动飞跃定位并修正，将单字回改按键成本压至 **`2.08–2.10` 键/错**。

### 1.2 错误形态与方案 A 定位实证（`Tiger 2code` vs `MohuZrm`）

下表汇总默认 `TGRLM06-Max + TGRNN03-10L` 及退化体制下的错误形态与方案 A 定位指标（`fast-seq` 无冻结口径，直接对应 Wave 0 移除 `frozen_prefix` 后的运行态；括号内为错误分类：`单字 / 相邻双字 / 多处分散 / 切分错`）：

| 方案与体制 | 语料 (`N`) | 基线 Top-1 (`Hit@5`) | 错误数 (`单/邻/多/切`) | 定位方法 | `Hit@1` | `Hit@2` | `Hit@3` | 平均跳数 | `AUROC` | `R@10%FPR` | `InT5@1` | `Out24@1` |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Tiger 2code` (`5g+NN`) | `chime_dev` (`1,258`) | `96.82%` (`99.68%`) | `40` | `Linear <-` / `->` | `32.5%` / `27.5%` | `45.0%` / `37.5%` | `62.5%` / `52.5%` | `3.40` / `4.28` | `0.526` | `10.0%` | `30.6%` | `100.0%` |
| `Tiger 2code` (`5g+NN`) | `chime_dev` (`1,258`) | `96.82%` (`99.68%`) | `40` | **`N-best Only`** | **`92.5%`** | **`97.5%`** | **`97.5%`** | **`1.15`** | **`0.937`** | **`85.0%`** | `94.4%` | `100.0%` |
| `Tiger 2code` (`5g+NN`) | `chime_holdout` (`1,010`) | `93.17%` (`98.51%`) | `69` (`42/12/5/10`) | `Linear <-` / `->` | `29.0%` / `17.4%` | `34.8%` / `31.9%` | `46.4%` / `44.9%` | `5.46` / `5.68` | `0.528` | `17.4%` | `29.6%` | `23.1%` |
| `Tiger 2code` (`5g+NN`) | `chime_holdout` (`1,010`) | `93.17%` (`98.51%`) | `69` (`42/12/5/10`) | `TGRNN03 Surp Bidir` | `42.0%` | `58.0%` | `66.7%` | `3.19` | `0.741` | `36.2%` | `38.9%` | `53.8%` |
| `Tiger 2code` (`5g+NN`) | `chime_holdout` (`1,010`) | `93.17%` (`98.51%`) | `69` (`42/12/5/10`) | **`N-best Only`** | **`73.9%`** | **`88.4%`** | **`94.2%`** | **`1.43`** | **`0.930`** | **`79.7%`** | `77.8%` | `61.5%` |
| `Tiger 2code` (`5g+NN`) | `chime_holdout` (`1,010`) | `93.17%` (`98.51%`) | `69` (`42/12/5/10`) | `Clean A (Nbest+Surp)` | `73.9%` | `89.9%` | `91.3%` | `1.67` | `0.902` | `81.2%` | `75.9%` | `69.2%` |
| `Tiger 2code` (`5g+NN`) | `wanxiang` (`399`) | `90.23%` (`96.99%`) | `39` (`25/6/6/2`) | `Linear <-` / `->` | `12.8%` / `20.5%` | `17.9%` / `28.2%` | `25.6%` / `33.3%` | `7.97` / `6.51` | `0.626` | `15.4%` | `11.1%` | `25.0%` |
| `Tiger 2code` (`5g+NN`) | `wanxiang` (`399`) | `90.23%` (`96.99%`) | `39` (`25/6/6/2`) | **`N-best Only`** | **`71.8%`** | **`76.9%`** | **`87.2%`** | **`3.03`** | **`0.924`** | **`87.2%`** | `88.9%` | `25.0%` |
| `Tiger 2code` (`5g+NN`) | `wanxiang` (`399`) | `90.23%` (`96.99%`) | `39` (`25/6/6/2`) | `Clean A (Nbest+Surp)` | `66.7%` | `76.9%` | `84.6%` | `2.05` | `0.902` | `74.4%` | `81.5%` | `25.0%` |
| `Tiger 2code` (`Pure 5g`) | `chime_holdout` (`1,010`) | `84.95%` | `152` | **`N-best Only`** | **`75.0%`** | **`87.5%`** | **`92.8%`** | **`1.59`** | **`0.867`** | `53.3%` | `80.0%` | `43.8%` |
| `Tiger 2code` (`Pure 3g`) | `chime_holdout` (`1,010`) | `70.79%` | `295` | **`N-best Only`** | **`71.2%`** | **`84.4%`** | **`89.8%`** | **`1.86`** | **`0.801`** | `36.6%` | `82.0%` | `53.3%` |
| `MohuZrm` (`5g+NN`) | `chime_dev` (`1,258`) | `89.59%` (`97.30%`) | `131` | **`N-best Only`** | **`85.5%`** | **`93.9%`** | **`95.4%`** | **`1.47`** | **`0.908`** | **`75.6%`** | `95.9%` | `40.0%` |
| `MohuZrm` (`5g+NN`) | `chime_holdout` (`1,010`) | `81.88%` (`92.77%`) | `183` (`88/40/40/15`) | `Linear <-` / `->` | `25.7%` / `20.8%` | `30.6%` / `31.1%` | `41.5%` / `43.2%` | `5.60` / `5.26` | `0.541` | `13.7%` | `24.5%` | `20.6%` |
| `MohuZrm` (`5g+NN`) | `chime_holdout` (`1,010`) | `81.88%` (`92.77%`) | `183` (`88/40/40/15`) | `TGRNN03 Surp Bidir` | `39.9%` | `57.9%` | `69.4%` | `3.01` | `0.636` | `30.1%` | `37.3%` | `39.7%` |
| `MohuZrm` (`5g+NN`) | `chime_holdout` (`1,010`) | `81.88%` (`92.77%`) | `183` (`88/40/40/15`) | **`N-best Only`** | **`78.7%`** | **`84.7%`** | **`91.8%`** | **`1.65`** | **`0.891`** | **`62.3%`** | `91.8%` | `55.6%` |
| `MohuZrm` (`5g+NN`) | `wanxiang` (`399`) | `63.16%` (`83.46%`) | `147` (`77/20/41/9`) | `Linear <-` / `->` | `15.6%` / `32.0%` | `23.8%` / `37.4%` | `29.9%` / `48.3%` | `6.93` / `5.49` | `0.609` | `19.7%` | `12.3%` | `16.9%` |
| `MohuZrm` (`5g+NN`) | `wanxiang` (`399`) | `63.16%` (`83.46%`) | `147` (`77/20/41/9`) | **`N-best Only`** | **`70.7%`** | **`85.7%`** | **`91.2%`** | **`1.81`** | **`0.875`** | **`62.6%`** | `85.2%` | `49.2%` |
| `MohuZrm` (`Pure 5g`) | `chime_holdout` (`1,010`) | `66.24%` | `341` | **`N-best Only`** | **`76.8%`** | **`86.2%`** | **`91.8%`** | **`1.62`** | **`0.820`** | `44.3%` | `83.3%` | `68.9%` |
| `MohuZrm` (`Pure 5g`) | `wanxiang` (`399`) | `47.37%` | `210` | **`N-best Only`** | **`74.8%`** | **`89.5%`** | **`93.3%`** | **`1.55`** | **`0.799`** | `37.1%` | `85.0%` | `65.7%` |

**方案 A 核心实证结论**：
- **零算力 `N-best Only` 在所有方案与模型体制中均为最佳单信号**：`Hit@3` 稳定在 `87.2%–97.5%`，`AUROC` 达 `0.875–0.937`，平均跳数由传统右起左移的 `5.46–7.97` 跳骤降至 `1.15–3.03` 跳。
- **不引入独立神经 surprisal 模型**：`TGRNN03 Surp Bidir` 单独 `Hit@1` 仅 `34.0%–47.5%`，且在 `MohuZrm` 上叠加 surprisal（`Clean A`）反而略降 `Hit@1`（`-2.0pp ~ -4.4pp`）。生产环境默认采用纯零开销 `N-best` 混淆分歧度 $D_i$，并在全句无分歧（$D_i = 0$）时按 5-gram 局部回退阶/词典派生阶次做平稳打破平局（tie-break）。

### 1.3 方案 B 隔空补码实证、Top-K 剪枝与双方案差异

下表汇总 `TGRLM06-Max + TGRNN03-10L`（默认开启常用字 active tier 过滤与邻字级联）在 `aux1`（补 1 码）和 `aux2`（补 2 码）下的完整盲测指标，以及退化体制对照组：

| 方案与语料 | 模式 | 可补码率 (`TruePool`) | 碰撞 span 均数 (`raw` / `active`, `独享%`) | 推荐粗筛 `K` (`PoolRec`) | `Tgt@1` | `Tgt@3` | `Sent@1` | `1Char@1` | `2Adj@1` | `HardPlanA#1` `Tgt@1` | `RawSplice` `Sent@1` | `NN` 延迟 `p50 / p95` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Tiger` `holdout` (`5g+NN`) | `aux1` | `89.9%` (`100%`) | `10.37` / `5.15` (`9.7%`) | **`K=8`** (`100.0%`) | `90.3%` | `100.0%` | `75.8%` | `90.2%` | `75.0%` | `77.4%` (`-12.9pp`) | `56.5%` (`-19.3pp`) | `63.4 / 121.8 ms` |
| `Tiger` `holdout` (`5g+NN`) | `aux2` | `89.9%` (`100%`) | `6.73` / `2.90` (`38.7%`) | **`K=4`** (`100.0%`) | `96.8%` | `100.0%` | `82.3%` | **`100.0%`** | `75.0%` | `83.9%` (`-12.9pp`) | `64.5%` (`-17.8pp`) | `0.15 / 0.32 ms` |
| `Tiger` `wanxiang` (`5g+NN`) | `aux1` | `94.9%` (`100%`) | `13.51` / `6.81` (`0.0%`) | **`K=8`** (`100.0%`) | `89.2%` | `100.0%` | `70.3%` | `91.7%` | `66.7%` | `73.0%` (`-16.2pp`) | `51.4%` (`-18.9pp`) | `58.9 / 109.7 ms` |
| `Tiger` `wanxiang` (`5g+NN`) | `aux2` | `94.9%` (`100%`) | `7.95` / `3.51` (`24.3%`) | **`K=4`** (`100.0%`) | `94.6%` | `100.0%` | `75.7%` | **`100.0%`** | `66.7%` | `86.5%` (`-8.1pp`) | `54.1%` (`-21.6pp`) | `0.16 / 17.4 ms` |
| `MohuZrm` `dev` (`5g+NN`) | `aux1` | `96.2%` (`100%`) | `6.01` / `4.40` (`10.3%`) | **`K=12`** (`99.2%`) | `84.1%` | `95.2%` | `73.0%` | `92.8%` | `53.6%` | `67.5%` (`-16.6pp`) | `74.6%` (`+1.6pp`) | `41.9 / 137.8 ms` |
| `MohuZrm` `dev` (`5g+NN`) | `aux2` | `96.2%` (`100%`) | `2.87` / `1.64` (`60.3%`) | **`K=6`** (`100.0%`) | `93.7%` | `100.0%` | `76.2%` | `98.8%` | `50.0%` | `86.5%` (`-7.2pp`) | `79.4%` (`+3.2pp`) | `0.08 / 25.6 ms` |
| `MohuZrm` `holdout` (`5g+NN`) | `aux1` | `94.0%` (`100%`) | `10.12` / `7.16` (`5.2%`) | **`K=12`** (`98.8%`) | `80.8%` | `96.5%` | `61.6%` | `96.6%` | `52.5%` | `66.9%` (`-13.9pp`) | `66.3%` (`+4.7pp`) | `77.5 / 231.3 ms` |
| `MohuZrm` `holdout` (`5g+NN`) | `aux2` | `94.0%` (`100%`) | `3.91` / `2.06` (`47.1%`) | **`K=6`** (`100.0%`) | `96.5%` | `100.0%` | `65.1%` | **`100.0%`** | `60.0%` | `91.9%` (`-4.6pp`) | `68.6%` (`+3.5pp`) | `0.15 / 92.1 ms` |
| `MohuZrm` `wanxiang` (`5g+NN`) | `aux1` | `98.6%` (`100%`) | `12.05` / `8.27` (`0.0%`) | **`K=12`** (`100.0%`) | `93.1%` | `99.3%` | `60.0%` | `97.4%` | `60.0%` | `71.0%` (`-22.1pp`) | `61.4%` (`+1.4pp`) | `57.6 / 109.5 ms` |
| `MohuZrm` `wanxiang` (`5g+NN`) | `aux2` | `98.6%` (`100%`) | `4.54` / `2.30` (`33.8%`) | **`K=6`** (`100.0%`) | `95.9%` | `100.0%` | `59.3%` | `97.4%` | `55.0%` | `87.6%` (`-8.3pp`) | `59.3%` (`0.0pp`) | `0.15 / 21.6 ms` |
| `MohuZrm` `holdout` (`Pure 5g`) | `aux1` / `aux2` | `93.8%` (`99.4%`) | `7.49` / `2.01` active | 全量 (`99.4%`) | `80.6%` / `96.2%` | `94.4%` / `99.1%` | `55.9%` / `61.6%` | `91.9%` / `97.0%` | `61.9%` / `75.0%` | — | `60.9%` / `64.7%` | `0.0 ms` |
| `MohuZrm` `wanxiang` (`Pure 5g`) | `aux1` / `aux2` | `97.6%` (`100%`) | `8.42` / `2.25` active | 全量 (`100%`) | `81.5%` / `97.1%` | `96.1%` / `100.0%` | `42.9%` / `48.8%` | `84.2%` / `97.4%` | `58.5%` / `63.4%` | — | `45.4%` / `45.4%` | `0.0 ms` |
| `Tiger` `holdout` (`Pure 3g`) | `aux1` / `aux2` | `84.1%` (`100%`) | `5.54` / `3.04` active | 全量 (`100.0%`) | `74.6%` / `89.9%` | `95.2%` / `99.2%` | `42.3%` / `49.2%` | `78.4%` / `91.0%` | — | — | `53.2%` / `54.0%` | `0.0 ms` |

*(注：纯 3-gram 与纯 5-gram 下，方案 A 软先验加权 `Soft N-best Boost` 在无神经重排时显著有效——如 `Tiger Pure 3g chime_holdout aux1` `67.3% -> 74.6%` (`+7.3pp`)、`Tiger Pure 5g wanxiang aux1` `78.4% -> 83.8%` (`+5.4pp`)；挂载 `TGRNN03` 后，最终 Stage-2 重排令 `w_nb_s2 = 0.0`，方案 A 仅用于 Stage-1 Top-K 粗筛。)*

**`Tiger 2code` 与 `MohuZrm` 实证对比的四项关键工程差异**：

1. **粗筛 Top-K 阈值必须按方案区分**：
   - `Tiger 2code`：`aux1` 取 **`K = 8`**、`aux2` 取 **`K = 4`** 即达 `100.0% PoolRec`；
   - `MohuZrm`：`aux1` 因双拼重码面宽（active 碰撞 `7.16–8.27`），`K=8` 在 holdout 仅 `97.7%` 召回，需上调至 **`K = 12`**（`98.8%` holdout / `100.0%` wanxiang）；`aux2` 得益于「音 (`YY`) + 形 (`XX`)」正交信息熵叠加，独享率高达 `33.8%–60.3%`，但 `K=4` 仍有 `0.6%` 漏召回，需设为 **`K = 6`** 达成 `100.0% PoolRec`。
2. **常用字分级（Active Tier）必须按方案与存储形态（编译态 vs 文本态）正确实现**：
   - 关闭 active tier 会使 `MohuZrm` holdout `aux2 Tgt@1` 下降 `-2.3pp`（`96.5% -> 94.2%`）、`aux1` 下降 `-1.1pp`；
   - 工程口径（详见 §3.2 `TigerDict::is_active_amend_entry`）：`Tiger` 过滤 `cruise_only_prefix` 与 `entry_weight == 0`（注意 `core.tigerdict` 编译态中行内 `DictEntry.weight` 恒为 `0`，必须从 `dict.meta` 查字级 `max_weight`！）；`MohuZrm` 即使在 3/4 码桶（`cruise_only_prefix` 恒为 `false`）也必须显式过滤 `e.weight == 0 || (e.weight <= 1 && char_max_weight(e.ch) >= 1000)` 的超生僻字与罕见多音次读音。
3. **胶囊第 2 码误撞率（`CapsuleZeroActive`）悬殊，必须引入双层护栏**：
   - 对 3 码字补完 `aux1` 后用 8 组随机后续正常首码探针测试全句 `active` 命中情况：
     - `Tiger 2code` 呈全句 `0` active 匹配的比例高达 **`89.9%`**（holdout `435/484`）与 **`81.5%`**（wanxiang `234/287`）；
     - **`MohuZrm` 仅有 `45.0%`**（holdout `597/1328`）与 **`41.1%`**（wanxiang `467/1136`）呈 `0` 匹配——高达 **`55%–59%`** 的意外续打按键会撞上全句某个不相关汉字的合法四码！
   - 工程结论：**严禁根据 `0 匹配` 做静默自动退出胶囊并将按键转为续打**。§2 规范采用统一的显式退出（`→` 走出 1 码胶囊）+ 双层护栏（Layer 1 全方案 `0 匹配` 保护 + Layer 2 `MohuZrm` 语义合理性下界护栏，且以 `aux1` 稳定预览为默认 `#1`）。
4. **神经重排延迟（`aux1` `p50 = 58–77 ms / p95 = 110–231 ms`；`aux2` 多碰撞 `p95 = 17.4–92.1 ms`）决定了全异步抢占是刚性要求**：
   - `aux1` 的 Top-K 候选落点分散缩短了共享前缀长度；`aux2` 虽在独享命中（`34%–60%`）时 `0 ms` 跳过 NN 使中位数低至 `0.08–0.16 ms`，但多碰撞（`2..=6` 个候选）且修改句首时 `p95` 仍高达 `17.4–92.1 ms`！
   - 因此 **不仅 `aux1`，多碰撞 `aux2` 也绝不在主线程同步跑 `TGRNN03`**（详见 §3.4 的乐观闭合 + 后台 `PendingAux2Resolve` 精排与 Path A Join 机制）。

### 1.4 两条不可违背的架构红线

> [!CAUTION]
> **红线一：严禁在方案 B 排序中硬优先方案 A Top-1（`HardPlanA#1`）**
>
> 实证表明，一旦强行将方案 A 的 `#1` 疑点硬置顶于方案 B 之前，`Tgt@1` 在全部语料与方案上均剧烈崩塌：`Tiger holdout` `-12.9pp`（`aux1` `90.3% -> 77.4%`、`aux2` `96.8% -> 83.9%`），`Tiger wanxiang aux1` `-16.2pp`（`89.2% -> 73.0%`），`MohuZrm wanxiang aux1` 更是暴跌 **`-22.1pp`**（`93.1% -> 71.0%`）。
> 根因：方案 A 属于无观测先验（在 `Out24` 盲区 `Hit@1` 仅 `25%–62%`），而用户敲入的 `aux1/aux2` 属于强观测后验。方案 A 在方案 B 中**仅允许作为 Stage-1 粗筛的软先验特征（以及无 NN 体制下的有界弱加权）**，绝不可越权覆盖语言模型与观测辅码。

> [!CAUTION]
> **红线二：严禁 Naive Raw-Key Splice（直接向原始键流拼接补码并重解）**
>
> 实证表明，将 1–2 个补码直接插进原始按键串再整句重解，会导致 `Tiger 2code` 的整句修复率 `Sent@1` 暴跌 **`-17.8pp ~ -21.6pp`**（holdout `aux1` `75.8% -> 56.5%`、`aux2` `82.3% -> 64.5%`；wanxiang `aux2` `75.7% -> 54.1%`）。
> 源码根因（[decoder.rs](../crates/tiger-core/src/decoder.rs) `is_valid_two_code_hyp` 与 `detect_two_code_signature`）：`two_code_pass` 要求所有汉字 span 严格为 2 键并依赖全句二码比例与 `strong_full == 0`。向原始键流硬插 1–2 键使单个字变为 3/4 码，直接触发整句退出 `two_code_pass` 跌回 Pass 1 常规混打——全句其余所有字的 `Stem2` 被施加软惩罚、`EdgePayload::ZhCompound2` 复合桥接被关闭、派生二码词表截断从 `7,500` 骤缩至 `3,500`，引发灾难性连带误改。
> 反面印证：`MohuZrm` 下 Pass 1 原生允许 `YY`/`YYX`/`YYXX` 混排并由 `mohu_regime_score` 仲裁，故 `RawSplice` 未崩盘反而在 `aux2` 上比单邻字级联高 `+3.5pp`（`68.6%` vs `65.1%`），证明**完整词图级联重解确有额外增益**。因此 §3 采用 **`SpanAuxConstraint` 词图锚定约束**：保持原始键流与 `two_code_pass` 体制完好，同时在词图层面完成全句多跳级联重解，兼得二者收益。

---

## 2. 已定案交互规范与完整有限状态机（FSM）

### 2.1 四层交互组件职责边界

| 交互层 | 触发方式 | 视觉反馈 | 核心职责与设计原则 |
| :--- | :--- | :--- | :--- |
| **第 0 层：候选栏 Diff 高亮** | 正常打字自动显示 | 候选 `#2..#N` 中与 `#1` 不同的字位加粗着色 | 覆盖 `~46%–49%` 的 `#2` 单错，句末直接按 `2`/`3`（1 键上屏），零模式切换 |
| **第 1 层：方案 A 稳态预警** | 正常打字自动显示 | 仅在距句尾 `>= 6` 键（可配，下限 `4` 键）的稳态区，对 $D_i \ge 0.25$ 的汉字画极淡虚线下划线（同步标在画布码段与 `#1` 汉字上） | 帮助用户余光定位高疑点位置，绝不干扰正在输入的句尾，不抢夺焦点 |
| **第 2 层：`Tab` 一次性原子补丁槽** | 预编辑态按 `Tab` | 句尾出现轻胶囊 `[+补码 __]` / `[+补码 s_]`；空槽期句中第 1 疑点显示浅色虚框 | **主回改通道**：敲 `a-z`（1–2 码）走方案 B 全局隔空补码，满 2 码自动钉死闭合回正常态；已敲补码再按 `Tab` 钉死并开下一处；空槽按 `1-9` 替换单字不抢上屏 |
| **第 3 层：`←`/`→` 物理位置通道** | 正常态按 `←`，或空槽/1 码胶囊中按 `←`/`→` | 字级焦点升级为**实心高亮锁格**；1 码胶囊按 `→` 胶囊消失并钉死 | **正交兜底通道**：按句子物理字序微调或逐字浏览（兜底模型未猜到的错位、生僻字与切分错）；1 码胶囊中按 `→` 走出胶囊回到句尾续打 |

**三条全局铁律（零肌肉记忆冲突）**：
1. **`Space` 与标点（`, . ? ! ; "`）永远整句上屏**：无论当前处于正常态、空补码槽、1 码胶囊还是锁格焦点，按 `Space`/标点永远采纳当前有效预览并立即整句上屏（+ 标点），绝不把 `Space` 临时挪作“确认单字不上屏”。
2. **数字键 `1-9` 按态分流**：正常态 = 选整句（或前段）直接上屏；补码态 / 字焦点态（`SlotEmpty` / `CapsuleAux1` / `CapsuleAux2Hold` / `LockedFocus`）= **仅替换并钉死这一处修改，绝不上屏**，立刻退回正常态。
3. **一次性原子补丁（零粘性模式）**：敲满 2 码即自动钉死并闭合回 `Normal`，下一键无缝继续打新字；一句多错通过再次按 `Tab` 无限串联，不存在需要手动“退出编辑模式”的粘性陷阱。

### 2.2 状态机定义与迁移图

在非空闲的常规混输预编辑态（`InputMode::DualTrack`，含前置已闭合的英文段）中，`Session` 维护独立的正交子状态机 `AmendState`（外加已钉死补丁栈 `pinned_patches: Vec<PinnedPatch>`、多碰撞 `aux2` 异步终裁状态 `pending_aux2_resolve: Option<PendingAux2Resolve>` 与一步回退标记 `last_closed_by_aux2: Option<ClosedAux2Undo>`）：

```mermaid
stateDiagram-v2
    [*] --> Normal
    Normal --> SlotEmpty: "Tab (editable CJK span exists)"
    Normal --> LockedFocus: "Left (focus rightmost span)"
    SlotEmpty --> CapsuleAux1: "a-z (Plan B global aux1)"
    SlotEmpty --> LockedFocus: "Tab (next suspect) / Left / Right"
    SlotEmpty --> Normal: "1-9 (pin char) / Backspace / Esc / Right-at-end"
    CapsuleAux1 --> Normal: "aux2 valid (auto-pin & close) / 1-9 (pin) / Right (pin & exit) / Esc (cancel)"
    CapsuleAux1 --> CapsuleAux2Hold: "aux2 triggers MohuZrm low-plausibility guard"
    CapsuleAux1 --> SlotEmpty: "Backspace (pop aux1) / Tab (pin #1 & open next slot)"
    CapsuleAux1 --> LockedFocus: "Left (drop aux1 & lock left neighbor)"
    CapsuleAux2Hold --> Normal: "1-9 (pin #1 aux1 or #2 aux2) / Right (pin #1 aux1 & exit) / Esc (cancel)"
    CapsuleAux2Hold --> CapsuleAux1: "Backspace / Left (drop aux2)"
    CapsuleAux2Hold --> SlotEmpty: "Tab (pin #1 aux1 & open next slot)"
    LockedFocus --> Normal: "1-9 (pin char) / aux2 (auto-pin & close) / Right-at-end / Esc"
    LockedFocus --> SlotEmpty: "Tab while locked_aux len==1 (pin & open next)"
    LockedFocus --> LockedFocus: "Left / Right / Tab (next suspect) / aux1 / Backspace"
    Normal --> CapsuleAux1: "Backspace when last_closed_by_aux2 is Global"
    Normal --> LockedFocus: "Backspace when last_closed_by_aux2 is Locked"
```

### 2.3 全状态 × 全按键迁移矩阵

| 当前状态 | `Tab` | `←` / `→` | `a-z`（小写字母） | `1-9`（有效范围 `1..=len`） | `Space` / 顶屏标点 | `Backspace` | `Esc` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Idle`（空缓冲）** | 透传（不消费） | 透传（不消费） | 进入 `DualTrack` 正常打字 | 正常直出数字 | 正常直出空格/标点 | 退格并记上屏后负反馈 | 透传 |
| **`Normal`（正常预编辑）** | 若全句存在至少 1 个可补码汉字 span：清零 `last_closed_by_aux2` 并进入 `SlotEmpty`（浅框落方案 A `#1` 疑点，句尾显 `[+补码 __]`）；<br>若全句无可修汉字 span（如纯英文/单键尾/全已钉死）：保持 `Normal` 并附轻提示 `无可补码字位` | `←`：清零 `last_closed_by_aux2`，进入 `LockedFocus`（实心框落最右 span）；<br>`→`：无操作（已在句尾） | 清零 `last_closed_by_aux2`；正常追加原始键续打 | 清零 `last_closed_by_aux2`；正常态选整句（或前段）**直接上屏** | 清零 `last_closed_by_aux2`；正常**整句上屏**（+ 标点），统一提交 `pinned_patches` 学习信号 | 若 `last_closed_by_aux2` 存在：撤销刚闭合的第 2 码，恢复至 `CapsuleAux1` 或 `LockedFocus(aux1)`；<br>否则：删句尾 1 个 `InputAtom`，若跨越某 `PinnedPatch` 尾部则同步弹出该补丁 | 若 `last_closed_by_aux2` 存在：撤销刚闭合的整条补丁，恢复原句留在本句；<br>否则：清空整句预编辑与所有 `pinned_patches`（**0 写库**） |
| **`SlotEmpty`（空补码槽）** | 按方案 A 疑点排名跳至第 2 疑点并升级为 `LockedFocus`（实心锁格；若全句仅 1 可修字则直接实心锁定该字） | `←`/`→`：以当前浅框字为起点按物理字序左/右移 1 格并升级为 `LockedFocus`；最右再按 `→` 退回 `Normal` | **忽略浅框硬约束**，切入 `CapsuleAux1` 走方案 B 全局隔空补码 | 采纳浅框聚焦字的 `#k` 单字替换，生成 `PinnedPatch`，**不上屏**，立即回 `Normal` | 忽略空槽，立即**整句上屏**（+ 标点） | 关闭空槽回 `Normal`（不删原始键，保留更早 `pinned_patches`） | 关闭空槽回 `Normal`（不删原始键） |
| **`CapsuleAux1`（1 码全局胶囊 `[+补码 s_]`）** | 若当前预览有效（非 0 匹配）：钉死 `#1` 补丁并基于更新后的整句立即开启新的 `SlotEmpty`（多错串联）；<br>若 0 匹配：清空无效 `aux1` 并按疑点跳入 `LockedFocus` | `→`：钉死当前 `#1` 预览（0 匹配则直接放弃）并**走出胶囊回 `Normal` 续打**；<br>`←`：放弃全局 `aux1`，以当前预览落点（或句尾）左移进入 `LockedFocus` | 作为 `aux2` 触发全局扫描：<br>① **Layer 1 拦截**：全句 active 0 匹配 → 保留 `CapsuleAux1` 原预览不破坏原句，胶囊提示 `[+s! 无二码]`；<br>② **Layer 2 拦截（仅 `MohuZrm`）**：落点跳变且 $\Delta S_{\text{lm}} < -3.5$ → 进入 `CapsuleAux2Hold` 显式确认；<br>③ **正常命中**：独享命中直接钉死 `ExactSurface`，多碰撞命中乐观闭合 + 后台 `PendingAux2Resolve` 精排，均回到 `Normal` 并置 `last_closed_by_aux2 = Global` | 选定当前隔空补码列表的第 `k` 条候选并钉死（`PinnedPatch`），**不上屏**，立即回 `Normal`（0 匹配时忽略数字） | 采纳当前有效 `#1` 预览（0 匹配则按原句）并立即**整句上屏**（+ 标点） | 删除 `aux1` 退回 `SlotEmpty`（绝不删原始键） | 放弃当前 `aux1` 预览回到 `Normal`（保留更早已钉死补丁） |
| **`CapsuleAux2Hold`（仅 `MohuZrm` 低合理性二次确认 `[+s · b?]`）** | 钉死安全的 **`#1`（原 `aux1` 稳定预览）**并开启新 `SlotEmpty` | `→`：采纳安全 **`#1`（原 `aux1` 预览）**并走出胶囊回 `Normal`；<br>`←`：丢弃可疑 `aux2` 退回 `CapsuleAux1` | 拒绝追加第 3 码，胶囊轻提示（最多吃 2 码） | **`#1` = 安全的原 `aux1` 稳定预览**、**`#2` = 低合理性 `aux2` 碰撞结果**（允许罕见专名直选）、`#3..` 其他冲突结果；选中后均**不上屏**回 `Normal` | 采纳安全 **`#1`（原 `aux1` 预览）**并立即**整句上屏**（+ 标点），绝不误采纳高概率撞码 | 删掉可疑 `aux2` 退回 `CapsuleAux1` | 放弃整个未钉死补丁回到 `Normal` |
| **`LockedFocus`（实心锁格焦点）** | `locked_aux` 为空：按方案 A 疑点排名跳至下一可修汉字疑点（仍 `LockedFocus`）；<br>`locked_aux` 为 1 码：钉死该格修改并开启新 `SlotEmpty` | 若 `locked_aux` 为 1 码且按 **`→`**：钉死该 1 码修改并回 `Normal`；<br>其余情况：清除 `locked_aux` 按物理 span 左/右移 1 格，最右按 `→` 退回 `Normal` | 仅当锁定格为可补码汉字（`raw_len` 2 或 3）时过滤 `bare_code + aux`（`allow_rare = true` 生僻字逃生舱）：<br>满额（2 码 span 敲满 2 码，或 3 码 span 敲满 1 码）自动钉死回 `Normal` 并置 `last_closed_by_aux2 = Locked`；无匹配或锁定格为满 4 码/非汉字时拒绝并轻提示 | 仅当锁定格为汉字 span 时采纳该格第 `k` 个单字候选，生成 `PinnedPatch`，**不上屏**回 `Normal`；非汉字格静默忽略并轻提示 | 采纳当前锁定格有效预览并立即**整句上屏**（+ 标点） | 若 `locked_aux` 非空：删 1 码辅码；<br>若 `locked_aux` 为空：执行原始 `InputAtom` 原子区间删除规程（§2.4.3），焦点左移一格（若缓冲变空则回 `Idle`） | 放弃未钉死的 `locked_aux` 退出焦点回 `Normal` |

**补码子态（`SlotEmpty` / `CapsuleAux1` / `CapsuleAux2Hold` / `LockedFocus`）其他按键与通用不变量**：
- **非法/未定义字符兜底**：`A-Z`、数字 `0`、超界数字 `k > current_page_cand_count`、`'`、`` ` ``、`/` 一律在补码子态内消费并忽略（附轻提示，**严禁**透传给 `handle_printable_char` 生成 `TailIdent` 或开启 `CapSpan`/`VerbatimSpan`）。
- **翻页键**：`PageNext` / `PagePrev` 与 `-` / `=` 在补码子态内一律按翻页处理（即使当前只有 1 页也静默忽略，**绝不当作标点触发整句上屏**）；**每次补码子态切换、修改 `aux1`、或移动焦点时，必须立即重置 `page_index = 0`**。
- **`Enter`**：保持全系统“原样提交原始 ASCII 键流”既有语义，清空所有补丁且**0 写库**。

### 2.4 全边界条件与共存规范

1. **多处补丁叠加顺序、同位二次修正与前段上屏**：
   - 每个 `PinnedPatch` 以不可变的**全句原始键偏移区间 `raw_key_range: Range<usize>`** 为唯一锚点，允许多处互不重叠补丁以任意顺序叠加生效。
   - **同位覆盖（二次修正）**：若后续补丁落点与已有 `PinnedPatch` 的 `raw_key_range` 重叠，新补丁替换旧补丁约束与 `preferred_surface`，但**继承最早一条补丁的 `original_rejected_surface`**；若最终改回 `original_rejected_surface`，直接移除该补丁（净零学习信号）。
   - **已钉死字位退出方案 A 疑点队列**：已被 `PinnedPatch` 覆盖的 span，其方案 A 分歧度强制视为 `0.0`，不重复显示预警虚线，也不再进入后续 `Tab` 的 `ranked_suspects`。
   - **前段上屏（Partial Commit，`consumed_keys < total_keys`）**：仅消费 `raw_key_range.end <= consumed_keys` 的补丁并结算其学习信号；保留 `raw_key_range.start >= consumed_keys` 的补丁并将区间统一左移 `-consumed_keys`；防御性丢弃横跨边界的补丁。
2. **`last_closed_by_aux2` 清零与补丁后继续打新字再按 `Backspace`**：
   - 满 2 码自动闭合回 `Normal` 时设置 `last_closed_by_aux2 = Some(...)`；**任何非紧邻 `Backspace`/`Esc` 的交互（包括新输入任意字母/符号、按 `Tab`/`Left`/`Right`、翻页、选重、`set_config`）均立即清零 `last_closed_by_aux2`**，杜绝“闭合 → `Tab` → `Esc` → `Backspace`”误复活过期胶囊。
   - 刚闭合后立即按 `Backspace` → 精确撤销第 2 码回到 1 码胶囊（原句键数不减）；续打新字后再连续按 `Backspace` → 正常逐键删句尾 `InputAtom`，当 `new_total_keys < patch.raw_key_range.end` 时自动弹出并销毁对应补丁。
3. **`LockedFocus` 按 `Backspace` 删除原始键的原子级清理规程**：
   - 由于 `Session.atoms`（[session.rs](../crates/tiger-core/src/session.rs) `InputAtom`）包含零键宽控制原子（`OpenVerbatimQuote`、`CloseVerbatimQuote`、`CloseCapQuote`、`OpenPinyinBacktick`）、依赖前置键数的 `TailIdent { tail_len, ch }` 以及 `CapStart`/`CapAppend`，删除 `[del_start..del_end)`（键长 `del_len`）时必须执行原子级规整：
     1. 按 `parse_atoms` 的键位映射精确移除对应 `atoms` 区间；
     2. 同步移除因此变空的成对引号/闭合控制原子（防止遗留孤立的 `OpenVerbatimQuote` 或 `CloseCapQuote`）；
     3. 若截断了 `CapStart` 但其后仍残留 `CapAppend`，复用 `drop_leading_key_atoms` 规范将其合法降级，并重算受影响的 `TailIdent.tail_len`；
     4. 移除与 `[del_start..del_end)` 重叠的 `pinned_patches`，将其右侧补丁的 `raw_key_range` 统一左移 `-del_len`；重解后若平移后的补丁区间与新词图边界不再合法对齐（例如跨越新合并的段界），自动剔除该失效补丁。
4. **与特殊输入子模式共存（零串扰）**：
   - `InputMode::QuickSymbol`（`;a-z`）、`InputMode::ReverseLookup`（`` `taotie ``）、尚未闭合的 `InputMode::VerbatimSpan`（`'raw` 未闭合）及句尾活跃 `InputMode::CapSpan`：在专属子模式活跃期间**禁止进入补码槽**（`Tab` / `←` / `→` 不启动 `SlotEmpty` 或 `LockedFocus`）。
   - 若句中前段存在**已闭合**的英文胶囊 `'go'` 或 `CapSpan`（如 `我用 'go' 写完`），句尾已回到 `DualTrack` 中文输入流，则完全支持正常进入补码态。
5. **中英混排处理**：
   - 统一键位坐标系包含所有 `LatticeSegment` 的字符键长（与 `LatticeSegment::key_len()` 完全一致），确保英文段之后汉字 span 的 `raw_key_range` 精确无偏移。
   - `EngAuto`、`EngCap`、`EngVerbatim`、`Ident`、`CustomPhrase`、`FastPhrase`、`QuickSymbol`、`PinyinLookup`、`IncompleteTail` span **一律排除出方案 B 全局扫描与方案 A 疑点预警**。
   - 在 `LockedFocus` 下，光标可停驻在英文段上以便按 `Backspace` 删除整段原始键，但禁用 `a-z` 辅码与 `1-9` 选字（按 `Tab` 自动跳向最近的可修汉字疑点）。
6. **繁体滤镜、`FastPhrase` 与 `jx: 你 > 您` 不变量**：
   - 补码锚定、词典匹配与学习记录全部工作在**简体内部表面**上，`config.traditional_output` 仅在最终输出前通过 `apply_post_filters` 转换；只要 `pinned_patches` 非空或处于非 `Normal` 补码态，跳过 `apply_fast_phrases`。
   - **虎码 `jx: 你 > 您` 保护**：方案 A 绝不主动引导 `jx: 你 -> 您`；若用户**显式**对 `jx` 输入 `Tab + y` / `yh` 或锁格选 `您`，解码器对受约束的 `is_amended` 边豁免 `nin_demotion` 与 `flips_ni_to_nin`（允许当次整句正确输出 `您`），同时 §4 学习闭环严格拦截 `Tiger + "jx" + "您"` 写入 2 码习惯库。
7. **3 码全码字与 `MohuZrm` 双层护栏**：
   - 3 码全码字（如虎码 `设=srs`、`万=fpd`）补 1 码后，句末直接 `Space` 上屏，句中按 `→` 走出胶囊续打；若误敲第 2 键：
     - **Layer 1（双方案通用）**：全句 `dict.is_active_amend_entry(e)` 匹配数为 `0` 时，拒绝该 `aux2` 键，保持原 1 码预览不破坏句子，胶囊标示 `[+s! 无二码]`；
     - **Layer 2（`MohuZrm` 专属，应对 `55%–59%` 随机撞码）**：若 `aux2` 最佳结果相对 `aux1` 预览发生**落点 span 跳变**，且相对未补码原句的局部 5-gram 语义增益满足 $\Delta S_{\text{lm}} < -3.5\text{ nats}$，不自动闭合，转入 `CapsuleAux2Hold`：**`#1` 默认保持经过验证的稳定 `aux1` 预览**（`Space` / `→` / `Tab` / `1` 均安全采纳 `aux1`），**`#2` 展示低合理性 `aux2` 结果**（显式按 `2` 仍可采纳罕见专名）。
8. **按原始码长（`raw_len`）的准入表与切分错边界**：
   | 原始汉字 span 码长 | 方案 B 全局隔空补码 | `SlotEmpty` / `LockedFocus` `1-9` 选重 | `LockedFocus` 单格敲 `a-z` 补码 |
   | :---: | :---: | :---: | :--- |
   | `raw_len == 2` | **允许**（最多补 2 码，active tier） | **允许** | **允许**（最多补 2 码，`allow_rare = true`） |
   | `raw_len == 3` | **允许**（最多补 1 码凑 4 码，active tier） | **允许** | **允许**（最多补 1 码，`allow_rare = true`） |
   | `raw_len == 4` | **排除**（已满 4 码无辅码空间） | **允许**（同码重码字替换） | 拒绝并轻提示 `已满 4 码` |
   | `raw_len == 1` (`Single1`) | **排除**（直接继续打第 2 键即可） | 不触发补码槽 | 禁用 |
   - **切分错边界（§1.2 占比 `8.2%–14.5%`）**：当原始整句因跨字粘连被错切（例如 4 键被切为 `3+1` 而非 `2+2`）导致目标 2 键 span 在 `#1` 中不存在时，方案 B 扫描不会强行重切，由第 0 层候选栏 Diff 高亮（若正确切分在 Top-5）或第 3 层 `LockedFocus` 退格重打兜底。

---

## 3. 解码器、会话与异步架构设计

### 3.1 Post-Wave-0 无冻结干净架构的直接红利

Wave 0 移除了 `Session.frozen_prefix`、`FrozenConstraint`、`DecodeConfig.freeze_horizon_keys` 与 `DecodeOutput.updated_frozen`，使 Wave 2 补码引擎获得三项直接红利：

1. **零冻结致盲**：全句自始至终保留完整 N-best 竞争路径，句首第 1–3 字不会被提前冻结，方案 A 的混淆分歧度 $D_i$ 对全句均匀有效。
2. **零解冻状态机**：补码落在句首任意位置时，直接携带 `amend_constraints` 重跑无冻结词图即可自然级联重解左右邻字，无需任何解冻回滚逻辑。
3. **缓存键正交极简**：`FullCacheKey`、`PrefixBeamState` 与边级缓存复用只需在无冻结键基础上统一增加 `amend_fp: u64`。

### 3.2 方案感知词典分级与 `SpanAuxConstraint` 词图锚定解码

#### 3.2.1 `TigerDict` 方案与存储形态感知辅助方法（规避 `core.tigerdict` 零权重陷阱）

> [!WARNING]
> 在生产态与 WASM 加载的 `TGRDCT01` v5 零拷贝 `core.tigerdict` 中（[compiled.rs](../crates/tiger-core/src/compiled.rs) `DictEntry::read`），每条表项仅占 4 字节（`Cp24` + 标志位），**行级 `DictEntry.weight` 硬编码为 `0`**；而在 `MohuZrm` 的 3 码（`YYX`）与 4 码（`YYXX`）桶中（[dict.rs](../crates/tiger-core/src/dict.rs)），`cruise_only_prefix` 仅在 `Primary2` 上置位、3/4 码桶恒为 `false`。因此严禁直接判 `!e.cruise_only_prefix && e.weight > 0`！

在 `TigerDict`（[dict.rs](../crates/tiger-core/src/dict.rs)）中统一暴露三个辅助方法，查表一律使用既有 `active_entries` / `active_entries_into`：

```rust
impl TigerDict {
    /// 跨编译态 (mapped `dict.meta` u32) 与内存态 (`char_meta`) 统一查询字级最大权重
    pub fn char_max_weight(&self, ch: char) -> u64 { ... }

    /// 方案感知词条权重：
    /// - MohuZrm：始终返回 per-reading 的 `e.weight`（保留多音字主次读音区分）；
    /// - Tiger：编译态 (`self.mapped.is_some()`) 从 `char_max_weight(e.ch)` 读取，文本态返回 `e.weight`。
    pub fn entry_weight(&self, e: &DictEntry) -> u64 { ... }

    /// 补码常用字分级准入判定（对齐 §1.3 实证口径）：
    /// - Tiger：`!e.cruise_only_prefix && self.entry_weight(e) > 0`
    /// - MohuZrm：`e.weight > 0 && !(e.weight <= 1 && self.char_max_weight(e.ch) >= 1000)`
    ///   （显式拦截 3/4 码桶中 `cruise_only_prefix == false` 的罕见多音次读音）
    pub fn is_active_amend_entry(&self, e: &DictEntry) -> bool { ... }
}
```

#### 3.2.2 `SpanAuxConstraint` 数据结构与 `decoder.rs` 全边类型锚定规则

在 `crates/tiger-core/src/amend.rs`（新模块，`#![forbid(unsafe_code)]`）定义：

```rust
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ConstraintKind {
    /// 要求区间内汉字在当前 InputScheme 词典中存在 `raw_code + aux_keys` 前缀编码
    AuxPrefix { aux_keys: String, allow_rare: bool },
    /// 显式钉死该区间的简体表面（来自 1-9 选字、独享 aux2 或 NN 终裁后的 aux2）
    ExactSurface { surface: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SpanAuxConstraint {
    /// 全句 LatticeSegment 统一键位偏移区间（含前置英文段长度）
    pub raw_start: usize,
    pub raw_end: usize,
    pub kind: ConstraintKind,
    /// 创建该补丁时原句是否处于 2code 体制（防止锚定后误退化回 Pass 1）
    pub preserve_two_code_regime: bool,
}
```

**接入 `crates/tiger-core/src/decoder.rs` 的 6 条硬规则**：

1. **零侵入挂载**：在 `ExtraScoringContext<'a>` 中增加 `pub amend_constraints: &'a [SpanAuxConstraint]`（默认 `&[]`）。为空时热路径零分配、零逻辑分叉，确保 `NOLEARN` **`0.00%` 漂移**。
2. **全边类型区间冲突硬抑制（防非中文边绕过锚点）**：
   - 在 `populate_lattice_edges`（覆盖 `populate_dual_edges`、`populate_dual_tail_edges`、以及 `Cap`/`Verbatim`/`Ident`/`Pinyin` 边构造）中，对**全部边类型**——包括 `EdgePayload::Zh`、`EdgePayload::ZhCompound2`、`EdgePayload::ZhPhrase`（领域短语 + 个人实体，最长 24 键）、`SpanKind::CustomPhrase`（最长 8 键）、`SpanKind::EngAuto`（最长 24 键）以及 `EdgePayload::Tail`（`run_beam_dp` 尾边注入）——凡非锚定边 `e` 与任意约束 `c` 区间相交（`e.raw_start < c.raw_end && e.raw_end > c.raw_start`），**一律抑制不发射**。
3. **`O(1)` 桶查表、`dict_rank` 从 `1` 重排与 `edge_node_limit` 豁免**：
   - 在 `pos == c.raw_start` 处仅发射 `raw_end == c.raw_end` 且标记 `is_amended: bool = true` 的受约束 `EdgePayload::Zh` 边：
     - `AuxPrefix { aux_keys, allow_rare }`：拼出 `full_prefix = format!("{raw_code}{aux_keys}")`（总长 3 或 4），调用 `dict.active_entries_into(&full_prefix, false, &mut buf)`（`O(1)` 查表），按 `allow_rare || dict.is_active_amend_entry(e)` 过滤；
     - `ExactSurface { surface }`：直接发射唯一允许的该字边（保留其词典元信息，按 `tier_delta = 0.0`、`rank_penalty = 0.0`）。
   - 所有受约束边**重新从 `dict_rank = 1` 顺序编号**、`tier_delta = 0.0`，同时在槽位截断（`DEFAULT_SLOT_CAPS` / `MOHU_ZRM_SLOT_CAPS`）与 `edge_node_limit`（`fast_preedit` rank 截断）中对 `is_amended == true` 的边**完全豁免**，杜绝生僻字或低排名补码字在 `fast_preedit` 中被误剪死。
4. **保活 `two_code_pass` 与 `is_neural_2code_regime`（根治退化悖论）**：
   - 因为原始 `LatticeSegment::Dual.keys` 长度一字未动，`c.raw_end - c.raw_start == 2` 依然满足 `is_valid_two_code_hyp`；
   - 同步在 `detect_two_code_signature` 中规定：若 `amend_constraints` 存在 `preserve_two_code_regime == true` 且 `raw_end - raw_start == 2` 的约束，即使其 `tier_delta` 已置为 `0.0`，依然保持 `eligible = true` 允许进入 Pass 2（`two_code_pass`）评估竞争，防止仅靠该派生字触发 `two_code_pass` 的句子在钉死后反被降级回 Pass 1。
5. **显式补码 `jx: 您` 豁免**：
   - 在 `compute_zh_char_channel` 的 `nin_demotion`（`-11.50`）以及 Stage-2 神经重排守门 `flips_ni_to_nin` 中，对落点属于 `is_amended == true` 约束区间的边予以豁免，尊重用户显式敲入 `Tab + y/yh` 或锁格选择 `您` 的意图（而 §4 学习闭环继续严格拦截 `jx -> 您` 入库）。
6. **无解自动降级兜底（防空候选）**：
   - 若带 `amend_constraints` 的词图 DP 返回 `unique_hyps.is_empty()`（例如极端边界下约束与切分冲突或 `AuxPrefix` 过滤后 0 边），按 LIFO 丢弃最新冲突约束重试直至 `unique_hyps` 非空（最坏退回无约束词图），绝不向上层返回空候选或导致 `Space` 上屏原始 ASCII。

### 3.3 方案 A 混淆网络与方案 B 实时搜索预算

```mermaid
flowchart LR
    D0["Current DecodeOutput (Top-K Hyps)"] -->|"O(K * L) < 20 us"| CN["Plan A Confusion Network: D_i & AltChars"]
    CN -->|"D_i >= 0.25 & dist >= 6"| UI1["Steady-Zone Subtle Underline"]
    CN -->|"Tab (SlotEmpty)"| UI2["Soft Focus #1 + 1-9 Char Alts"]
    CN -->|"Soft Prior w_nb = 1.5"| S1
    AUX["Tab + aux1 / aux2"] -->|"O(L) is_active_amend_entry"| S1["Stage-1 Local Run Window [i..i+5] + EOS + Isolation + 1-Neighbor Cascade (< 0.15 ms)"]
    S1 -->|"Tiger K=8/4 | MohuZrm K=12/6"| POOL["Shortlist Top-K Sentences"]
    POOL -->|"Unique aux2: direct pin | Multi: instant preview (< 0.2 ms)"| UI3["Non-Blocking Main Thread Snapshot"]
    POOL -->|"AsyncEngineHost worker (cancellable)"| S2["Stage-2 TGRNN03 Shared-Prefix Rerank (w_nb_s2 = 0)"]
    S2 -->|"poll_refined or Space Path A Join"| UI4["Finalized Patch / Commit"]
```

1. **方案 A 混淆网络构造（`< 20 us`，零额外模型调用）**：
   - 输入：当前 `DecodeOutput.candidates`（过滤掉 `consumed_keys < active_key_count` 的前段候选，保留完整整句 `Top-K`，`K <= 24`）。
   - 计算归一化后验概率 $p_k = \frac{\exp(s_k - s_0)}{\sum_j \exp(s_j - s_0)}$。
   - 对 `#1` 的每个可修汉字 span $i$（原始键区间 $[a_i, b_i)$，排除已钉死区间与非汉字 span）：遍历候选 $k$ 对精确对齐 $[a_i, b_i)$ 的汉字表面累加投票 `vote[ch]`（跨界重切不投票给 $c_i^{(1)}$，自然抬高分歧度以捕获切分错），得 $D_i = (1.0 - \text{vote}[c_i^{(1)}]).\text{clamp}(0.0, 1.0)$；按 `vote` 降序产出混淆备选字，并以该码桶内按局部 5-gram 重排的高频同码字补足翻页池。
2. **方案 B Stage-1 完整局部快筛（`< 0.15 ms`，严格对齐主解码器信号）**：
   - 在 scratch 原型中，每枚举一个候选都重算全句 5-gram，导致 Stage-1 耗时 `2.6–3.9 ms`。生产实现利用 5-gram 与最长 6 字词凝聚（`word_cohesion_6_with_overlay`）的有限局部依赖，对每个碰撞替换 `(span_idx = i, ch = c')`（及左/右 1-邻字级联变体）仅在其所属**连续 CJK run** 内重算局部窗口 `[i .. (i + 5).min(run_end)]` 的差值：
     - **完整局部信号对齐**（杜绝粗筛排序与主解码器偏离）：
       1. 复用 `lm.score_zh_5g_cached_detailed`（含 `PackOverlay` 领域词凝聚 `W`，6 字窗口覆盖至 `i + 5`）与 `lm.char_isolation_penalty_5g`（孤立字惩罚）；
       2. 句首（`i < 4`）左侧上下文从 `seed_context_from_history(model_history)` 播种（非硬编码 `BOS`），并计入滚动 `committed_history` `Cache-LM` 差值；
       3. 遇到混排英文段严格按 `bridge_fivegram_hist` 截断历史并清空 `zh_tail`（禁止跨英文段凑假中文词凝聚）；
       4. 当替换位落入句尾 4 字（`i >= run_end.saturating_sub(4)`）时补算 `Δ(0.65 * eos_ln_prob_5g)`；
       5. 叠加 `MohuZrm` `dict.reading_prior_ln(c', e.weight)`（3 码乘 `0.5`、4 码乘 `0.25`）以及 `config.enable_user_learning` 时的 `UserStore` `habit_delta + bigram_habit_delta`。
   - **粗筛综合打分与方案特化 Top-K**：
     $$S_{\text{prefilter}}(i, c') = \Delta S_{\text{local}}(i, c') + 0.15 \ln(1 + \text{dict.entry\_weight}(e)) + w_{\text{nb}} \cdot D_i + \mathbb{I}_{\text{cascade}} \cdot (-0.6)$$
     其中 $w_{\text{nb}} = 1.5$（纯 3-gram 下替换为 3-gram 局部窗口差值 + 同式软先验）。按 §1.3 无损实证上限裁剪去重完整句池：
     - `InputScheme::Tiger`：**`aux1: K = 8`**、**`aux2: K = 4`**；
     - `InputScheme::MohuZrm`：**`aux1: K = 12`**、**`aux2: K = 6`**。
3. **Stage-2 `TGRNN03` 共享前缀异步精排与 `aux2` 双路径分化**：
   - Stage-2 复用 `nn.score_candidates_shared_prefix_for_regime_cancellable`（[neural.rs](../crates/tiger-core/src/neural.rs)），最终排序分：
     $$S_{\text{final}} = 0.6 \cdot \Delta S_{5\text{g}} + 1.0 \cdot \Delta S_{\text{nn}} + 0.4 \cdot \Delta S_{\text{eos}} + 0.15 \ln(1 + \text{dict.entry\_weight}(e)) + \mathbb{I}_{\text{cascade}} \cdot (-0.6)$$
     其中 **`w_nb_s2 = 0.0`**（有 `TGRNN03` 时绝不让方案 A 干扰最终精排；无 `TGRNN03` 的纯 `5g`/`3g` 体制直接沿用 $S_{\text{prefilter}}$ 排序）。
   - **`aux2` 独享快路径 vs 多碰撞异步精排路径**（消除 `NN p95 = 17.4–92.1 ms` 阻塞主线程的矛盾）：
     - **独享命中（`active_matches == 1`）**：`0` 次 NN 调用，主线程 `< 0.2 ms` 直接钉死 `ExactSurface` 回到 `Normal`，并入队钉死后的锚定整句后台精排。
     - **多碰撞命中（`active_matches >= 2`，`K <= 4` Tiger / `K <= 6` MohuZrm）**：主线程 `< 0.2 ms` 用 Stage-1 `#1` **乐观闭合回 `Normal`**（用户零等待即可直接续打或按 `Space`，同时置 `neural_pending = true`），并在 `Session` 记录临时 `pending_aux2_resolve: Option<PendingAux2Resolve>`（携带 `K` 个碰撞候选与对应原键区间）；后台 worker 对该 `K` 条候选跑 `TGRNN03` 精排后：
       - 若用户在精排期间未输入新键，精排完成时通过 `poll_refined` 将 NN 胜出者正式落地为 `ExactSurface` 补丁并重解刷新整句；
       - 若用户在精排期间直接按 `Space`/标点上屏，触发 **Path A Join** 等待 `PendingAux2Resolve` 精排收敛并落地 NN 胜出者后再完成整句上屏（100% 拿满 `96.8%/96.5%` 神经精度！）；
       - 若用户在精排未完成前就开始继续敲入后续新字，新键的后台精排任务携带该 `PendingAux2Resolve` 先在工作线程内对其锚定前缀完成 `K` 选 1 终裁，再以终裁 `ExactSurface` 精排包含新字的整句，兼顾主线程 `< 1.5 ms` 零卡顿与全神经精度！

### 3.4 与 `AsyncEngineHost`、`FullCachePool`、`PrefixReuse` 及生命周期的协同

对照 [pool.rs](../crates/tiger-core/src/pool.rs) 与 [session.rs](../crates/tiger-core/src/session.rs)，严格执行以下并发、路由与缓存协议：

1. **叶节点无嵌套锁（Leaf-Only Lock Discipline）**：
   - `amend_state`、`pinned_patches`、`pending_aux2_resolve` 与 `last_closed_by_aux2` 全部归属 `Session` 内部，受既有 `entry.session` 锁保护，不引入任何新锁。
2. **双载荷异步作业模型（杜绝 `ExactDecodeCache` 污染与竞态覆写）**：
   - 将 `PendingNeuralInput` 与 `RefinedNeuralOutput` 升级为带判别式的双载荷枚举：
     - `NormalLattice { segments, amend_constraints, pending_aux2_resolve, ... }` → 产出完整整句 `ExactDecodeCache`，写入 `session.refined_exact_cache`；
     - `AmendAuxSearch { aux_keys, expected_phase, shortlist_candidates, ... }` → 产出 `CapsuleAux1` 隔空补码排序列表，**绝不写入 `session.refined_exact_cache`**。
   - `commit_refined_neural_output` 强制校验 **`self.revision == out.revision && self.amend_state.matches_payload(&out)`**，确保 `poll_refined` 迟到时绝不会把过期的 `CapsuleAux1` 精排覆写到已闭合的 `Normal` 快照上。
3. **`action_needs_unchanged_full_decode` 全态精确路由表（[session.rs](../crates/tiger-core/src/session.rs)）**：
   | 按键动作 | `Normal`（非特殊子模式） | `SlotEmpty` / `CapsuleAux1` / `CapsuleAux2Hold` / `LockedFocus` | 路由说明 |
   | :--- | :---: | :---: | :--- |
   | `Space` / 顶屏标点 | `true`（Path A） | `true`（Path A） | 同步 Join/Takeover（若在 `CapsuleAux1` 或有 `PendingAux2Resolve` 则先收口补码精排再整句上屏） |
   | `Tab` / `Left` | **`true`（Path A Join）** | `false`（Path B / 内存切态） | 首次按 `Tab` 或 `←` 走 Path A Join，保证方案 A 疑点排名与 `LockedFocus` 首字基于最新 Stage-2 精排而非过期 Stage-1 |
   | `Right` | `false` | `false` | 走出胶囊或移动焦点均为非提交交互 |
   | `SelectCandidate` / 数字 `1-9` | 按既有规则（`true` 提交） | **`false`（Path B）** | 补码态下 `1-9` 为“钉死单处修改不上屏”，绝不误入 Path A WYSIWYG 提交流程 |
   | `PageNext` / `PagePrev` | `true` | `false` | 补码态纯内存翻页当前补码/单字候选，不触发全句重解 |
   | `a-z` / `Backspace` / `Esc` | `false`（Path B） | `false`（Path B） | `CapsuleAux1` 敲 `aux1`/`aux2` 立即取消旧任务；`pool.rs` `odd_key_exemptions` 显式增加 **`!session.in_amend_mode()`** 门控，严禁保活旧普打任务 |
4. **全路径缓存指纹一致性（防脏边残留）**：
   - 在 `FullCacheKey`、Pass 1 `prefix_state`、Pass 2 `two_code_prefix_state`、以及边级复用判定 **`edge_common_opt`** 与 **`two_edge_reused`** 中**全部加入 `amend_fp: u64`**（对按 `raw_start` 排序的 `&[SpanAuxConstraint]` 稳定哈希；无约束时恒为 `0`）。
   - 当 `amend_fp` 变化时，跳过边级和 DP 前缀复用执行一次干净的锚定重解（消除脏边与前瞻 `lookahead_scores` 残留）；补丁钉死回 `Normal` 后继续追加新键期间 `amend_fp` 恒定，Pass 1 / Pass 2 `PrefixReuse` 恢复 **100% 增量复用**，`NeuralKvTrie` 自动命中补丁位之前的全部共享 token 前缀。
5. **统一快照装饰与会话生命周期不变量**：
   - 抽离统一辅助函数 `decorate_snapshot_with_amend`，供 `build_paged_snapshot`、`build_snapshot_from_page` 以及只读 **`Session::snapshot(&self, engine)`**（`/api/init`、`/api/config`）共用，确保所有入口返回的 `amend_ui`、`preedit_segments` 焦点元数据与 `diff_ranges` 严格一致；
   - `Session::reset` 必须清空 `amend_state`、`pinned_patches`、`pending_aux2_resolve` 与 `last_closed_by_aux2`；
   - `Session::set_config` 在 `input_scheme` 发生切换或 `enable_smart_amend` 变为 `false` 时，必须清空全部补码态与已钉死补丁；
   - `Session::handle_sequence_fast` 在 `amend_state != Normal || !pinned_patches.is_empty()` 时自动退回逐键 `handle_key`，防止快路径绕过 FSM。

### 3.5 `tiger-types` 协议扩展、WASM 与 Web Demo / `tiger-cli` 设计

#### 3.5.1 `crates/tiger-types/src/lib.rs` 增量协议与跨端兼容性

所有新增字段均带 `#[serde(default)]` 以保持 JSON 协议向后兼容（Rust 侧需同步更新 workspace 与路径依赖 `platform/wind` 中的结构体字面量构造或补充 `..Default::default()`）：

```rust
// 1. KeyAction 新增 3 个导航/补码变体（serde: "tab" / "left" / "right"）
pub enum KeyAction {
    Char { ch: char },
    Backspace,
    Space,
    Enter,
    Escape,
    SelectCandidate { index: usize },
    PageNext,
    PagePrev,
    Tab,
    Left,
    Right,
}

// 2. Preedit 焦点与预警元数据（preedit_segments 严格与真实 spans 1:1 对齐，不插入伪胶囊段）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreeditFocusKind {
    #[default]
    None,
    SoftSuspect,   // SlotEmpty: 方案 A 第 1 疑点浅虚框
    LockedSolid,   // LockedFocus: 实心高亮锁格
    AmendPreview,  // CapsuleAux1 / CapsuleAux2Hold: 隔空补码实时预览落点
    Pinned,        // 已钉死的补丁字位轻标示
}

// PreeditSegment 新增字段（均 #[serde(default)]）:
//   pub suspect_level: u8,              // 0=无, 1=稳态区低置信弱下划线
//   pub focus_kind: PreeditFocusKind,
//   pub span_index: Option<usize>,

// 3. CandidateView 新增字段（均 #[serde(default)]）:
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextDiffRange {
    /// 按 Unicode 标量值 (char) 索引；JS 前端必须用 `Array.from(cand.text)` 切片，严禁 `.slice()`
    pub char_start: usize,
    pub char_end: usize,
}
// CandidateView 新增:
//   pub diff_ranges: Vec<TextDiffRange>, // 相对 #1 候选的差异字区间（第 0 块积木）
//   pub amend_span_index: Option<usize>, // CapsuleAux1 候选命中的目标字位

// 4. SessionSnapshot 新增补码 UI 状态摘要（#[serde(default)]）:
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AmendPhase {
    Normal,
    SlotEmpty,
    CapsuleAux1,
    CapsuleAux2Hold,
    LockedFocus,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AmendUiState {
    pub phase: AmendPhase,
    pub aux_keys: String,
    pub focus_span_index: Option<usize>,
    pub pinned_count: usize,
    #[serde(default)]
    pub warning: Option<String>,
    /// 为 true 时提示 UI：此时按 1-9 为“钉死单处修改不上屏”
    pub digit_pins_only: bool,
}
// SessionSnapshot 新增:
//   #[serde(default)]
//   pub amend_ui: Option<AmendUiState>,

// 5. DecodeConfig 新增纯交互/展示层开关（均 #[serde(default)]；
//    明确不计入 decoder.rs::config_fingerprint，调节阈值不冲刷解码缓存！）:
//   pub enable_smart_amend: bool,       // 默认 true
//   pub enable_suspect_underline: bool, // 默认 true
//   pub suspect_warn_threshold: f64,    // 默认 0.25
//   pub suspect_tail_guard_keys: usize, // 默认 6（避开句尾 4-6 键）
```

**`diff_ranges` 计算时机与跨端一致性规则**：
- `diff_ranges` **必须在 `apply_fast_phrases` 与 `apply_post_filters`（`traditional_output` 繁转与去重）全部完成后**，直接对比最终 `cand.text` 的 `Vec<char>` 与 `candidates[0].text` 的 `Vec<char>` 计算（天然对齐 `pangu_spacing` 空格，并跳过 `consumed_keys < active_key_count` 的前段上屏候选以及单字替换候选）。
- `map_sequence_char` 补充 `'\t' => Some(KeyAction::Tab)`；`BatchKeysRequest` 增加可选 `#[serde(default)] pub actions: Option<Vec<KeyAction>>`（非空时优先于 `sequence` 回放）。`tiger-wasm` 回放 `BatchKeysRequest.actions` 时统一对补码控制键（`Tab` / `Left` / `Right` / `SelectCandidate` / `Space` / `Enter`）走确定性非延迟步进。
- **WASM 后台精排对齐（[tiger-wasm/src/lib.rs](../crates/tiger-wasm/src/lib.rs) 与 [web/worker.js](../web/worker.js)）**：同步扩展 `Session::refine_pending_neural` 支持 `AmendAuxSearch`（`CapsuleAux1`）与 `PendingAux2Resolve` 精排；在 `web/worker.js` `scheduleBackgroundRefine` 中，当快照 `amend_ui?.phase === "capsule_aux1"` 或存在待终裁 `aux2` 时，将 debounce 由 `180 ms` 缩短至 **`<= 30 ms`**，消除 WASM 端补码预览滞后感。

#### 3.5.2 Web Demo (`web/index.html`) 交互与视觉规范

1. **配置同步**：在 `index.html` 的 `DEFAULT_CONFIG` 中同步补齐 4 个 `DecodeConfig` 新开关默认值，防止 `pushConfig` 覆盖丢字段。
2. **按键捕获（`keydown` 处理器）**：
   - 当 `onCanvas && state.snapshot.mode !== "idle"` 时，拦截 `e.key === "Tab"`、`ArrowLeft`、`ArrowRight`，依次调用 `e.preventDefault()`、**`markKeydownHandled()`**（防止移动端 `beforeinput`/`input` 双发）与 `sendKey({ type: "tab" | "left" | "right" })`；
   - **空闲态无障碍保护**：当 `state.snapshot.mode === "idle"` 时**不调用 `e.preventDefault()`**，保留浏览器原生 `Tab` 焦点遍历与方向键体验。
3. **数字键与翻页分流（`dispatchPrintableChar`）**：
   - 当 `state.snapshot.amend_ui && state.snapshot.amend_ui.digit_pins_only` 为 `true` 时，**无视 `digitSelectToggle` 复选框门控与句尾英文判定**，直接放行 `1..=min(9, cands.length)` 发送 `select_candidate`，并在候选栏头部显示极简状态徽章（如 `选字钉死 · Space 上屏`）；补码态下 `-`/`=` 始终走 `page_prev`/`page_next`。
4. **画布编码段 + `#1` 汉字双处同步视觉标注与 UTF-16 安全渲染**：
   - 句尾胶囊 `[+补码 s_]` 由前端读取 `snapshot.amend_ui` 直接渲染在画布末尾（保持 `preedit_segments` 与真实 `spans` 严格 1:1 对齐）；
   - 由于画布渲染拉丁编码段而汉字展示在候选栏 `#1`，前端需按 `span_index` 将 `.pre-suspect` / `.pre-soft-focus` / `.pre-locked-focus` / `.pre-amend-preview` **双处同步应用到画布 `preedit_segments` 和 `#1` 候选字面（`cand.spans[span_index]`）**，让用户视线停留在汉字上即可直觉看到预警与聚焦；
   - 渲染 `cand.diff_ranges` 时**强制使用 `Array.from(cand.text)` 按 Unicode 标量值切片**，严禁使用按 UTF-16 code unit 切片的 `cand.text.slice(...)`（防止 CJK Ext B–G 生僻字截断代理对乱码）；
   - CSS 复用既有变量（`--accent`、`--warn-fg`、`--ok-bg`、`--ok-fg`）：`.pre-suspect`（`1.5px dotted var(--warn-fg)`）、`.pre-soft-focus`（`1.5px dashed var(--accent)`）、`.pre-locked-focus`（`2px solid var(--accent)` + `--accent-soft`）、`.pre-amend-preview`（`--ok-bg` / `--ok-fg`）、`.cand-diff`（加粗着色 + 下划线）。

#### 3.5.3 `tiger-cli` 交互调试能力（`crates/tiger-cli/src/main.rs`）

扩展 `tiger-cli decode` 支持 `--scheme <tiger|mohu-zrm>` 与 `--script` 令牌流（如 `<TAB>`、`<LEFT>`、`<RIGHT>`、`<BS>`、`<ESC>`、`<1>`–`<9>`、`<SPC>`），逐步打印当前 `AmendUiState`、带字位标记的预编辑（`?` 预警、`[字]` 浅框、`【字】` 实心锁格、`[+s_]` 胶囊）、Top-5 候选（含 `*差异字*` Diff 标记）与单步 `decode_us`。

---

## 4. 与 Wave 1 用户学习系统的闭环对接

### 4.1 对齐 Wave 1 已落地契约

Wave 1 已在 [docs/LEARNING.md](LEARNING.md) 与 [crates/tiger-core/src/learning.rs](../crates/tiger-core/src/learning.rs) 中落地完整补码学习写入契约，并全部吸纳了 §4.4 的 7 项对齐建议：

```rust
pub struct AmendCorrection {
    pub scheme: InputScheme,
    /// 不带 `"mohu_zrm:"` 前缀的纯小写 ASCII 裸码（单字 2/3 键或级联规范 2 码拼接串）
    pub bare_code: String,
    pub rejected_surface: String,
    pub preferred_surface: String,
    pub span_range: std::ops::Range<usize>,
    pub score_gap: Option<f64>,
    /// 共享体制位掩码（`engine_regime_tag(engine, is_two_code)`：`REGIME_TWO_CODE | REGIME_FIVEGRAM | REGIME_NEURAL | neural_tier`）
    pub regime_tag: u8,
    /// 辅码键数：`0 = digit_pick`、`1 = aux1`、`2 = aux2`
    pub aux_len: u8,
    /// 严格在提交期由最终 `committed_spans[..span_range.start]` 或 `committed_history` 实时解析
    pub left_cjk: Option<char>,
}

// LearningWriteGate::plan_amend_correction(
//     &self,
//     amend: &AmendCorrection,
//     committed_spans: &[SpanDebug],
// ) -> Option<(Vec<LearningBatchAction>, AcceptedAmendSummary)>
//
// LearningWriteGate::record_amend_correction(
//     &self,
//     amend: &AmendCorrection,
//     committed_spans: &[SpanDebug],
//     commit_tick: u64,
// ) -> CommitUndoOps
```

`Session` 同时提供 `push_amend_correction`、`pop_last_amend_correction`、`clear_pending_amends` 与 `pending_amends()` 接口，并在最终提交期将 `pinned_patches` 投影物化为 `Vec<AmendCorrection>` 与任何外部排队的 `pending_amends` 一并交由 `LearningWriteGate::plan_amend_correction` 在单次原子 `LearningCommitBatch` 中落盘。

**闭环总原则**：
- **预编辑态严格零写库**：用户无论按了多少次 `Tab`、试错了多少次 `aux1`/`aux2`、最后按 `Esc` 或 `Enter` 放弃，SQLite 与内存学习热缓存写入次数严格为 **`0`**。
- **提交时统一消费、上屏后支持退格回滚**：仅在整句最终确认提交（`Space` / 标点 / 正常态选整句 / 前段上屏消费对应区间）时物化为 `Vec<AmendCorrection>` 交给 `LearningWriteGate::record_amend_correction`，并把返回的 `CommitUndoOps` 合并进既有 `CommitUndoRecord`（[session.rs](../crates/tiger-core/src/session.rs)）。

### 4.2 预编辑态草稿收集、撤回同步与邻字级联 `span_range` 合并

预编辑态绝不以易漂移的 `span_index` 作为主键，而是在 `Session` 中维护以原始键偏移区间为锚点的 `pinned_patches: Vec<PinnedPatch>`：

```rust
#[derive(Debug, Clone)]
struct PinnedPatch {
    /// 主键：被用户直接锚定的原始键区间（单字通常为 2 键，std 下可为 3 键）
    raw_key_range: std::ops::Range<usize>,
    /// 送入 decoder 的锚定约束
    constraint: SpanAuxConstraint,
    /// 首次修正前该主区间的原始 #1 错误文本（跨二次修正保留，用于判断净变更）
    original_rejected_surface: String,
    /// 当前生效的简体偏好文本
    preferred_surface: String,
    /// 若本次补码引发左右邻字一同变化，记录最小连续差异区间及对应原/新多字文本
    cascade_merge: Option<CascadeMergeInfo>,
    /// 修正前原句相对新句的非负分数缺口 (S_rejected - S_preferred).max(0.0)；
    /// 若目标原不在 Stage-1 beam/rerank 池内则为 None
    score_gap: Option<f64>,
    /// 补码触发方式：0 = 空槽/锁格数字选字，1 = aux1，2 = aux2
    aux_len: u8,
}

#[derive(Debug, Clone)]
struct CascadeMergeInfo {
    merged_raw_range: std::ops::Range<usize>,
    original_merged_rejected: String,
    merged_preferred: String,
}
```

**全生命周期同步规则**：

1. **收集与去重覆盖**：
   - 每次钉死补丁时对比「钉死前基线 `#1` spans」与「钉死后锚定重解 `#1` spans」的最小连续差异区间（复用 [session.rs](../crates/tiger-core/src/session.rs) `minimal_diverging_slice` 的区间对齐逻辑）：
     - 若仅单字变化，则 `cascade_merge = None`；
     - 若带动紧邻 1–2 个汉字一并改对（如 `开发账号 -> 开设账号`），记录 `cascade_merge` 覆盖合并后的连续原始键区间 `[lo_key .. hi_key]`（如 4 键）。
   - 若新补丁与已有 `PinnedPatch` 的 `raw_key_range` 重叠，覆盖约束但保留最早的 `original_rejected_surface`；若最终 `preferred_surface == original_rejected_surface`，直接删除该条草稿（净零学习）。
2. **撤回同步弹出**：
   - `Backspace` 撤回刚闭合的第 2 码、`Esc` 撤回刚闭合的整条补丁、句尾连续 `Backspace` 退回跨越 `raw_key_range.end`、或在 `LockedFocus` 下按 `Backspace` 删除对应原始键时，同步从 `pinned_patches` 移除对应项（删除前段原始键时按 §2.4.3 平移或裁剪右侧补丁）。
   - `Esc` 清空预编辑或 `Enter` 原样提交 ASCII 时，直接 `pinned_patches.clear()`，**零写库**。
3. **相邻多处独立补丁的提交期合并**：
   - 若用户在预编辑态先后独立修改了紧邻的两个字（如先修第 4 字 `p1: [8..10]`，再修第 5 字 `p2: [10..12]`），在提交期投影到 `committed_spans` 时若连续相邻（`p1.span_range.end == p2.span_range.start`）且合并后构成 2–6 字纯汉字串，自动合并为一条联合 `AmendCorrection`（`span_range = lo..hi`），让学习系统直接学到完整词级配对负反馈与个人词条草稿。

### 4.3 提交期统一消费、双写互斥、`pending_retype` 协同与 `CommitUndoRecord` 回滚

在 `Session::record_and_commit_candidate`（[session.rs](../crates/tiger-core/src/session.rs)）中执行以下确定性步骤：

1. **单次时钟推进（Single-Tick Invariant）**：仅当 `self.config.enable_user_learning == true` 时，在 `record_and_commit_candidate` 顶部**全句唯一调用一次 `let commit_tick = engine.store.advance_commit_tick();`**；`LearningWriteGate::record_amend_correction` 内部**严禁再次调用 `advance_commit_tick()`**；`enable_user_learning == false` 时不推进时钟且零写库。
2. **投影与最终对账（Commit-Time Reconciliation）**：
   - 收集本次提交覆盖的 `pinned_patches`（全句上屏取全部；前段上屏取 `raw_key_range.end <= consumed_keys`，其余补丁左移保留）。
   - 对每条补丁（优先使用 `cascade_merge.merged_raw_range` 并合并相邻连续纯汉字补丁），在最终 `chosen.spans` 的原始键区间表 `chosen_intervals` 上查找精确对齐的 `span_range = lo..hi`：
     - **失效剔除**：若用户在 `Normal` 态最后通过选其他整句候选覆盖了该区间导致对齐失败，或 `chosen.spans[lo..hi]` 的最终简体文本重新等于 `original_rejected_surface`，则丢弃该条；
     - **虎码 `jx: 你 -> 您` 硬守门**：若 `effective_scheme == InputScheme::Tiger && bare_code == "jx" && preferred_surface == "您"`，直接跳过（同时 `LearningWriteGate::plan_amend_correction` 内部二次兜底拦截）；
     - **无前缀 `bare_code` 精确提取规则**：严格为**不带 `"mohu_zrm:"` 前缀的纯小写 ASCII 裸码**（由 `LearningWriteGate` 按 `amend.scheme` 统一经 `SchemeLearningAdapter` 命名空间化）：
       - `span_range.len() == 1`：取该单字无前缀原始 `raw_code`（2 键或 `std` 下的 3 键）；
       - `span_range.len() >= 2`：调用 `fill_canonical_2code(&chosen.spans[lo..hi], effective_scheme)` 提取每字前 2 码拼接串（如 `"kyjv"`）；
     - **提交期实时解析 `left_cjk`**：从最终定型的 `chosen.spans[..lo]` 向左取紧邻汉字（若 `lo == 0` 则取 `self.trailing_simp_cjk()`），彻底避免多处补丁互相修改邻字导致 `left_cjk` 过时。
3. **与常规 `record_commit` / `minimal_diverging_slice` / `pending_retype` 精确互斥（不双写、不连坐丢学习）**：
   - 将所有成功物化的 `AmendCorrection.span_range` 标记进 `amended_span_mask: Vec<bool>`；
   - 常规 `record_commit` 对每条 `CommitSpanRecord` 跳过 `amended_span_mask[span_idx] == true` 的 span；
   - 常规 `minimal_diverging_slice`（当用户既有 `Tab` 补码修改第 2 字、又在 `Normal` 态选 `#2` 顺带修改第 6 字时）**仅对 `!amended_span_mask[i]` 的未覆盖连续子段独立计算差异区间**，既绝不重复写入第 2 字，也绝不连坐丢弃第 6 字的合法选重纠错！
   - **`pending_retype` 叠加 `Tab` 补码的冲突解决**：当用户上屏带补丁的句子后按 `Backspace` 回滚撤回（自动建立 `pending_retype`），随后重打同码并再次用 `Tab` 补码改为第 3 个字时，若 `pending_retype` 与本次 `AmendCorrection` 命中同一区间，以 `AmendCorrection` 为主写入通路（不重复写正反馈）；仅当被撤回的旧上屏文本与 `AmendCorrection.rejected_surface` 不同时，额外对旧上屏文本补记单次去重配对负反馈并并入同次 `CommitUndoOps`。
4. **挂入 `CommitUndoRecord` 实现上屏后退格零残留回滚**：
   - 对每条 `AmendCorrection` 调用 `LearningWriteGate::record_amend_correction(&amend, &chosen.spans)`，将返回的 `CommitUndoOps` 按单 span 并入 `per_span_undo[slice_idx]`、多 span 级联按 `span_range.end` 对应的 `slice_end` 推入 `scoped_slice_undo`，完整复用既有上屏后 `Backspace` 精确回滚能力。

### 4.4 与 Wave 1 `AmendCorrection` 契约的 7 项对齐核验清单

Wave 1 落地实现已全面对齐以下 7 项跨波次契约不变量（均由 `tiger-core` 单元测试与 `learning-bench` 验证）：

| # | 契约核验项 | 已落地实现约束 |
| :-: | :--- | :--- |
| **1** | **`bare_code` 命名空间与单/多字语义** | 统一命名为 `bare_code`（无 `"mohu_zrm:"` 前缀纯小写 ASCII 裸码）；`span_range.len() == 1` 传单字原始 2/3 键裸码、`>= 2` 传 `fill_canonical_2code` 规范 2 码串；`LearningWriteGate::plan_amend_correction` 统一经 `SchemeLearningAdapter` 命名空间化并二次拦截 `Tiger + "jx" + "您"`。 |
| **2** | **`advance_commit_tick()` 唯一调用权** | `AmendCorrection` 不携带 `commit_tick`；`Session::record_and_commit_candidate` 在单次提交原子批次（`LearningCommitBatch { advance_tick: true, .. }`）中推进唯一逻辑时钟，`LearningWriteGate::record_amend_correction` 恒用 `advance_tick: false`。 |
| **3** | **`left_cjk` 提交期实时解析** | `Session` 严格在提交期由最终定型 `chosen.spans[..lo]`（或 `committed_history` 尾字）解析 `left_cjk`，不在预编辑态缓存。 |
| **4** | **`score_gap` 符号约定与 `regime_tag` 位掩码** | `score_gap` 为非负分差 `(S_rejected - S_preferred).max(0.0)`（池外为 `None`）；`regime_tag` 统一使用 `engine_regime_tag(engine, is_two_code)`（`REGIME_TWO_CODE | REGIME_FIVEGRAM | REGIME_NEURAL | neural_tier`）。 |
| **5** | **与 `record_commit` / `pending_retype` 互斥及 `CommitUndoOps` 完备性** | `Session` 维护 `amended_span_mask`（B10）与正反馈去重（B13），仅对未覆盖子段独立结算常规选重学习；原子批次返回的 `CommitUndoOps` 完整涵盖所有受写表并挂入 `CommitUndoRecord`。 |
| **6** | **`aux_len: u8` 遥测字段** | `AmendCorrection.aux_len` 精确区分 `0 = digit_pick`、`1 = aux1`、`2 = aux2`，直接供给 `learning-bench --persona amend` 统计与分层权控。 |
| **7** | **`pending_retype` 重叠 3-way 去重** | 当撤回重打叠加同区间 `AmendCorrection` 时（B11），`Session` 以 `AmendCorrection` 为主正反馈通路，仅当旧被撤回表面不同于 `amend.rejected_surface` 时补记去重配对负反馈并并入同次 `CommitUndoOps`。 |

---

## 5. 测试与评测验收计划

### 5.1 FSM 全状态矩阵、编译态词典与并发单元测试（`cargo test --release`）

在 `crates/tiger-core` 中新增专项测试集 `amend_fsm_tests` 与 `pool.rs` 并发抢占测试，必须全部通过：

1. **状态迁移全覆盖矩阵**：逐项断言 §2.3 表中全部 6 种状态 × 8 类按键 + 非法字符兜底（`A-Z`、`0`、超界数字、`'`、`` ` ``、`/`、`-`/`=` 翻页不顶屏）与 `page_index = 0` 重置规则。
2. **编译态词典回归（必测 — 防 `core.tigerdict` 零权重线上故障）**：
   - 使用 **`Engine::from_compiled_bytes`** 加载编译后的 `TGRDCT01` v5 `core.tigerdict`，验证 `TigerDict::entry_weight`、`is_active_amend_entry` 与 `Tab + aux1/aux2` 隔空补码命中率与文本加载态完全一致；
   - 专项验证 `MohuZrm` 3/4 码桶中 `weight <= 1 && char_max_w >= 1000` 的罕见多音次读音被正确拦截出全局 active 层，且在 `LockedFocus` 生僻字逃生舱仍可精准补出。
3. **核心交互与边界端到端用例**：
   - 句末单错：`Tab → aux1 → Space` 与 `Tab → aux1 → aux2 → Space`；
   - 一句多错串联：`Tab → s → Tab → r → Space`、无序双补丁、同位二次修正（及改回原字验证净零学习）、前段上屏后剩余补丁平移；
   - 满 2 码自动闭合续打 + `Backspace` / `Esc` 精细回退 + `Tab → Esc` 后 `last_closed_by_aux2` 清零验证；
   - 3 码全码字与双层护栏：Tiger 0 匹配护栏不破坏原句；`MohuZrm` 低合理性碰撞进 `CapsuleAux2Hold` 时 **`#1` 为稳定 `aux1`、`Space`/`→` 安全保住 `aux1`、`2` 可选罕见专名**；
   - 物理通道与原子删除：`LockedFocus` 跨英文段移动、删除含引号/大写/`TailIdent` 的原始键不破坏剩余原子结构与右侧补丁、`raw_len == 4` 拒绝辅码但允许 `1-9` 选重、全句无中文 span 按 `Tab` 不进死态；
   - 词图锚定完整性：锚定区间不被 `ZhPhrase` / `CustomPhrase` / `EngAuto` / `Tail` 跨界覆盖、`fast_preedit` `edge_node_limit` 不误剪受约束边、仅靠该字触发 `two_code_pass` 的句子锚定后不退化回 Pass 1、极端冲突无解时 LIFO 降级不返空候选；
   - 虎码 `jx: 你 -> 您`：显式 `Tab + y`/`yh` 允许当次输出 `您`（豁免 `nin_demotion` 与 `flips_ni_to_nin`），断言 `UserStore` 2 码习惯表写入量为 `0`。
4. **异步竞态、缓存隔离与死锁测试（`AsyncEngineHost`）**：
   - 高速连打 `Tab → aux1 → aux2 → Space` 验证 `aux1` 后台精排被抢占取消、多碰撞 `aux2` 的 `PendingAux2Resolve` 由 `Space` Path A Join 收口拿到神经 `#1` 精度；
   - 验证 `AmendAuxSearch` 绝不污染 `refined_exact_cache`、过期 `poll_refined` 不覆写已闭合 `Normal` 快照、`edge_common_opt`/`two_edge_reused` 变更补丁时无脏边残留、`odd_key_exemptions` 在补码态恒为 `0`；
   - `Normal` 态在后台精排飞行中按 `Tab` 或 `←`，验证 Path A Join 拿到精排后方案 A 疑点与锁格字；
   - `Session::snapshot`、`set_config`（切方案 / 关闭 `enable_smart_amend`）、`reset` 与 `handle_sequence_fast` 生命周期一致性测试。
5. **Web / WASM / CLI 协议与 UTF-16 安全回归**：
   - `tiger-wasm` 端到端测试 `key`、`key_fast`、`batch_keys`（含 `actions` 数组确定性一致性）；
   - 验证 `diff_ranges` 在 `traditional_output = true`、`pangu_spacing = true`、含 CJK Ext B–G 生僻字（4 字节 UTF-8 / 2 UTF-16 units）与前段候选并存时精确无错位；
   - 核验 `cargo check --workspace`、`wasm32-unknown-unknown`（`tiger-wasm`）及 `platform/wind` 路径依赖编译通过；
   - `tiger-cli decode --script` 冒烟验证。

### 5.2 `NOLEARN` 零漂移回归门禁

在关闭学习（`NOLEARN`）且未发送 `Tab`/`Left`/`Right` 的标准盲打场景下，强制验证跨 3-gram 与 5-gram（含/不含 `TGRNN03`）全套基准 **精确 `0.00%` 漂移**：

```bash
# 1. Pure 3-gram baseline (Tiger std & 2code)
TIGER_FIVEGRAM_BIN=/nonexistent cargo run --release --bin sentence-bench -- \
  --no-neural --corpus benchmarks/external/chime_holdout.tsv
TIGER_FIVEGRAM_BIN=/nonexistent cargo run --release --bin sentence-bench -- \
  --no-neural --corpus benchmarks/external/hufu_100.txt

# 2. Compact default TGRLM06-Max + TGRNN03-10L (Tiger std, Tiger 2code, MohuZrm)
TIGER_FIVEGRAM_BIN=data/tiger-fivegram-tgrlm06-max.bin cargo run --release --bin sentence-bench -- \
  --neural data/tiger-qwen3-tgrnn03-10l.tgrnn --corpus benchmarks/external/chime_holdout.tsv
TIGER_FIVEGRAM_BIN=data/tiger-fivegram-tgrlm06-max.bin cargo run --release --bin sentence-bench -- \
  --neural data/tiger-qwen3-tgrnn03-10l.tgrnn --code-mode 2code \
  --corpus benchmarks/external/chime_holdout.tsv
TIGER_FIVEGRAM_BIN=data/tiger-fivegram-tgrlm06-max.bin cargo run --release --bin sentence-bench -- \
  --neural data/tiger-qwen3-tgrnn03-10l.tgrnn --scheme mohu-zrm --fast-seq \
  --corpus benchmarks/external/chime_holdout.tsv

# 3. Latency & cold-start regression guard
cargo run --release --bin ime-bench
```

**验收阈值**：
- 所有基准 Top-1 / Hit@5 / char accuracy 与 Wave 1 合入前基线完全一致（`Δ = 0.00%`）；
- `ime-bench` 普通打字 `key_p50` 与 `AsyncEngineHost` `fast_p99` 退化 `<= 2%`。

### 5.3 补码实时延迟、局部粗筛一致性与分语料准确率验收门禁

| 验收维度 | 指标 | 验收阈值（`TGRLM06-Max + TGRNN03-10L`） |
| :--- | :--- | :--- |
| 方案 A 混淆网络 | 单次计算耗时 | `p99 < 50 us` |
| 方案 B `aux1` Stage-1 局部快筛 | 同步预览耗时 & 召回一致性 | `p50 < 0.15 ms`，`p99 < 0.5 ms`；局部窗口 vs 原型全句 5-gram Top-K `ΔPoolRec <= 0.5pp` |
| 方案 B `aux1` 交互键响应 | `AsyncEngineHost::process_key_fast` | `fast_p99 < 1.0 ms`（后台精排抢占取消 `< 2 ms`） |
| 方案 B `aux2` 交互与后台精排 | 主线程响应 / 后台精排 | 主线程 `fast_p99 < 1.5 ms`；后台精排 `p50 < 1.0 ms`、多碰撞 `p95 <= 100 ms` |
| `Tiger 2code` `chime_holdout` (`aux2`) | 锚定重解端到端修复率 | `1Char@1 >= 99.0%`，`Tgt@1 >= 95.5%`，`Sent@1 >= 81.0%` |
| `Tiger 2code` `wanxiang` (`aux2`) | 锚定重解端到端修复率 | `1Char@1 >= 99.0%`，`Tgt@1 >= 93.5%`，`Sent@1 >= 74.5%` |
| `MohuZrm` `chime_holdout` (`aux2`) | 锚定重解端到端修复率 | `1Char@1 >= 99.0%`，`Tgt@1 >= 95.5%`，`Sent@1 >= 64.0%` |
| `MohuZrm` `wanxiang` (`aux2`) | 锚定重解端到端修复率 | `1Char@1 >= 96.5%`，`Tgt@1 >= 94.5%`，`Sent@1 >= 58.0%` |

### 5.4 接入 Wave 1 `learning-bench` 的 `amend` 画像闭环验收

在 Wave 1 交付的 `learning-bench` 框架中新增 `amend` 用户画像（覆盖 `Tiger 2code` 与 `MohuZrm` 双方案），端到端验证五项指标：

1. **零误写（Zero False Write）**：`Tab → aux1/aux2 → Esc` 与 `Tab → aux1/aux2 → Enter` 场景下，SQLite 写入数严格为 `0` 且 `commit_tick` 不推进。
2. **闭环学习增益（Amend Retention）**：对个人高频专名/偏好用词（含单字补码、邻字级联双字补码、以及同句混合“前段 `Tab` 补码 + 后段 `#2` 选重”用例）执行 1–3 次确认提交，验证二次裸二码直出 Top-1 命中率显著抬升、双通路互不双写也不连坐丢学习，且 `Tiger` / `MohuZrm` 命名空间严格隔离。
3. **提交后撤回零残留（Commit-Undo Parity）**：补码提交后立即按 `Backspace` 删除刚上屏文字，验证 `CommitUndoOps` 100% 精确回滚 `habit` / `bigram` / `entity` / `neg_feedback` / `draft` 全部增量；随后验证重打 + 再次 `Tab` 补码为第 3 字时 `pending_retype` 与 `AmendCorrection` 去重协同无双写。
4. **单次提交时钟不变式**：整句含多处补丁提交时，`commit_tick` 严格只递增 `+1`。
5. **防过拟合与零通用回归（General Safety）**：高频补码测试后重跑通用盲测集与 `jx: 你 > 您` 专项回归，验证通用句准确率无异常漂移且高频单字肌肉记忆零劫持。
