# 用户学习与个性化架构设计及评测方法论

本文档记录 `tiger-mixed-ime` 面向双方案（`InputScheme::Tiger` 虎码二三四码整句 + `InputScheme::MohuZrm` 魔虎·自然码双拼辅助码）的用户学习与个性化演进设计、源码现状审计、13 个开源输入法横向调研参考、分阶段路线图（P0 → P1 → P2），以及配套的在线学习评测与回归测试方法论。

相关架构文档：
- 编码与键位规范：[docs/DESIGN.md](DESIGN.md)
- 端到端解码管线与因果瀑布流：[docs/METHODOLOGY.md](METHODOLOGY.md)
- 五阶 LM 与神经重排训练手册：[docs/TRAINING.md](TRAINING.md)

---

## 1. 设计目标与七条架构硬约束

在挂载 `TGRLM06-Max` 五阶语言模型与 `TGRNN03` BPE 神经重排后，通用中文句子的零选重盲打精度已达到 `98.9%–99.6%`（`std`）与 `93.3%–96.4%`（`2code`）。在这一强基座之上，用户学习层的职责**不是**重新统计高频通用语料，而是解决静态模型永远无法覆盖的三类问题：

1. **长尾个人实体（OOV / 专名）**：人名、项目代号、昵称、二次元/游戏/专业术语（如 `晴跟打`、`奇蛋物语`）。
2. **个人偏好与显式纠偏**：用户在特定编码或语境下反复做出的非 `#1` 选择、退格重打、以及候选栏硬控置顶/拉黑。
3. **跨方案与长周期稳定演进**：在不破坏形码肌肉记忆、不劫持长句语义、不拖慢击键延迟的前提下持续适配。

所有设计与实现必须严守以下 **7 条不可动摇的硬约束（Hard Invariants）**：

1. **纯安全 Rust**：上层核心 crate（`tiger-core` / `tiger-store`）全程保持 `#![forbid(unsafe_code)]`，零平台耦合（含确定性时钟注入，兼容 `wasm32`）。
2. **零被动强化（Zero Passive Reinforcement）**：`#1` 直接空格上屏绝不累加学习权重。只有显式选重、退格重打、句中补码纠偏（`AmendCorrection`）、分步拆拼组词、反事实辅码消歧、或显式置顶/拉黑才能写入学习态；常规上下文连贯性由会话级 96 字滚动 `Cache-LM` 承担，不写入持久化词频。
3. **逻辑时钟衰减（Logical `commit_tick` EMA）**：所有自动学习记录与草稿的衰减/过期一律按逻辑上屏句数 `commit_tick`（默认半衰期 `10_000` ticks）计算，禁止使用墙钟时间（Wall-Clock TTL）作为学习衰减或淘汰条件，避免用户休假后已学词条归零。*(注：仅跨句上下文窗口的“停顿断链 `context_timeout`”使用宿主注入的静默时长，与持久化衰减彻底隔离。)*
4. **统一自然对数概率域与正交融合**：所有学习加分/扣分统一在自然对数域（nats）内运算，隔离在 `BeamHyp.user_score` 中，并在 Stage-2 神经重排凸融合公式中位于 $(1 - \lambda)$ 之外，避免被神经融合稀释或污染 `s1_model_gap`。
5. **严格方案隔离（`Tiger` vs. `mohu_zrm:`）**：两套输入方案共享同一套存储/衰减/撤销/同步/融合内核，但通过命名空间前缀（`scheme_code_key`）严格隔离学习状态，辅以 `SchemeLearningAdapter` 承载结构差异；禁止静默串扰。
6. **原子可逆与永不复活（Atomic Undo & Never Resurrect）**：所有自动学习操作必须绑定 `CommitUndoOps` 并支持在热缓存层按 CAS 无损退格撤销；被显式拉黑（`Hide`）的候选严禁被任何自动学习、草稿晋升、拆拼造词或跨端同步复活。
7. **`NOLEARN` 零漂移与 `PrefixReuse` 严格一致**：`enable_user_learning = false` 时对所有外部盲测基准保持 `0.00%` 漂移；`enable_user_learning = true` 时，逐键增量解码（`PrefixReuse`）与冷启动全量解码（`handle_sequence_fast`）必须保持 bit-exact 一致。随着 Wave 0 彻底移除 `frozen_prefix` 冻结窗机制，开启用户学习后 `PrefixReuse` 仅在真实 `store_revision` 推进边界失效，**不再因冻结前缀推进而失配或触发全量重算**，整句全程保留后文语义与个人实体的协同反向消歧能力。

---

## 2. 历史基线审计（`f0d524f`）：4 个结构性盲区与 1 处同步缺口

> **基线锚定与演进状态**：下表记录的是 **Wave 1（P0）落地前基线提交 `f0d524f`** 的源码审计结果与行号证据（当前主干代码行号已随重构移动）。截至 Wave 3 完成：**B1–B5 已全量修复并纳入 CI 回归红线**——Wave 1 落地 P0-0..P0-5（B1/B2/B3/B5 + B4 三账分离与回退真分），Wave 2 落地智能句中补码（`AmendCorrection`），Wave 3 落地 **P1-3**（SQLite v6 `candidate_overrides` + `.tigersync` v5 墓碑同步 + `Engine`/`AsyncEngineHost`/HTTP/Web Demo/CLI 固顶与隐藏硬控）、**P1-4a**（词图三关卡准入救援 + 免延迟税门控 + `top0_isolated_2char_w` 豁免 + `is_regime_fallback`）、**P1-4b**（BPE 归一化坐标严格续段字符比例 NLL 地板 `BPE_CONT_NLL_FLOOR_PER_CHAR = 3.5` + 右边界守卫 + 确认 `>= 2` 实体 `#2` UNK 豁免）及 **P1-5** 确定性门禁（`learning_p1_gate.rs`）。

| # | 漏洞（基线 `f0d524f`） | 基线源码证据（`@ f0d524f`） | 真实后果 | 当前状态 |
| :---: | :--- | :--- | :--- | :---: |
| **B1** | **纯 CJK 多字 `paired_correction`（`negative_feedback`）是“死写”** | 写端：`crates/tiger-core/src/session.rs:1867`（`@ f0d524f`）写入多字分歧片段（如 `("mohu_zrm:qygfda", "请跟打", "晴跟打")`）；读端：全仓唯一调用点在 `DecodeEnv::habit_delta`（`decoder.rs:527-536` `@ f0d524f`），仅服务单字/EN/`CustomPhrase`；同时 `apply_paired_correction`（`tiger-store/src/lib.rs:946-949` `@ f0d524f`）显式拒绝单字对单字。 | 原实现中 `negative_feedback` 仅对英文/自定义短语生效；所有纯中文 2–6 字成对负反馈写入 SQLite 但解码器从未读取。 | **已修复（P0-1）** |
| **B2** | **多字选重“三重叠加”击穿封顶（单字 `+6.0` / 双字理论叠加最高 `19.9+ nats`）** | 选重一个 2 字全不同词（如 `mabc` 选 `马标` 压过 `码表`）时，`session.rs:1849-1888`（`@ f0d524f`）同时写入 `ctx_habits`（单字封顶 `+6.0`）、`user_bigrams`（`+1.4`）与 `personal_entities`（`+6.5`）；解码期 `eval_phrase_steps`（`decoder.rs:4412-4480` `@ f0d524f`）逐字叠加前两者，再叠加实体加分与 OOV 救援。 | 即使压低 `personal_entities` 内部边封顶，普通 `Zh+Zh` 路径仍带着 `ctx_habits + user_bigrams` 后门，直接劫持长句（如 `编辑码表 → 编辑马标`）。 | **已修复（P0-1）** |
| **B3** | **`draft_phrases` 纯内存易失 + 墙钟过期/淘汰 + 解码期等同永久实体** | `tiger-store/src/store.rs:471-478`（`@ f0d524f`）无 `draft_phrases` 表；`tiger-store/src/lib.rs:28,733`（`@ f0d524f`）使用 `DEFAULT_DRAFT_TTL_SECS = 86_400` 墙钟过期与 `updated_at` 淘汰；`decoder.rs:3114-3133`（`@ f0d524f`）查询结果无 `is_draft` 标记，令 1 次草稿即享满额 OOV 救援。 | 进程重启即丢草稿；违背 `commit_tick` 约束；仅命中 1 次的未确认草稿直接竞争 `#1` 并可能被动晋升。 | **已修复（P0-3）** |
| **B4** | **Stage-2 神经重排与 `user_score` 存在 4 处耦合盲区** | `decoder.rs:5242-5415` 与 `decoder.rs:2085-2136`（`@ f0d524f`）：(1) 已学 `#1` 静态分偏低导致 `s1_model_gap < 0` 强制触发 Stage-2；(2) `top0_isolated_2char_w` 裁剪 `#2` 的带 `user_score` 实体；(3) 缺整句已知词/习惯偏好累计封顶；(4) 回退候选线性插值假分污染选重 `margin_jump_nats`。 | 带来无谓神经延迟、2 字个人实体被门控误杀、多段已知词叠加压死 `TGRNN03-20L`、以及回退候选学习幅度失真。 | **已全量修复（P0-2 + P1-4a/b）** |
| **B5** | **`.tigersync` 单条遗忘与单方案清空缺少删除墓碑** | `tiger-store/src/lib.rs:1110`（`@ f0d524f`）仅有全库级墙钟 `cleared_before_epoch`，而 `forget_habit_for_scheme` / `clear_habits_for_scheme`（`store.rs:288,351` `@ f0d524f`）均无因果墓碑。 | 跨设备同步导入时，本机已显式遗忘的单条词条或已清空的单方案习惯会被旧快照重新复活，且墙钟 `cleared_before_epoch` 易受跨设备时钟偏移影响。 | **已修复（P0-4）** |

---

## 3. 13 个开源输入法横向调研与参考谱系

为避免重复踩坑，我们对 13 个具有代表性的开源输入法（覆盖双拼/形码/Rime 生态、Rust+端侧神经重排新锐、以及中日文经典引擎）的学习模块源码进行了逐一核查（调研基准时间：2026 年）。

### 3.1 全景对照表

| 项目 | 仓库 / 技术栈 | 核心学习路线 | 最值得吸收的亮点 | 真实踩坑 / 需避开的反模式 |
| :--- | :--- | :--- | :--- | :--- |
| **魔虎（原版）** | `fcxxxz/rime-mohu`<br>C++ / Rime + LM | 被动 `user-ngram.snapshot` + `userdb` + 事后三道补丁闸门 | 一线线上事故复盘极具价值：`user_model_gain_cap`、`bos_user_gain_cap`、`learning_context_guard`、区分独立命中与长句内部子边、强调带学习态端到端回归测试 | 被动 3-gram 抬高 `+34 nats` 锁死「味道获得/未到货的」，「费劲」劫持「费尽千辛万苦」，「马标」劫持「编辑码表」，变体行拆分冻结计数 |
| **清风输入法** | `huanfeng/WindInput`<br>Rust / 拼音+码表双引擎 | 持久化草稿层 + 位置减半模型 + 两阶段 Pin/Hide + 跨引擎单向补写 | 持久化草稿（明确否决纯内存草稿）、`is_draft` 仅进 Top-5 露面、双粒度拉黑 + 永不复活已屏蔽词、两阶段 Pin、跨方案 OOV 单向尽力投影、读写/UI/遗忘同口径 Key | 位置减半模型（因丢弃对数概率所致，不适用本仓）、72h 墙钟半衰期、无过滤落屏滑窗造词 |
| **魔然** | `rimeinn/rime-moran`<br>Rime Lua（自然码+辅码） | 去辅码归并 + 击键防抖 + 快捷置顶 | `moran_aux_translator` 辅码变体一律归并到裸 2 码；`enable_word_delay` 用击键停顿区分主动补辅码与肌肉记忆盲敲；零 UI 快捷加词/置顶 | `moran_reorder_filter` 属于 Rime 双翻译器分裂架构的历史包袱 |
| **青简 Qingjian** | `qingjian-team/qingjian`<br>Rust + 端侧神经 | 双层用户词（手动/自动）+ 个人 2/3-gram + 跳过衰减 + 残差神经重排 | **残差神经融合不稀释个人习惯**；**`≥3字/手工OOV` vs `2字` 神经仲裁分治**；**部分删尾退格回溯**；短码跳过不伤全码（`penalize_skipped`）；非对称 `MutedLearner` | 90 天墙钟冷却衰减；被动记录 n-gram 过渡 |
| **水杉 MSIME** | `metasequoiaime/msime`<br>Rust + ONNX | 主库就地改权 + 可重放操作日志 + 个人 2/3-gram + E2E 同步 | 个人上下文绝不压过显式置顶/全局词；跨提交连词累加器**超长毒化整段而非截断**；CRDT 同步维护单调 `reset_floor` 防旧设备复活清空数据；允许低权/0权派生词通过编辑/删除校验 | 主库就地改权 + 16 行阶梯重平衡，脆弱且破坏退格撤销 |
| **虎符 HuFu** | `LeafHW/hufu-ime-rust`<br>Rust（虎码+双拼+Qwen3） | 追加事件日志 + 内存 `UserDict` + Qwen3 异步重排 | **同胞形码血泪教训**：纯形码默认关闭自动调频；固定位选重（`;`/`'`）与标点顶屏绝不学习；不可学习的敏感 `Personal` 隔离表；无上文时喂 `"。"` 兜底 | 无衰减二值置顶、缺少学习撤销机制 |
| **知意 Project-Key** | `KoukeNeko/Project-Key`<br>C++ + ONNX | `PersonalModel` + `UserChoices` + ONNX 上下文重排 | **进词图前的准入救援**（`addRememberedWords`）；**神经重排前保护已确认/神经 OOV 词段**（`protectSettledWords`）；**句首单字右看下一码 `^>next`**；精确→模糊单向投影 | 被动字符三元；满容量时一刀切丢弃 `count=1` |
| **azooKey / Zenzai** | `azooKey/AzooKeyKanaKanjiConverter`<br>Swift + 本地 Transformer | RAM Trie + LOUDS 持久化 + Zenzai 神经评估 | **BPE 多 token 续段免疫**（`userWordContinuations` 专治神经网络打碎罕见专名）；对比度个性化 `log P_p - log P_b`；三态隐私模式（读写/只读/停用） | 整句记忆；128 天墙钟断崖清除；按词全读音粗删 |
| **Retype** | `L-Chris/retype`<br>Rust + 双拼 + 语音 | 单写者 SQLite Broker + Dirichlet 后验 + CRDT | **双时间尺度热层直觉**；保质量组内重加权；**异步神经重排按候选文本追踪光标高亮**；`prior_model_version` 自迁移；Win32 TSF 密码框隐私大坑文档 | 尚缺退格撤回与负反馈；无衰减 G-Counter 易导致换偏好僵化且与退格撤销冲突 |
| **万象拼音** | `amzxyz/rime-wanxiang`<br>Rime Lua | Base/Pro 分治 + 双阶上下文 + `#NUM` 量词 | **5–15s 停顿断链（`context_timeout`）**；**`#NUM` 数字后量词学习**；权重上限防僵化；每上下文扇出上限；**退格 CAS 校验锁防 CRDT 并发误回滚** | 零衰减、墓碑复活、盲换 `#1`/`#2` |
| **小麥注音** | `openvanilla/McBopomofo`<br>C++ / macOS | 内存短期覆写缓存 | **分段语义三档覆写强度**（等长替换 vs 单字合并成词强提权 vs 拆词成单字严禁强提权）；生僻字准入门槛（`score > -8`） | 纯内存 1.5h 墙钟挥发 |
| **是语 Sime** | `Ismantic/Sime`<br>C++ + GRU 重排 | 概率域 max-floor 混合 + `VOCAB sig` | **`max(P_lm, (1-w)P_lm + w P_u)` 自动随基座置信度缩放**；**`VOCAB sig` 词典版本签名自动迁移** | 被动全量学习 |
| **Fcitx5 `libime`** | `fcitx/libime`<br>C++ | 3 池几何多尺度历史 | 80× 热层 + 慢层双尺度衰减直觉，兼顾新术语敏捷生效与长期平滑 | 被动历史统计；删词连坐整句 |

### 3.2 明确拒绝的反模式（Explicitly Out of Scope）

1. **不做被动全量 3-gram 用户模型或被动选词计数**：已有 `TGRLM06` + `TGRNN03` + 96 字会话级 `Cache-LM`，被动计数必然诱发反馈环漂移（魔虎 `+34 nats` 事故）。
2. **不做无过滤落屏文本滑窗自动造词**：在整句 2 码巡航中会产出海量跨词碎片噪声。
3. **不采用位次减半模型、墙钟衰减或无衰减 G-Counter `ln(1+c)`**：本仓全程统一在自然对数域（nats）与逻辑 `commit_tick` 衰减上运行；无衰减 G-Counter 会直接破坏逻辑衰减、退格可逆性与 `<= 2` 步偏好翻转。
4. **不在 `Space` 上屏热路径同步执行多窗口/整句反事实解码**：所有反事实探测必须异步离岸调度，且不得污染交互用的 `FullCachePool`。
5. **不针对贝叶斯误差下界（无语境对称同码 ties）做统计硬扭**：如 `他/她/它`、`的/地/得`、`那/哪`、`你/您`、`武先生/万先生`，留给 3/4 码消歧、候选选重、会话 `Cache-LM` 或显式 Pin 处理。

---

## 4. 双方案架构：`SchemeLearningAdapter`（`Tiger` vs. `MohuZrm`）

### 4.1 两套词表的实测分布差异

直接统计自仓库内 `data/tiger.dict.yaml`、`data/mohu_zrm.dict.yaml`、`data/fast_phrases.tsv` 与 `data/mohu_zrm_fast_phrases.tsv`：

| 统计维度 | `InputScheme::Tiger`（虎码 2/3/4 码整句） | `InputScheme::MohuZrm`（自然码双拼 + 虎码双辅） | 结构影响 |
| :--- | :--- | :--- | :--- |
| **2 码有效重码密度** | 676 显式 2 码，均重 **2.20 字/码**（p50=1, p90=5） | 417 活跃 2 码（不含 `cruise_only_prefix` 罕见读音/生僻字），均重 **21.33 字/码**（p50=16, p90=43, **max=136**；全量 426 桶均重 88.58） | `MohuZrm` 重码密度高 **~10 倍**，OOV 实体与冷门多音字更容易被 `cruise_only_prefix`、槽位或 `edge_node_limit` 截断 |
| **3/4 码的用户语义** | **>85% 汉字的标准主码**（3 码 16,432 / 4 码 58,756，均重 1.5–1.6） | **显式可选辅码**（3 码均重 4.62 / 4 码均重 1.57），敲第 3/4 码属于高置信消歧意图 | 同一条“含 3/4 码记草稿”规则在 `MohuZrm` 是强主动信号，在 `Tiger` 会退化为被动洪水 |
| **内置快词规模** | `data/fast_phrases.tsv`：**2,577** 条 | `data/mohu_zrm_fast_phrases.tsv`：**16,849** 条（**6.5 倍**） | `FastPhrase` 不走自动学习；`MohuZrm` 用户极度依赖候选栏硬控 Pin/Hide 覆盖内置快词 |
| **单字肌肉记忆风险** | 极高（形码 1 简 + 显式 2 简靠固定指法） | 中等（2 码全同音选重多，但 1 码 `Single1` 与 4 组对称字不可乱翻） | `Tiger` 永久禁独立单字调频；`MohuZrm` 仅 P2 允许低上限、2 次确认的受控单字微调 |

### 4.2 结论：统一内核 + `SchemeLearningAdapter` + `LearningWriteGate`

**不拆分成两套学习引擎**（两套方案共用同一套 5-gram + `TGRNN03` 整句概率架构，以及同一套 SQLite WAL / `commit_tick` EMA / `CommitUndoOps` / `.tigersync` 基础设施），但也不能散落满屏 `if scheme == MohuZrm` 硬编码。P0 起先立项两层显式抽象：

1. **`SchemeLearningAdapter`**：封装下表 6 项方案级策略差异；
2. **`LearningWriteGate`**：所有学习写入（选重、退格重打、句中补码纠偏 `AmendCorrection`、草稿入队与晋升、分步组词、异步反事实回填）的**唯一闸门**，集中校验隐私模式（`ReadWrite`/`ReadOnly`/`Disabled`）、`Hide` 永不复活、对称同码守卫、`Tiger` 显式二简守卫与方案特定拦截。

| 策略维度 | `InputScheme::Tiger` | `InputScheme::MohuZrm` |
| :--- | :--- | :--- |
| **1. 主动信号源** | 显式选重、退格重打（同码/补码）、句中补码纠偏（`AmendCorrection`，Wave 2 接入）、独立 OOV 3/4 码草稿、候选栏硬控 | 除左列外，额外开启：**异步辅码反事实草稿** + **跨提交/局部拆拼组词（Split-Commit）** |
| **2. 短码与读音守卫** | 锁 1 简 + 显式 2 简 `dict_rank == 1` + `jx:你 > 您`；退格补码不得用非显式派生字覆盖 `dict_rank == 1` 显式二简的裸 2 码实体 | 锁 1 码 `Single1` + 低频多音字（`reading_prior_ln < -3.0`）；结合击键停顿区分主动补辅码与盲敲 |
| **3. 对称同码守卫** | `你/您` 强硬守卫 + 4 组对称单字禁止永久纠偏 | 全面启用语音对称守卫：`他/她/它`、`的/地/得`、`那/哪`、`你/您` |
| **4. 隐藏（Hide）粒度** | 仅按 `(scheme_code, surface)` 精确隐藏 | 单字按 `(code, surface)`；**多字词额外支持全局屏蔽 `("mohu_zrm:*", surface)`** 且可压过内置 `FastPhrase` |
| **5. 单字调频策略** | 永久禁止独立单字学习（`is_standalone_single_cjk` 保护） | P0/P1 保持关闭；P2 允许受控 2 码单字微调（排除 `Single1` 与 4 组对称字、封顶 `<= 2.5 nats`、2 次确认） |
| **6. 词图准入与救援** | 标准 `(36, 12, 8)` + 确认实体允许命中 `cruise_only_prefix`（除 `jx:您`） | 扩展 `(64, 16, 10)` + 确认实体允许命中 `cruise_only_prefix` + 救援单字豁免 `edge_node_limit` `dict_rank` 截断 |

---

## 5. 目标架构与详细机制设计

```mermaid
flowchart TB
    subgraph S0["1. 信号捕获与策略适配 (session.rs + SchemeLearningAdapter)"]
        SIG1["显式选重 (非#1 / 分段三档强度)"]
        SIG2["退格重打 PendingRetype (含部分删尾 & 补辅码)"]
        SIG3["MohuZrm 拆拼组词 Split-Commit"]
        SIG4["MohuZrm 反事实探测 Probe -> AsyncEngineHost -> deferred_cf_draft"]
        SIG5["候选栏硬控 Pin-at-N / Hide"]
        SIG6["句中补码纠偏 AmendCorrection (Wave 2 预留直通接口)"]
    end

    subgraph S1["2. 统一闸门与分层存储 (LearningWriteGate + tiger-store)"]
        G["LearningWriteGate (隐私三态 / Hide永不复活 / 对称守卫 / 短码守卫)"]
        D["本地持久化 draft_phrases (commit_tick TTL=1500, 扇出≤10, regime_tag, 不同步)"]
        P["personal_entities / code_habits / negative_feedback / candidate_overrides"]
        U["HotCache CAS 原子撤销 (含evicted恢复) & .tigersync 墓碑同步"]
    end

    subgraph S2["3. 词图构图与三账正交融合 (decoder.rs)"]
        ADM["词图救援 (cruise_only/slot_caps/edge_node_limit) + Hide前置拦截"]
        INT["DP层: 尾字门控负反馈(已知词=0/碎片≤-1.8) + 内部边(已知≤1.0/OOV≤5.5)"]
        END["终态层: 三账分离(已知累计≤3.0) + standalone_topup(≤8.5) + 双扣excess"]
    end

    subgraph S3["4. Stage-2 神经协同与交互边界 (neural.rs + pool.rs + 前端壳)"]
        NN1["归一化后坐标 严格续段字符比例NLL地板 (零KV破坏, 词表粒度无关)"]
        NN2["免延迟税门控 + top0_isolated_2char_w豁免 + is_regime_fallback"]
        NN3["可注入时钟 context_timeout + Pin后置落位 + 前端按文本锁高亮"]
    end

    SIG1 & SIG2 & SIG3 & SIG4 & SIG5 & SIG6 --> G
    G --> D --> P
    G --> P
    P <--> U
    D & P --> ADM --> INT --> END --> NN1 --> NN2 --> NN3
```

### 5.1 信号捕获、边界对齐与异步解耦

1. **统一 `PendingRetype` 扩展（补码重打 + 部分删尾回溯）**：
   - **CJK Span 索引对齐**：放宽 `minimal_diverging_slice` 的等长键数限制——只要新旧片段 CJK span 数相等、均为合法 CJK、且逐 span 归约后的裸 2 码一致（如 `qygfda` `请|跟|打` → `qyogfda` `晴|跟|打`），即判定为同码纠偏。
   - **单字分歧自动扩窗**：剥离公共前后缀后若最小分歧缩为单字（如 `请 → 晴`），自动向邻接非虚词 CJK 扩窗成 2–3 字最小词块（如 `晴跟打`，总长 `<= 6` 且首尾非虚词），避免被单字守卫静默丢弃。
   - **部分删尾退格回溯（借鉴青简）**：整句上屏后用户往往只退格删掉最后 1–2 个错字再重打，而非删光全句。记录最近上屏的尾部 span 栈，校验重打输入是否能对齐被删尾部的裸 2 码，精准捕获真实局部纠偏。
   - **守卫**：全部经 `LearningWriteGate` 过滤——对称同码组（`你/您`、`他/她/它`、`的/地/得`、`那/哪`）禁止直接写入永久全局纠偏；`Tiger` 模式下不得用非显式 2 码字覆盖 `dict_rank == 1` 显式二简。
2. **分段语义三档覆写强度（借鉴小麥注音）**：
   - **等长替换**（`码表 → 马标`）：静态词渐进抬升（防单次手滑），OOV 实体按真实分差大步跃升。
   - **单字合并成词**（`晴|跟|打 → 晴跟打`）：强提权，足以压过单字得分之和。
   - **拆词成单字**（`跟打 → 跟|打`）：**严禁强提权**，绝不打碎全局熟词。
3. **`MohuZrm` 拆拼组词缓冲（Split-Commit Buffer）**：
   - 经源码核查，`decoder.rs` 中 `partial_candidates`（[decoder.rs](../crates/tiger-core/src/decoder.rs#L2202-L2236)）仅从当前 `#1`（`unique_hyps[0]`）切前缀；例如打 `qygfda` 且 `#1` 为 `请跟打` 时，局部前段只有 `请`/`请跟`，没有 `晴`。
   - 因此 Split-Commit 明确设计为**跨提交连续组词缓冲** `PendingSplitCompose { spans, keys, had_explicit_override, last_commit_tick }`：同时承接同一 preedit 内的 `is_partial == true` 拆拼 **以及** 连续短词提交（如先打 `qy` 选 `晴` 提交，紧接打 `gfda` 空格 `跟打` 提交）。
   - **硬门控**：合并序列必须满足 `had_explicit_override == true`（至少有一段发生了显式非 `#1` 选重或补码，严守零被动强化）、总长 `2..=6` 纯 CJK、首尾非虚词、未压过强高频字典词；遇标点、Esc、光标移动或空闲超时立即清空；超长时**整段毒化丢弃而非截断学习**（借鉴水杉）。*(若未来希望支持同一 preedit 内对首 2 码直接选非 `#1` 单字前缀，需先在 `decoder.rs` 扩展局部候选生成作为显式前置项。)*
4. **`MohuZrm` 反事实辅码草稿：纯探测 + 异步安全回填（解耦 `Session` 与 `AsyncEngineHost`）**：
   - **分层解耦（确保单测 / WASM / `learning-bench` 均可测）**：
     - `Session` 在提交含 3/4 码句段时产出值对象 `PendingCounterfactualProbe { commit_epoch, clear_rev, commit_tick, left_ctx, committed_spans, ... }`；
     - `Engine::eval_counterfactual_probe(&probe, cancel_token)` 为**纯只读计算**（不写库）：对整句只跑 **1 次**裸 2 码反事实解码，若裸 2 码本来就出相同结果则放弃（辅码冗余，零写入）；若分歧点落在含辅码位置，按非虚词边界扩成 2–4 字最小词块，用 `eval_phrase_steps(boost=0)` 算出 `target` 的纯 Stage-1 分，再将 **`[top1, target]` 仅 2 条候选**送入 Stage-2 神经模型算出精确融合分差（`< 2 ms`），返回 `Option<CounterfactualDraftDecision>`。
   - **杜绝幽灵草稿与缓存雪崩（并发安全协议）**：
     - 后台 `AsyncEngineHost` worker 将反事实探测置于**严格低于交互预编辑的优先级**，任何新按键立刻以 `NeuralCancelToken` 抢占中止；且反事实探测使用**独立轻量临时 `NeuralScratch`**（**绝不借用 `FullCachePool`、绝不持 `full_slot`**，不污染暖好的 `NeuralKvTrie` 与 `PrefixBeamState`）。
     - 每会话维护单调 `commit_epoch: AtomicU64`（在任意 commit、删除已上屏字的 `Backspace`、`reset`、`destroy` 时递增）；`UserStore` 维护 `clear_rev: AtomicU64`（在 `clear`/`forget`/`import_sync` 时递增）。
     - 后台算完后按锁序 `entry.session -> store.write_order` 检查：若 `commit_epoch` 或 `clear_rev` 已变，**静默丢弃**（彻底杜绝“刚按退格却被后台写回幽灵草稿”）；若用户正在输入下一句（`!session.atoms.is_empty()`），**暂存在 `session.deferred_cf_draft` 中，推迟到空闲边界或下一句提交前再落库并挂入 `CommitUndoOps`**——100% 避免在打下一句中途 bump `store_revision` 触发 `PrefixReuse` 与 Stage-2 结果雪崩！
5. **显式句中补码纠偏预留接口（`AmendCorrection` + `LearningWriteGate`，面向 Wave 2 智能补码闭环）**：
   - 为解耦 Wave 2 的具体补码交互形态（无论是隔空补码、句中定位补码还是混淆网络局部选重），P0-0 在 `tiger-core` 中直接定义并暴露 UI 无关的 `AmendCorrection` 事件与 `LearningWriteGate::record_amend_correction` 统一写入契约：
     ```rust
     /// 与具体补码 UI 解耦的显式句中纠偏事件。
     /// 仅在整句最终确认提交（Space / 标点顶屏 / 候选确认）时消费；Esc 取消预编辑时直接丢弃。
     #[derive(Debug, Clone, PartialEq)]
     pub struct AmendCorrection {
         pub scheme: InputScheme,
         /// 始终传入不带 `"mohu_zrm:"` 前缀的纯小写 ASCII 裸码，由 `LearningWriteGate` 按 `scheme` 统一加命名空间（严防双前缀）：
         /// - `span_range.len() == 1`：承载该单字原始裸码（2 键或 `std` 下 3 键），由 Gate 按 `committed_spans` 自动扩窗再归约；
         /// - `span_range.len() >= 2`（邻字级联或相邻多补丁合并）：承载规范 2 码拼接串（如 `qygfda`）。
         pub bare_code: String,
         /// 补码前基线候选对应片段的规范简体文本（如 `请跟打`）
         pub rejected_surface: String,
         /// 补码确认后的目标规范简体文本（如 `晴跟打`）
         pub preferred_surface: String,
         /// 纠偏片段在已提交 `chosen.spans` 中的 `[start, end)` span 范围（用于绑定撤销点与 span 级互斥去重）
         pub span_range: std::ops::Range<usize>,
         /// 非负真实分差 `(S_rejected - S_preferred).max(0.0)`；`None` 表示目标原在候选池外
         pub score_gap: Option<f64>,
         /// 产生 `score_gap` 时的共享强类型体制位掩码（`REGIME_TWO_CODE | REGIME_FIVEGRAM | REGIME_NEURAL | neural_tier`，与 `draft_phrases` 共用）
         pub regime_tag: u8,
         /// 补码位数标记：`0 = digit_pick`、`1 = aux1`、`2 = aux2`（支撑 `learning-bench` `amend` 画像细粒度统计）
         pub aux_len: u8,
         /// 纠偏片段左侧紧邻的简体汉字；严格在整句最终提交时基于 `committed_spans[..span_range.start]`（或 `committed_history` 尾字）解析，不在预编辑中途快照
         pub left_cjk: Option<char>,
     }
     ```
   - **调用契约与防重闭环**：
     - **唯一逻辑时钟推进权**：`Session::record_and_commit_candidate` 在 `enable_user_learning == true` 时通过单次原子 `UserStore::apply_learning_commit_batch_detailed(&LearningCommitBatch { advance_tick: true, .. })` 全句**唯一推进一次逻辑 `commit_tick`**（单锁、单 tick、单时间戳、单 SQLite 事务）；`LearningWriteGate::record_amend_correction(&self, amend: &AmendCorrection, committed_spans: &[SpanDebug], commit_tick: u64) -> CommitUndoOps` 显式接收 `commit_tick`，内部**绝不再推进时钟**。
     - **直通写入、零异步反事实开销**：`AmendCorrection` 天然携带原/新词与当前体制真实 `score_gap`，上屏提交时直接同步落盘，无需走 P1-1 的后台反事实解码；
     - **同源守卫与单字自动扩窗**：过闸统一执行隐私静音、`Hide` 永不复活、对称同码守卫、`Tiger` 显式二简保护以及 **`Tiger + "jx" + "您"` 永不写入防御拦截**；若用户仅补码修正了句中单字（如 `请 → 晴`），复用 `PendingRetype` 同源的 `expand_single_char_diverging_window` 按 `committed_spans` 自动扩为 2–3 字非虚词词块（`len <= 6`）再归约裸 2 码；
     - **防三重叠加与已知强词保护**：真 OOV 实体直接写入 `personal_entities`（按 `(score_gap + 0.65).clamp(1.0, 5.5)` 或回退 `2.2`）+ 词级纯负向 `negative_feedback`，**绝不重复写入内部 `ctx_habits`/`user_bigrams`**；静态已知词遵循 P0-1/P0-2 已知词内部封顶与“已知强词 DP 扣 `0.0`、仅独立终态扣分”规则；
     - **span 级互斥、原子撤销与 `PendingRetype` 重叠去重**：`record_amend_correction` 返回覆盖全部受写表（`habit`/`bigram`/`entity`/`neg_feedback`/`draft`）的完整 `CommitUndoOps`，由 `Session` 挂入 `scoped_slice_undo[span_range.end]`，支持退格（含部分删尾）按 `HotCache` CAS 原子撤回；`Session` 按 `amended_span_mask` 仅跳过已覆盖 span，未覆盖子段仍独立结算常规 `record_commit`；当发生“提交 → 退格 → 重打并再次补码成第 3 词”时，以 `AmendCorrection` 为主写入通路，仅当旧上屏词 ≠ `AmendCorrection.rejected_surface` 时补记单次去重负反馈并并入同次 `CommitUndoOps`。支持单句多次补码（`&[AmendCorrection]` 批量消费）。
6. **特种上下文信号（P2）**：
   - **`#NUM` 虚拟量词上文（借鉴万象）**：紧跟数字后的 1 字量词选重（`个/条/张/次/元/件`）记入 `#NUM` 虚拟上文，不污染普通单字。
   - **句首单字右看下一码（借鉴知意 `^>next_code`）**：句首无左上下文时，对选重单字建立 `"^>" + next_2code` 右向语境 key。
   - **虎符铁律**：固定位选重快捷键与标点自动顶屏绝不触发自动调频。

### 5.2 分层存储、草稿晋升与双衰减时间动力学

1. **持久化 `draft_phrases` 表：严格本地化、逻辑时钟与跨工况隔离（修复 B3）**：
   - 在 SQLite 新增 `draft_phrases(raw_code TEXT, surface TEXT, hits INTEGER, pending_jump REAL, regime_tag INTEGER, last_tick INTEGER, updated_at INTEGER, PRIMARY KEY (raw_code, surface))`，入队即异步刷盘，重启零丢失。
   - **严格本地化，不进 `.tigersync`**：避免跨设备 `commit_tick` 不可比及未确认手滑污染全设备；同时在 `ClearHabits`、`ClearSchemeHabits`、`ForgetHabit`、`SyncSnapshotPersist`（收到已晋升同名实体或清理事件）中同步清理 SQLite `draft_phrases` 表。
   - **彻底清除墙钟依赖**：废除 `DEFAULT_DRAFT_TTL_SECS = 86_400`，改用 `DRAFT_TTL_TICKS = 1_500`；`prune_draft_phrases` 淘汰排序键同步改为 `(hits, last_tick)`（移除旧墙钟 `updated_at` 排序）。
   - **无损退格与每上下文扇出上限（`10`）**：同一 `(scheme_code, context_prev)` 或草稿前缀下最多保留 `10` 条活跃记录；`SqliteBatchMutations` 增加 `drafts` 变更队列，`RevertDraftOp` 增加 `evicted: Vec<(String, String, DraftPhraseSlot)>` 以保证触发淘汰后退格撤销仍 100% 恢复原状。
   - **`is_draft` 零侵入后置浮现（借鉴清风）**：`lookup_personal_and_draft_entities` 显式返回 `is_draft: bool`。未确认 1-hit 草稿（`is_draft == true`）**绝不注入 DP 词图、绝不进入 Stage-2 神经重排输入、禁用 `internal_oov_rescue` 与 `oov_exemption`**，仅在 Stage-2 完成后通过独立后置展示钩子（`collect_standalone_draft_hyps`）按严格 `< #1` 的单调插值分浮现进 Top-5 露面（绝不抢占高频强词 `#1`，亦不污染 `margin_jump_nats`），直到第 2 次显式确认（`hits >= 2`，且通过对称守卫）才晋升永久 `personal_entities`。
   - **`regime_tag` 跨模型量纲隔离**：记录写入 `pending_jump` 时的引擎体制（`has_fivegram | has_neural | neural_tier`）；第 2 次确认晋升时优先使用本次 `incoming_jump`，若历史草稿来自不同体制（如 3-gram 切 5-gram），历史 `pending_jump` 一律降级封顶至 `<= 2.2 nats`（或回退到 `STANDARD_ENTITY_DELTA_NATS = 1.80`）。
2. **双逻辑时钟衰减 EMA 与即时竞品反转（P2，替代无衰减 G-Counter）**：
   - 为同时满足“新术语 1 次敏捷响应”、“长期逻辑时钟衰减”、“CRDT 无冲突合并（`crdt_join_nonneg`）”与“偏好翻转 `<= 2` 步”，采用**双衰减 EMA**：
     $$w(t) = \min\!\big(W_{\text{slow\_cap}},\; w_{\text{slow}}\cdot 2^{-\Delta t / 10000}\big) + \min\!\big(W_{\text{fast\_cap}},\; w_{\text{fast}}\cdot 2^{-\Delta t / 128}\big)$$
     其中慢层自然封顶在 $W_{\text{slow\_cap}} \le 2.5$（天然饱和防僵化，无需在零被动体系下猜测是否 `#1`），快层 $W_{\text{fast\_cap}} \le 3.5$ 负责当前文档内快速升温与迅速回落。
   - **竞品显式切换即时削快层**：当用户显式选 `B` 压过同码已学词 `A` 时，除抬升 `B` 外，直接将 `A` 的 `w_fast` 清零且 `w_slow *= 0.5`（并在 `CommitUndoOps` 完整保存 `A` 的 `(prev_w_slow, prev_w_fast, prev_last_tick)` 供退格还原）。无论 `A` 历史上被选过 5 次还是 500 次，`A` 最多残留 `1.25 nats`，`B` 在 `1–2` 步内必能翻回 `#1`。
3. **统一 Key 与词典版本自迁移**：
   - 抽离统一的 `CanonicalStoreKey { scheme: InputScheme, raw_code: String }` 贯穿读写、遗忘、CLI 与 UI 展示，不再向用户暴露裸 `mohu_zrm:` 字符串（借鉴清风）。
   - 在 SQLite `store_meta` 记录 `dict_sig` / `prior_version`（借鉴是语 / Retype），核心词典升级改码后自动重验并清理失效编码映射。

### 5.3 解码融合、三账分离与词图救援（修复 B1、B2、B3）

1. **打破三重叠加（修复 B2）**：
   - 凡被归入 `personal_entities` 的多字分歧片段，**禁止再对其内部单字重复写入 `ctx_habits` 和 `user_bigrams`**（仅保留分歧片段左边界的跨词 `prev_char` 或纯单字分歧场景）。
   - 同时保留“短码跳过衰减不伤全码”（借鉴青简）：在 2 码下被显式跳过/否决的词，仅衰减其 2 码键权重，不波及 4 码或全局记录。
2. **多字 `paired_correction` 负反馈：纯负向接口 + DP 尾字门控回溯 + 已知强词隔离（修复 B1）**：
   - **禁止正向双计**：为多字 CJK 链拆出**纯负向接口** `paired_rejection_penalty_only`（绝不给 `preferred_surface` 再加 `+1.15 * ln(1+pref_w)`，正向完全归口 `personal_entities`；仅 EN / `CustomPhrase` 单 span 保留双向 `paired_correction_delta`）。
   - **DP 途中尾字门控回溯（防 `Zh+Zh` 绕过 & 防 Beam 提前挤出）**：`ZhPhrase` 与 `Zh + Zh` 共享相同 `path_hash`，不能依赖负权 `ZhPhrase` 边。改为在 `UserStore` 维护极小的 `reject_tail_chars` 集合（活跃多字 `rejected_surface` 的末字）；`extend_node` 在 `Zh` / `ZhCompound2` / `ZhPhrase` 每步产出字符 `ch` 时，仅当 `reject_tail_chars.contains(ch)` 才沿 `arena[prev_node]` 回溯 `1..=5` 步匹配 `(raw_code, surface)`——未命中时 0 ns 快路径，且对所有边类型一视同仁、只依赖前缀状态 100% 兼容 `PrefixReuse`。
   - **已知强词 vs. 非词碎片分域扣分（堵死负反馈劫持后门）**：
     - 被否决方为非已知词（`!lm.is_partitionable_known_phrase`，如 `请跟打`）：DP 内部允许温和扣分（封顶 `-1.8 nats`）；
     - 被否决方为词典已知强词（如 `码表`、`费尽`）：**DP 内部扣分为 `0.0`**，仅在终态独立输入（整句总键长等于 `div_raw` 且唯一匹配该词块）时施加完整定向负反馈，彻底防止 `马标` 通过给 `码表` 扣 `-3.5 nats` 侧面劫持长句 `编辑码表`。
3. **三账分离与终态 `standalone_topup`（零 `PrefixReuse` 污染、不伤多专名长句）**：
   - `user_score` 内部物理含义严格分清**三本账**，绝不混为一谈做一刀切扁平封顶：
     1. **OOV 惩罚中和账**（`oov_exemption + internal_oov_rescue + entity_iso_exemption`）：仅用于将 5-gram 对 OOV 汉字的断崖负分抹平回 `-2.0` 普通词基线，自身已有逐字上限，**不占用偏好预算**（仍记在 `user_score` 中保护 `s1_model_gap`）；
     2. **`Cache-LM` 独立账**：保持自有 `<= 2.00 nats` 封顶，不与个人实体争预算；
     3. **持久化偏好账**（在 `run_beam_dp` 终态按路径重算，**不扩大 80B `ArenaNode`**，不破坏 DP 最优子结构与 `PrefixReuse`）：
        - **静态已知词 / `ctx_habits` / `user_bigrams`**：上下文习惯与双字 bigram DP 单边封顶 `<= 1.0 nats`，**整句累计偏好封顶 `<= 3.0 nats`**；静态已知词个人实体在长句 DP 内部上下文无关加分为 `0.0`（完全交由静态词图与左语境习惯裁决，从根源消除已知词劫持长句），仅在独立输入时由终态 `standalone_topup` 抬升至 `#1`；
        - **已确认真 OOV 实体**：2 字真 OOV 实体 DP 单边封顶 `<= 1.0 nats`、3–6 字真 OOV 实体 DP 单边封顶 `<= 5.5 nats`，均**不计入 3.0 nats 已知词偏好账**（避免双专名长句互相截断或挤占普通习惯预算）；
        - **未确认草稿（`is_draft`）**：不进入 DP 词图与 Stage-2 输入，仅在 Stage-2 后按严格 `< #1` 展示浮现于 Top-5；
        - **终态独立补足**：仅在 `run_beam_dp` 终态结算满足 `chain_buf.len() == 1` 且唯一边为已确认 `personal_entity` 时，补加 $\text{standalone\_topup} = \max(0, W_{\text{standalone}} - W_{\text{internal}})$（上限 $W_{\text{standalone}} \le 8.5$ nats）。
   - **终态双扣不变量**：任何终态偏好封顶裁掉的 `excess`，必须**同时**从 `adj_score` 与 `user_score` 减去，确保 Stage-2 复原的 $S_{\text{chan}} + S_{\text{seg}} = (\text{score} - \text{user\_score}) - \text{pure\_lm1\_score}$ 绝不偷渡截断余量。
4. **词图全链路准入救援（打通三道关卡，借鉴知意）**：
   - **关卡 1（`cruise_only_prefix`）**：对已确认个人实体（`!is_draft`），`align_personal_entity_steps` 显式允许命中 `cruise_only_prefix`（解决 `MohuZrm` 低频多音字/生僻字与 `Tiger` 3501–7500 字内嵌长句对齐失败，仍严格拒绝 `jx:您`）；
   - **关卡 2（`slot_caps`）**：`populate_dual_edges` 执行单码桶截断（`Tiger 36` / `MohuZrm 64`）前，显式注入已确认的个人单字/实体首字；
   - **关卡 3（`edge_node_limit`）**：为救援进入词图的高习惯单字豁免 `dict_rank` 限流（避免 `fast_preedit` 的 `dict_rank > 12` 丢弃和全量模式的 `dict_rank > 48` 限流将其二次掐死）。

### 5.4 与 Stage-2 神经重排（`TGRNN03`）及异步前端的协同（修复 B4）

1. **专治 BPE 神经重排碾压生僻专名：归一化坐标 + 严格续段字符比例 NLL 地板（零 KV 破坏、词表粒度无关）**：
   - **绝不修改 BPE 分词与 `forward_prefix_tree`**（完整保留公共前缀节点共享、`NeuralKvTrie` 跨键位缓存与规范子词分布）。
   - 加载 `TGRNN03` / `TGRNN02` vocab 时顺手缓存 `tok_byte_lens: Vec<u16>`（零额外 IO）。
   - 在前向与 `Exact-Z` 完成后的打分累加循环（[neural.rs](../crates/tiger-core/src/neural.rs#L5570-L5601)）中：
     - 基于 `normalize_bpe_text` **归一化后的字节坐标**（避免 Pangu 空格被删导致的偏移错位）定位已确认纯 CJK 真 OOV 实体（`confirmations >= 2 && !is_known_phrase`）或显式 `Pin` 词段的区间 `[e_start, e_end)`，记首字结束位置 `e_cont_start = e_start + first_char.len_utf8()`；
     - 仅对**严格落于续段内**（`tok_b0 >= e_cont_start && tok_b1 <= e_end`）的 token 累加真实对数概率和 `sum_lp` 与覆盖字符数 `cont_chars`，施加**按字符数守恒的总地板** `max(sum_lp, -FLOOR_PER_CHAR * cont_chars)`（如 `FLOOR_PER_CHAR = 3.2..3.8`，使 `10L` 24K 词表与 `20L` 32K 词表粒度完全无关）；
     - **严禁**对跨右边界 token（`tok_b1 > e_end`）施加地板，绝不顺带豁免后文普通错字；
     - **神经 OOV 守卫协调**：保留青简“2 字普通词留给神经仲裁、`≥3` 字 OOV 实体/显式 Pin 稳压神经”原则；当已确认（`confirmations >= 2`）实体排在 `#2` 且含神经词表外汉字（`contains_unk_cjk`）时，豁免 [decoder.rs](../crates/tiger-core/src/decoder.rs#L5350-L5355) 的直接丢弃，同时保留对称 UNK 保护。
2. **修复 B4 其余 3 处耦合盲区**：
   - **免延迟税门控**：当 `#1` 是整段确认个人实体、总分领先 `#2` 超过 `4.0` nats、且竞争候选中无其他高 `user_score` 项时，直接跳过 Stage-2 神经重排（`NOLEARN` 下 `user_score == 0`，永不触发，零漂移）。
   - **`top0_isolated_2char_w` 豁免**：带 `user_score > 0` 的 `#2` 个人实体/草稿豁免该孤立双字高凝聚词裁剪，正常进入神经重排。
   - **`mohu_pass1_fallbacks` 跨体制隔离**：Pass-1 单字 `Primary4` 与 Pass-2 `2+2` + Stage-2 分数不在同一量纲，不可直接相减。显示分保持单调后置插入，为其增加 `is_regime_fallback: bool` 标记；用户选重此类回退候选时 `session.rs` 使用固定保守步长（`2.2 nats`），不污染 `margin_jump_nats`。
3. **上下文停顿断链与前端高亮追踪**：
   - **可注入时钟的停顿断链（`context_timeout`，借鉴万象）**：距上次提交空闲超过 `5–15s`（默认 `10s`）自动清空跨句 `committed_history` / `Cache-LM`。**禁止在 `Session` 内直接调用 `Instant::now()`**，必须通过宿主注入接口（如 `Session::notify_idle_elapsed_ms(ms)`）驱动，保持单测、`learning-bench` 与 `wasm32` 100% 确定性。
   - **异步精排按文本锁定高亮（借鉴 Retype）**：`tiger-core` 保证 `SessionSnapshot` 稳定返回递增 `revision` 与唯一候选 `text`；各平台前端壳（`platform/wind/*` 与 Web UI）在收到异步精排推送且用户已移动光标至非 `#1` 时，按候选 `text` 重新定位高亮索引，防止候选条跳变误选。

### 5.5 候选栏硬控、热缓存 CAS 撤销、墓碑同步与隐私安全

1. **候选栏硬控层（Pin-at-N + 分域 Hide）**：
   - SQLite schema v6 新增 `candidate_overrides(scheme_code TEXT, surface TEXT, op_kind INTEGER, pin_slot INTEGER, updated_at INTEGER, write_gen INTEGER, PRIMARY KEY (scheme_code, surface))`（`op_kind`: `0 = Tombstone`、`1 = Pin (1..=20)`、`2 = Hide`），接入 `.tigersync` v5 LWW CRDT 同步（含删除墓碑，完全向后兼容 v1–v4）。对外统一暴露于 `Engine` / `AsyncEngineHost`（`pin_candidate_at` / `unpin_candidate` / `hide_candidate` / `unhide_candidate` / `list_candidate_overrides`）、HTTP（`GET /api/overrides`、`POST /api/overrides/{pin,unpin,hide,unhide}`）、Web Demo 与 `tiger-cli overrides`，并在入口统一通过 `filter::traditional_to_simplified` 归约为 OpenCC 简繁转换之前的**规范简体** Key，保证 `traditional_output = true` 下同样生效。
   - **Hide 双点拦截（防止污染 Stage-2 门控与候选池）**：
     - *(a) 构图/精排前拦截*：禁止为 `Hide` 词生成实体/草稿边，并在 DP / Stage-2 之前对命中单码或 `mohu_zrm:*` 全局屏蔽的词施加软屏蔽/剪除（确保被拉黑的 `#1` 不会占据 Stage-2 Top-K 名额，也不会污染 `s1_model_gap` 或 `top0_isolated_2char_w`）；
     - *(b) 后置拦截*：在 `apply_fast_phrases` 之后、转繁体之前再次过滤，覆盖内置 `FastPhrase` 与长句内子词命中。
   - **Pin-at-N 落位规则**：优先级 `Pin > FastPhrase > Learned > Static`，在 `apply_fast_phrases` 之后、转繁体之前采用两阶段摘出+回插保证多 Pin 互不挤位；若被 Pin 目标被 beam/slot-cap 剪掉，按编码对齐合成带合法 `SpanDebug` 的 `CandidateView` 再落位（随着 `frozen_prefix` 移除，Pin 替换 `#1` 无需额外清理冻结状态）。
   - **Hide 永不复活铁律**：全部经 `LearningWriteGate` 强制拦截；仅显式 Pin 或手动加词可主动解除 `Hide`；严禁对单字写 `*` 全局屏蔽。
2. **热缓存 CAS 撤销锁与 `.tigersync` 墓碑补齐（修复 B5）**：
   - 本仓以内存 `HotCache` 为权威读写状态、SQLite 为异步单写线程，因此 CAS 必须在 `HotCache::apply_revert_commit`（持有 `write_order` + `cache.write()`）内执行：`Revert*Op` 补齐 `expected_weight`、`expected_last_tick`、`prev_last_tick` 字段，防后台同步改写同一行后被退格误回滚，并精确恢复降权前的时间戳。
   - 在现有全库级 `cleared_before_epoch` 基础上，为 `.tigersync` 补齐单条 `forget_habit_for_scheme` 与单方案 `clear_habits_for_scheme` 的逻辑删除墓碑（带单调 `reset_floor`），彻底防止跨端同步复活已遗忘/清空词条。
3. **跨方案确认实体单向投影（P2，借鉴清风）**：
   - 真 OOV 个人实体达到 `confirmations >= 2` 且引擎挂载了另一方案字典时，用对侧 2 码编码器尽力反算对侧 `scheme_code_key`，以温和初值（`2.5 nats`）补写一份到对侧命名空间；跳过已有词与被对侧 `Hide` 的词，此后各自独立衰减/删除、编码失败静默跳过。
4. **隐私三态、不可学习隔离表与平台壳红线（借鉴青简 + azooKey + 虎符 + Retype）**：
   - **三态隐私开关**：`ReadWrite`（默认）/ `ReadOnly`（静音模式，借鉴青简 `MutedLearner`：吞掉自动写与自动撤回，但放行显式忘词与拉黑）/ `Disabled`（停用学习与个性召回）。
   - **不可学习 `Personal` 隔离表（借鉴虎符）**：邮箱、手机号、地址、常用密钥模板走独立非学习快捷短语表，永不进入统计学习或同步日志。
   - **Windows TSF 外壳红线（借鉴 Retype）**：切忌把 `TS_SS_NOHIDDENTEXT` 当作密码框标志，必须查 `InputScope`（`IS_PASSWORD` / `IS_PRIVATE`）并 fail-closed 静音，且在宿主文档写入确认成功后再提交学习记录。

---

## 6. 分阶段演进路线图（P0 → P1 → P2）

| 阶段 | 任务项 | 核心改动范围 | 硬护栏与验收标准 |
| :--- | :--- | :--- | :--- |
| **P0-0** | 抽象 `SchemeLearningAdapter` 与统一 `LearningWriteGate`（含预留给 Wave 2 的 `AmendCorrection` 与 `record_amend_correction` 契约） | `crates/tiger-core/src/`, `crates/tiger-store/src/` | 消除散落分支；所有写入路径统一过闸门（对称守卫、`Tiger` 显式二简守卫、未来 `Hide`/隐私钩子）；`AmendCorrection` 直通写入与 `CommitUndoOps` 撤回由单测锁定契约 |
| **P0-1 + P0-2** | 拆三重叠加 + 纯负向多字 `paired_correction`（`reject_tail_chars` 尾字回溯 + 已知强词 DP 扣 `0.0`）+ 三账分离（已知累计 `<= 3.0` / OOV 单实体 `<= 5.5`）+ 终态 `standalone_topup` 双扣 `excess` | `session.rs`, `decoder.rs`, `tiger-store/src/lib.rs` | `请跟打→晴跟打` 负反馈生效且 `Zh+Zh` 无法绕过；学完 `费劲`/`马标` 后长句 `费尽千辛万苦`/`编辑码表` **0 劫持**；双专名长句不互相绞杀；`PrefixReuse` 逐键 vs 全量 0 分歧 |
| **P0-3** | 本地持久化 `draft_phrases`（不进 `.tigersync`）+ `commit_tick` TTL (`1,500`) + `(hits, last_tick)` 淘汰 + `regime_tag` + `is_draft` 降权 + 扇出上限 (`10`) 与无损 `evicted` 撤回 | `store.rs`, `tiger-store/src/lib.rs`, `decoder.rs` | 冷重启草稿 100% 保留；1 次草稿仅进 Top-5、不拿 OOV 救援、不抢强词 `#1`；扇出淘汰后退格 100% 还原 |
| **P0-4** | `PendingRetype` span 对齐 + 单字扩窗 + 部分删尾回溯 + `HotCache` CAS 撤回锁 + `.tigersync` 单条/单方案删除墓碑 | `session.rs`, `tiger-store/src/lib.rs`, `store.rs` | `qygfda → qyogfda` 退格补码稳定生效；部分删尾可触发；`他/她/它`、`你/您` 0 误晋升；CAS 防同步误回滚、遗忘词同步 0 复活 |
| **P0-5** | 落地 **Tier-1 确定性状态机回归矩阵（CI 红线）** + **`learning-bench` MVP v0**（复用 `bench_common`，支持 `select`/`aux` 画像并预留 `amend` 枚举位，配对 $(n_{10}, n_{01})$、8 桶 Learning Waterfall 与锁定验收流 `eval_accept_v3.tsv` / `role=eval_locked`） | `crates/tiger-core/src/bin/bench_common/`, `learning-bench.rs`, `benchmarks/learning/` | 全量覆盖 B1–B5、`AmendCorrection` 契约与历史事故剧本；全量 `NOLEARN` 基准 **0.00% 漂移**；P0 起所有后续改动均有开发流 + 锁定验收流双重量化对比 |
| **P1-1** | `MohuZrm` 反事实辅码草稿：`PendingCounterfactualProbe` + 只读 `eval_counterfactual_probe`（`[top1, target]` 双候选 Stage-2）+ `AsyncEngineHost` 低优先级独立 scratch + `commit_epoch`/`clear_rev` + `deferred_cf_draft` | `session.rs`, `decoder.rs`, `pool.rs` | `Space` 提交 `p99` 增幅 `~0 ms`；快速 `Backspace` 0 幽灵草稿；下一句无 `store_revision` 缓存雪崩；`qyogfda` 连打 2 次后裸码稳出 `晴跟打` |
| **P1-2** | `MohuZrm` 跨提交/局部拆拼组词缓冲（Split-Commit）+ 超长整段毒化 | `session.rs`, `tiger-store` | `qy` 选 `晴` + `gfda` 空格 `跟打` 两次后裸 `qygfda` 出 `晴跟打`；无显式选重时 0 触发；退格全撤回 |
| **P1-3** *(已落地)* | 候选栏硬控层（Pin-at-N 未召回合成 + 双点 Hide 拦截 + 覆盖 `FastPhrase` + 永不复活 + `.tigersync` v5 墓碑 + HTTP/Web Demo/CLI） | `tiger-types`, `tiger-store`, `learning.rs`, `decoder.rs`, `lib.rs`, `pool.rs`, `tiger-server`, `tiger-cli` | 多 Pin 不挤位、简繁一致、`Hide` 不污染 Stage-2 门控且 0 复活、Pin 稳压内置 `FastPhrase` |
| **P1-4a** *(已落地)* | Stage-2 耦合与词图救援：免延迟税门控 + `top0_isolated_2char_w` 豁免 + `mohu_pass1_fallbacks` `is_regime_fallback` + 词图三关卡救援（`cruise_only_prefix` / `slot_caps` / `edge_node_limit`） | `decoder.rs`, `session.rs`, `tiger-store` | `NOLEARN` **0.00% 漂移**；已学独立实体 Stage-2 `esc%` 显著下降；2 字实体与 `MohuZrm` 罕见多音字不再被截杀 |
| **P1-4b** *(核心已落地)* | Stage-2 神经续段保护：归一化坐标 + 严格续段字符比例 NLL 地板（`tok_byte_lens`, `BPE_CONT_NLL_FLOOR_PER_CHAR = 3.5`）+ 确认 `>= 2` 实体 `#2` UNK 豁免 *(前端壳按文本锁高亮待前端波次跟进)* | `neural.rs`, `decoder.rs` | `TGRNN03-10L/20L` 词表粒度一致、零 `kv_trie` 破坏、右边界零误豁免、强神经模型下 3–4 字 OOV 专名稳定翻转 |
| **P1-5** *(确定性门禁已落地)* | P1-3/P1-4a/P1-4b 确定性回归门禁（`learning_p1_gate.rs` + `neural.rs` / `decoder.rs` / `tiger-server` / `tiger-cli`）与 Wave 2 `amend` 画像接入；`split`/`noisy` 画像、`--migrate-eval-neural` 与 `ime-bench --heavy-store` 随 P1-1/P1-2 跟进 | `tests/learning_p1_gate.rs`, `learning-bench.rs`, `ime-bench.rs` | 覆盖 Pin/Hide 双点拦截/永不复活/简繁/v5 墓碑、三关卡救援、Stage-2 门控与真实 `TGRNN03-10L` OOV 翻转，`PrefixReuse` 0 分歧 |
| **P2-1** | 跨方案 OOV 单向投影（`Tiger ↔ MohuZrm`）+ 可注入时钟 `context_timeout` + `#NUM` 量词 + 句首右看 `^>next` | `session.rs`, `decoder.rs`, `tiger-store` | `MohuZrm` 确认 2 次 `奇蛋物语` → 切 `Tiger` 直出；模拟停顿 15s 确定性断链 |
| **P2-2** | 双逻辑时钟衰减 EMA + 竞品切回即时清快层减半慢层 + 三档分段语义强度 + `dict_sig` 自迁移 + 三态隐私 / `MutedLearner` / `Personal` 隔离表 / Win32 TSF `InputScope` + `MohuZrm` 受控单字调频 + `CanonicalStoreKey` | `tiger-store`, `session.rs`, `platform/wind/*` | 新术语 1 次敏捷生效、50 次后偏好翻转 `<= 2` 步、隐私静音 0 写入、TSF 密码框 fail-closed |

---

## 7. 用户学习评测与回归测试方法论

### 7.1 为什么静态 `NOLEARN` 不够

静态 `sentence-bench` 每行重置 `Session::new` 且默认关闭学习，它只衡量静态基座上限，对用户学习存在三大盲区：

1. **假绿盲区**：学习模块写死不读（B1）或重启丢草稿（B3），`NOLEARN` 依然 100% 全绿。
2. **可塑性–稳定性权衡（Plasticity–Stability Tradeoff）**：若只测“学完一个词能不能变 `#1`”，粗暴加 `+100 nats` 就能拿满分，却会在长句中引发严重劫持（魔虎 `+34 nats` 事故）。
3. **双向抵消与稀疏碰撞假象**：仅看通用集净分差 $\text{Top-1}_{\text{NOLEARN}} - \text{Top-1}_{\text{PostLearn}}$ 会把“劫持破坏 5 句 + 蒙对 5 句”掩盖成 `0.00pp`；且随机 OOV 词与 `chime_holdout` 的 2 码碰撞率极低，必须辅以**高冲突对抗集**才能暴露劫持漏洞。

### 7.2 五大核心评测维度与统计口径

#### 维度 A：可塑性与交互效率（Plasticity & Typing Efficiency）

| 指标 | 定义 / 计算口径 | 目标参考值 |
| :--- | :--- | :--- |
| **TT1（Shots-to-Top1）** | 同一目标词需经几次显式纠偏（选重 / 退格补码 / 句中补码 `AmendCorrection` / 拆拼 / 辅码草稿），在裸 2 码下稳定跃升 `#1` | 真 OOV 选重/重打/句中补码 `= 1`；辅码草稿/拆拼 `= 2`；静态高频词竞争 `= 2`（防手滑） |
| **分频次再现 Top-1** | 分别统计流中个人专名在第 `1 / 2 / 3+` 次出现时的 Top-1 命中率（`LEARN` vs `NOLEARN`） | `occ >= 2` 显著正向提升 |
| **总 KSPC 与额外交互开销 `Overhead-KSPC`** | 总 $\text{KSPC} = \dfrac{K_{\text{all\_actions（含Space）}}}{N_{\text{chars}}}$；因基础 2 码底噪占 `~2.0`，同时主报 $\text{Overhead-KSPC} = \dfrac{K_{\text{aux}} + K_{\text{non1\_select}} + K_{\text{page}} + K_{\text{bs}} + K_{\text{retype}}}{N_{\text{chars}}}$ 及**人工介入率（Intervention Rate）**，配**句级成对 Bootstrap 95% 置信区间**（1,000 次重采样） | `Overhead-KSPC` 降幅为核心优化目标（信噪比远高于总 KSPC） |

#### 维度 B：稳定性、抗劫持与噪声鲁棒性（Stability & Noise Robustness）

| 指标 | 定义 / 统计口径 | 硬红线 |
| :--- | :--- | :--- |
| **高冲突对抗盲测集（`adversarial_hijack.tsv`）** | 为每批已学词专门配 2–4 条编码碰撞长句（如学 `费劲`/`马标` 后测 `费尽千辛万苦`/`编辑码表`），统计**长句劫持绝对条数** | **`== 0`**（一票否决） |
| **学后通用盲测配对审计（`chime_holdout` 1,010 + `wanxiang` 399 = `1,409` 句）** | 带着历经学习流后的“脏 `UserStore`”重跑合并盲测集，记录配对四格表 $(n_{10}, n_{01})$（$n_{10}$ 为 `NOLEARN=Hit, PostLearn=Miss` 单向退化条数），附 **McNemar 精确双侧检验 $p$ 值** 与 **单侧 95% Clopper-Pearson 退化率上界** | `LearnHijack_*` 归因条数 **`== 0`**；未经逐例人工复核并写入代码显式豁免表（`REVIEWED_CONTEXT_FREE_TIE_EXEMPTIONS`，默认为空）的 $n_{10}$ **`== 0`**，且含复核豁免后总 $n_{10} \le 1$ |
| **未撤回误触噪声鲁棒性曲线** | 扫描用户在流中以 `0% / 1% / 3% / 5%` 概率手滑选错且**不按退格撤回**（`noise_keep`）时的 `n10` 与长句劫持数（发布门禁默认全程生效；仅探索性高噪实验需显式传入 `--exploratory-noise`，报告标记 `release_gated: false`） | 检验草稿 2 次门槛与静态词慢步长的抗噪能力，高噪声下无雪崩劫持 |
| **隐藏词复活次数（Hide Resurrection）** | 被 `Hide` 的候选经 50 次选重、拆拼、辅码草稿及 `.tigersync` 同步后的复活次数 | **`0`** |

#### 维度 C：可逆性、时序动态与跨工况迁移（Reversibility, Dynamics & Migration）

| 指标 | 定义 / 测试方式 | 硬红线 / 目标 |
| :--- | :--- | :--- |
| **退格撤回完备率（Undo Completeness）** | 全删退格 + 部分删尾退格 + 扇出淘汰后退格 + CAS 并发撤回 + 异步探测并发撤回（`set_test_worker_delay_ms`）后状态完全恢复的比例 | **`100%`** |
| **偏好翻转步数（Preference Reversal Shots）** | 先连续选重 `A` 共 `5` 次及 `50` 次，再改选同码竞品 `B` 直到 `B` 稳居 `#1` 所需步数 | **`<= 2` 步** |
| **逻辑时钟保真度 & 冷重启保留率** | (1) 墙钟前进 30 天而 `commit_tick = 0`；(2) 快进 `commit_tick = 1,500 / 10,000 / 30,000`；(3) 流中周期性执行 `cold_reopen` 从磁盘 SQLite 重开 `UserStore` | 休假 **`100%` 保留**；重启 **`100%` 保留**；草稿在 `> 1,500` ticks 清除 |
| **跨模型工况迁移稳定性（Cross-Regime Migration）** | 在工况 X（如 `3-gram` 或 `TGRNN03-20L`）下跑完流式学习落盘 `habits.db`，切换到工况 Y（如 `TGRLM06-Max + TGRNN03-10L`）重开同一 DB 跑再现集与盲测集 | 验证 `regime_tag` 有效阻断 `pending_jump` 跨量纲爆冲，`LearnHijack == 0` |

#### 维度 D：学习态因果瀑布流与引擎不变量（Learning-State Waterfall & Invariants）

对学习流与学后盲测的每一条 Top-1 失误，做 `NOLEARN` vs `LEARN` 配对反事实诊断，归因到 **8 个互斥学习态瀑布流桶**：

| 桶名 | 归因判定 | 定位与红线 |
| :--- | :--- | :--- |
| `LearnHijack_KnownWord` | `NOLEARN=Hit, LEARN=Miss`，且错误由已知词习惯或负反馈触发 | **硬红线 `= 0`** |
| `LearnHijack_DraftPremature` | `NOLEARN=Hit, LEARN=Miss`，且经去草稿反事实验证错误由 `is_draft` 草稿触发 | **硬红线 `= 0`** |
| `LearnHijack_PathAccum` | `NOLEARN=Hit, LEARN=Miss`，且错误由多段偏好 + `Cache-LM` 累加触发 | **硬红线 `= 0`** |
| `LearnHijack_Unresolved` | `NOLEARN=Hit, LEARN=Miss`，且 `#1` 无正向学习加分（例如负反馈或束搜索路径间接排挤导致基线命中翻车），无法归入上述三类劫持桶 | **硬红线 `= 0`**（与前三类劫持桶同享一票否决发布门禁，绝不允许被静默归入静态失误） |
| `LearnNotCaptured` | 目标再现词失误，且 `UserStore` 中无对应活跃记录 | 指向信号捕获、对齐或淘汰漏洞 |
| `LearnInsufficient_Stage1` | 已入库，但 Stage-1 未排 `#1` | 指向 `cruise_only` / 槽位 / `edge_node_limit` / 权重不足 |
| `NeuralOverrideLearn` | 已入库且 Stage-1 排 `#1`，但 Stage-2 神经重排翻错 | 专测 §5.4 续段 NLL 地板与门控效果 |
| `StaticMiss_Unseen` | 首次出现或非个人目标词，落回现有 11 桶 `WaterfallStage` | 归属静态基座范围 |

引擎不变量红线：
- **`NOLEARN` 零漂移**：跨 `3-gram` / `TGRLM06-Max` / `+TGRNN03-10L` / `+TGRNN03-20L` **0.00% 差异**；
- **`PrefixReuse` 增量一致性**：带满载学习态逐键（覆盖初始输入、退格重打与辅码纠偏全路径）vs 冷全量 **0 分歧**（完整 Stage-1 预重排分 + Stage-2 终分严格 `< 1e-9`）；
- **双方案零串扰**：`MohuZrm` 高强度学习/拉黑后切 `Tiger`（关闭跨方案投影时）影响条数 **`0`**。

#### 维度 E：重度画像性能、内存与延迟税（Heavy-Profile Performance）

在 `ime-bench --heavy-store` 中预灌 **3 年重度用户画像**（`5,000` `code_habits` + `2,000` `personal_entities` + `256` `draft_phrases` + `500` `negative_feedback` + `200` `candidate_overrides`）：

- Stage-1 `key_p50` / `key_p99` 增幅 `< 5%`（热缓存 `< 100 ns`）、`PrefixReuse` 命中率不退化；
- `cold_start_ms`、`current_dirty_footprint_kb` 与 SQLite WAL 增长受控；
- **Stage-2 门控税（`esc%`）**：对已学稳居 `#1` 的独立个人实体显著下降；
- **`Space` 提交延迟（`Space_p99`）**：开启 `MohuZrm` 异步反事实草稿后增幅 `~0 ms`。

---

### 7.3 三层可执行评测体系与 `learning-bench` MVP 规格

#### Tier 1：确定性有状态回归矩阵（`cargo test`，`< 2s`，CI 阻断红线）

表驱动剧本固化 B1–B5 与全部历史事故（`费劲/费尽千辛万苦`、`马标/编辑码表`、`请跟打/晴跟打`、`他/她/它`、`你/您`、部分删尾、扇出淘汰退格、冷重启恢复、CAS 并发撤回、`AsyncEngineHost::set_test_worker_delay_ms` 竞态、Pin/Hide 双点拦截与 0 复活、PrefixReuse 0 分歧、隐私静音、双方案零串扰）。

#### Tier 2：在线顺序模拟器 `learning-bench`（Prequential "Test-then-Train"，P0-5 MVP v0 → P1-5 v1）

为避免变成重型纸上工程，先将 `CodeMode`、`load_corpus`、`normalize_target_sentence`、`encode_sentence`、`filter_full_candidates`、`wilson_95_ci` 从 [sentence-bench.rs](../crates/tiger-core/src/bin/sentence-bench.rs) 抽入共享模块 [bench_common/mod.rs](../crates/tiger-core/src/bin/bench_common/mod.rs)，并新增 1 个 **选择性辅码编码器 `encode_selective_aux`**（先裸 2 码试解，仅对与目标句分歧的字位补第 3/4 码，真实模拟 `MohuZrm` 用户手势）。

**流式评测集规范（`benchmarks/learning/*.tsv` + 版本化 SHA-256 清单 `benchmarks/learning/manifest.json` v2，同时固定流与必选盲测集摘要/样本量，严格区分 `dev_stream.tsv` 调参集、`eval_stream.tsv` / `eval_accept_v1.tsv` / `eval_accept_v2.tsv` 回归固化集 `eval_regression` 与未触碰的锁定验收集 `eval_accept_v3.tsv` `eval_locked`，均与 `chime_holdout` / `wanxiang` / `adversarial_hijack` / `hufu_100` 100% 零重叠；个人 OOV 词从外部百科/术语词表中按 `!zh_lm.tsv` 自动抽样）**：

```tsv
# stream_id	turn_kind	session_op	target_text	entity_tag	note
burst_01	entity_burst	cont	晴跟打	E:晴跟打	首次独立出现
burst_01	entity_burst	idle_15s	今天去晴跟打测试	E:晴跟打	停顿后长句内嵌
burst_02	entity_burst	cold_reopen	晴跟打和奇蛋物语	E:晴跟打|E:奇蛋物语	冷重启后双专名长句
trap_01	trap_long	reset	编辑码表非常方便	T:码表	高冲突碰撞长句
```

- `turn_kind`：`normal | entity_burst | trap_long | pref_flip | noise_undo | noise_keep`
- `session_op`：`cont`（保持会话测试 `Cache-LM` 交互）| `idle_15s`（宿主注入 15s 空闲测试停顿断链）| `reset`（新会话）| `cold_reopen`（关闭并从磁盘重开 SQLite 测试持久化）

**演进节奏**：
- **P0-5（MVP v0）**：支持 `select`（Top-K 内选重）与 `aux`（不在 Top-K 时按 `PendingRetype` 退格补选择性辅码重打）两个核心画像，并在 `Persona` 枚举中预留 `amend` 扩展位（暂未实现，待 Wave 2 智能补码合入后直接挂载），同步提供开发流 `benchmarks/learning/dev_stream.tsv`、回归流 `benchmarks/learning/eval_stream.tsv` / `eval_accept_v1.tsv` / `eval_accept_v2.tsv`（`role=eval_regression`）以及独立未触碰的锁定验收流 `benchmarks/learning/eval_accept_v3.tsv`（`role=eval_locked`，由 `benchmarks/learning/manifest.json` v2 固定流与必选盲测集 SHA-256、样本量与跳过上限，单次读入同字节哈希+解析，严禁按文件名冒充或以残缺/重复盲测集充数），即刻输出 `reoccur_top1(occ=1/2/3+)`、完整 6 位精度成对 Bootstrap 95% CI（`completed_overhead_kspc` 点估与 CI 严格同群体并在空交集时输出 `null`/`N/A`）、共同合格轮次交集上的完成率对照（`joint_eligible_turns` 与未配对合格数单独列报，空交集返回 `null`）、`overhead_kspc` / `completed_overhead_kspc` / `penalized_overhead_kspc`、`holdout_paired(n10, n01, mcnemar_p)`、`adversarial_hijacks`、`learning_waterfall(8 桶)`、`prefix_reuse_parity_errs`（覆盖分页前全量 `candidate_final_audit` 及初始/重打/辅码三阶段）、`release_gated` 与 `acceptance_suite_complete` 标识；
- **P1-5 / Wave 2（v1 扩展）**：接入 `eval_counterfactual_probe`、补 `split`（拆拼组词）与 `noisy`（`--noise-undo-rate` / `--noise-keep-rate` 噪声曲线）画像，并在 Wave 2 智能补码落地后实现预留的 `amend` 画像（模拟句中隔空补码/混淆网络纠偏经 `AmendCorrection` 直通 `LearningWriteGate` 闭环），同时新增 `--migrate-eval-neural` 跨工况迁移审计。

```bash
# P0-5 起即可运行的发布门禁标准对比命令（锁定验收流 eval_accept_v3.tsv 及必选盲测集均通过 manifest.json v2 SHA-256 强校验）
TIGER_FIVEGRAM_BIN=data/tiger-fivegram-tgrlm06-max.bin cargo run --release --bin learning-bench -- \
  --scheme mohu-zrm --code-mode 2code \
  --neural data/tiger-qwen3-tgrnn03-10l.tgrnn \
  --stream benchmarks/learning/eval_accept_v3.tsv --require-locked-eval \
  --holdout benchmarks/external/chime_holdout.tsv \
  --holdout benchmarks/external/wanxiang_suite.tsv \
  --holdout benchmarks/learning/adversarial_hijack.tsv \
  --persona aux --learning-waterfall --check-prefix-reuse \
  --record benchmarks/learning_history.jsonl --tag p0-eval-accept-v3

# 探索性未撤回噪声压力实验（显式标记 release_gated: false，不替代发布门禁）
TIGER_FIVEGRAM_BIN=data/tiger-fivegram-tgrlm06-max.bin cargo run --release --bin learning-bench -- \
  --scheme mohu-zrm --code-mode 2code \
  --neural data/tiger-qwen3-tgrnn03-10l.tgrnn \
  --stream benchmarks/learning/dev_stream.tsv \
  --holdout benchmarks/external/chime_holdout.tsv \
  --holdout benchmarks/learning/adversarial_hijack.tsv \
  --persona aux --noise-keep-rate 0.02 --exploratory-noise \
  --learning-waterfall --check-prefix-reuse
```

#### Tier 3：跨模型 Pareto 对比 + 本地脱敏真实回放

1. **跨模型矩阵压测**：在 `3-gram`、`TGRLM06-Max`、`TGRLM06-Max + TGRNN03-10L`、`TGRLM06-Max + TGRNN03-20L` 四档 × `Tiger` / `MohuZrm` 两套方案上运行 `learning-bench` 与 `ime-bench --heavy-store`，绘制 **Plasticity（`Overhead-KSPC` 降幅）vs. Stability（`n10` / 噪声曲线）Pareto 前沿**。
2. **本地脱敏真实打字回放（Developer Shadow Replay）**：仅限本机离线开发调试，将真实日常打字会话录为纯本地 JSONL 操作流（按键序列、选重/退格事件、提交间隔），改算法后同录像 A/B 重放，直接核对“少按了几次选重键、少删了几次错字、是否引入新误跳”。

### 7.4 A/B 优劣判定规则（Decision Gate）

对比候选设计/参数 $B$ 与当前基线 $A$ 时，严格按两步裁决：

1. **第一步（一票否决硬护栏）**：若 $B$ 违反任一条硬红线（`NOLEARN` 漂移 `> 0`、`adversarial_hijack > 0`、任一 `LearnHijack_* > 0`、合并通用集配对退化 $n_{10} > 1$、`Undo_Completeness < 100%`、`Hide_Resurrection > 0`、`PrefixReuse_Parity_Err > 0`、`Symmetry_Hijack > 0`、`Space_p99` 显著回退），**直接否决**，无论可塑性多高。
2. **第二步（Pareto 胜出条件）**：在硬护栏全绿前提下，按优先级比较：
   1. 锁定 `eval_locked` 验收流（当前为 `eval_accept_v3.tsv`）上 `Overhead-KSPC` 的成对 Bootstrap 95% 置信区间显著下降，且 `Tiger` 与 `MohuZrm` 两侧 `occ >= 2` 再现 Top-1 均不退步、至少一侧显著提升；
   2. 50 次压测下偏好翻转步数 `Reversal_Shots <= 2`，且 `3%` 未撤回噪声下的退化率与跨工况迁移稳定性持平或更优；
   3. 重度画像下 `key_p99`、`cold_start_ms` 与 Stage-2 `esc%` 持平或下降。
