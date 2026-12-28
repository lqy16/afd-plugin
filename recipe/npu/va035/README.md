# A5 单机 DeepSeek V4.1 Flash 1017 异步 DeepGEMM 离线调测

这是待实机验证的 VA035 专用分支。运行前核对[镜像和构建依赖](../../../docs/installation.md#va035-offline-flash-experiment)以及[环境变量](../../../docs/configuration.md#va035-offline-flash-experiment)。
A 使用 NPU 0–3，DP4、TP1、PCP1、DCP1。F 使用 NPU 4–7，静态 EP4，每层每卡 96 个路由专家。两组均为 PP1。仅运行文本 prefill，真实权重和 tokenizer，关闭 APC，输出一个 token。不要从通用服务入口启动。

## 准备

在联网机器上可用下列命令从个人 fork 重建单分支 bundle。已下载 bundle 时可跳过此步。

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch -b feat/va035-dsv41-dg-megamoe \
  https://github.com/Nova-xiao/afd-plugin.git afd-export
git -C afd-export bundle create ../afd-va035.bundle refs/heads/feat/va035-dsv41-dg-megamoe
sha256sum afd-va035.bundle > afd-va035.bundle.sha256
```

将两个文件按二进制传到宿主机与容器同路径挂载的工作目录。进入该目录，将 CONTAINER 设为目标容器名后执行下列命令。历史 LFS 数据集与本次测试无关。无需把任何数据集下载到 A5。

```bash
sha256sum -c afd-va035.bundle.sha256
GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch -b feat/va035-dsv41-dg-megamoe afd-va035.bundle afd-va035
cd afd-va035
git rev-parse HEAD
export CONTAINER=vllm035_dsv41
export MODEL_PATH=/mnt/xds/sfs/DeepSeek-V4.1-Flash-1017/v1
bash afd_va035_offline.sh build && bash afd_va035_offline.sh check
```

脚本在宿主机通过 `docker exec` 调用容器。VA035 路径只构建仓内的 `afd_deep_gemm` 扩展和三个异步内核。镜像内的 `deep_gemm` 继续提供 mHC 和 BF16 Gate。无需安装 AFD OPP。请使用无空格的工作目录。

- `build` 只读取容量参数 `AFD_MAX_MBT`，默认 8192，最大 131072。计划测 8K、16K、32K 时，准备阶段直接运行 `AFD_MAX_MBT=32768 bash afd_va035_offline.sh build`，后续共用这份构建。
- 扩展和 JIT 缓存保存在 `csrc/npu/deep_gemm/build/va035-max<最大MBT>/`。构建成功后 `va035-four-current` 指向最新版本，每次运行启动时固定使用该版本。首次切换到此版本、更新算子源码或提高最大 MBT 时重新构建。
- 运行时设置 `AFD_MBT` 和 `AFD_DG_MERGE_LIMIT`，默认分别为 8192 和 8。每个 A 的实际 MBT 受构建时指定的最大值约束。单槽物理行数按最大 MBT 的一半向上取整到 2 的幂，最小 4096，最大 65536。归并容量固定为 8。
- `smoke` 和 `accuracy` 复用当前构建和运行时归并上限，固定使用 MBT 8192。要运行这两项，请将最大 MBT 设为至少 8192。
- 推荐按 `build → check → full → benchmark` 顺序运行。需要定位单个阶段的问题时，可单独运行下文的各项检查。

## 一次加载完成冒烟、精度和校准

`full` 在一个 4A4F 进程组内加载一次 A 模型和 F 专家。先用第 0 层权重做双槽冒烟，再用真实路由检查 8 道长题和 8 道短题，最后恢复强制均衡路由，按指定负载预热并校准 KV。中途保持通信窗口和票据序号连续，最后统一排空。单独运行 `smoke` 可额外隔离验证首层加载和退出。

```bash
bash afd_va035_offline.sh full && bash afd_va035_offline.sh benchmark
```

- `full` 的每个 DP 必须能在一步内调度两条 4K 精度请求，即输入长度乘请求数至少 8192。较小负载请分开运行 `smoke`、`accuracy` 和 `calibrate`。
- `summary.json` 的 `smoke`、`accuracy` 和 `kv_bytes` 分别记录三步结果。精度阶段另存 `accuracy.json` 和 `accuracy_path*.json`。校准使用常驻进程观测到的显存峰值，可能比单独校准保守。全部检查通过才更新公共 `calibration.json`。
- `benchmark` 独立冷启动，读取同一配置的校准记录。单项模式和 Native 用法保持可用。

## 4K 请求与 DeepSelect

Flash 1017 的 C1 索引候选覆盖 `2048 × 8 = 16384` 个 token。VA 9191355f 在
`max_model_len` 小于该值时会禁用 MQA + DeepSelect，即使后端配置仍显示 `deep_select`。
4K 请求两组均设 `max_model_len=16384`，32K 请求两组均设 `max_model_len=32896` 并开启 chunked prefill，以满足 vLLM 对上下文上限和调度预算的校验。
默认原生每个 DP 的预算为 4096，AFD 每个 A 的预算为 8192。两条 4K 请求能在同一步调度，
AFD 的 DBO 再拆成两个 4096 行的微批。实测时仍检查实际行数。旧配置的原生结果和 KV 校准需重新生成。

## FFN 流水打点

更新本版本后先重建一次扩展。运行时 `AFD_DG_FFN_PROFILE=1` 开启，`0` 关闭（默认）。本分支只支持 URMA 回写。首次切换会在预检阶段准备对应 JIT 内核。开关写入校准签名，切换后需重新校准。直接使用 `benchmark` 即可采集，不依赖 msprof，也无需改动 DP、TP 或 DBO。

```bash
(
    set -e
    unset DP_INPUT_LENS DP_BATCH_SIZES
    export AFD_MAX_MBT=32768 AFD_MBT=32768 INPUT_LEN=4096
    export AFD_DG_SOURCE_ORDER=interleaved AFD_DG_MERGE_LIMIT=4
    export AFD_DG_COMBINE_TRANSPORT=urma AFD_DG_FFN_PROFILE=1
    bash afd_va035_offline.sh build
    bash afd_va035_offline.sh full
    bash afd_va035_offline.sh benchmark
)
```

先看 benchmark 输出目录的 `ffn_pipeline.csv`，选 `phase=steady`。按 F、层段、物理槽数和独立 A 卡数分别统计。每条记录沿用 `steady_merge` 的原始票据边界，排除空轮询、关闭和预热。校准或其他有独立区间的运行按 probe、profile 等区间统计，未划分区间的运行标为 all。原始 `pipeline-F*.json` 按每张 F 的有效领取顺序保存，可和同一目录的 `F*.json` 中的 `claim_sizes`、有效回执对应。队列排空后统一读回，每次提交额外保留 256 字节设备数据，另有分配器开销。

- 先比较前 20 层单来源和多来源的 `dispatch_wait_pct`，再看 `other_half_pct` 和中途新增来源比例 `new_other_half_pct`。前者高、后者也高，说明输入等待明显且拉取中途已有其他 A 的任务可供预取。是否有空余带宽仍需单独验证。
- 如果 `ring_wait_pct` 高，优先检查回写对输出环复用的阻塞。结合 `push_tail_cycles` 和 `drain_cycles` 判断是否集中在末尾。后 20 层单独分析，避免小任务固定成本混入。
- 参见[单算子对照与指标定义](../../../csrc/npu/deep_gemm/SWEEP.md#ffn-流水打点)。打点会扰动时序，正式吞吐应关掉打点重新校准后测量。回传分析至少保留 `summary.json` 和 `ffn_pipeline.csv`。

## 调整 MBT 和 DP 负载

在宿主机设置[实验参数](../../../docs/configuration.md#va035-offline-flash-experiment)。不传参数沿用原来的 4K 满批配置。
更换构建、实际 MBT 或 DP 负载后先执行 `calibrate`，再执行 `benchmark` 或 `profile`。仅改变归并上限或来源读取顺序可复用校准结果。
下面每个括号内的环境变量只对本组命令生效。先清除旧设置，避免前一次实验的参数串入下一次。

### 固定 Native，增大 AFD 的 MBT

```bash
unset AFD_MBT NATIVE_MBT INPUT_LEN DP_INPUT_LENS DP_BATCH_SIZES AFD_DG_MERGE_LIMIT AFD_DG_SOURCE_ORDER
# 已有最大 MBT 至少 32768 的构建时跳过下一行
AFD_MAX_MBT=32768 bash afd_va035_offline.sh build
NATIVE_MBT=4096 bash afd_va035_offline.sh native-benchmark
(
    set -e
    export INPUT_LEN=4096
    for AFD_MBT in 8192 16384 32768; do
        export AFD_MBT
        bash afd_va035_offline.sh calibrate
        bash afd_va035_offline.sh benchmark
    done
)
```

保持 4K 请求时，三个预算分别对应每个 A 每次 forward 处理 2、4、8 条请求。DBO 将其拆成两个微批，每个微批分别有 4096、8192、16384 行。
按算子布局计算，最大 MBT 8192 时每卡对称窗口为 1110 MiB，最大 MBT 32768 时为 2974 MiB。使用同一构建时，降低运行时 MBT 或归并上限会保留这块分配。比较吞吐时查看 `input_tps`，同时记录每步处理量和 `dp_latency`。

### 给不同 DP 分配不同负载

两个列表按 DP rank 从 0 开始排列，AFD 填 4 项，Native 填 8 项。每个 DP 内的请求等长。
同一组的所有 DP 使用相同的 MBT。每步实际调度上限是该 DP 的请求数乘以单条长度，短请求不会额外补满 MBT。
不指定请求数时，各 DP 统一取 MBT 除以最长请求长度的整数部分。

下例保持每个 A 每步两条请求，实际分别调度 8192、8192、4096、2048 个 token。

```bash
(
    set -e
    export AFD_MBT=8192 DP_INPUT_LENS=4096,4096,2048,1024
    bash afd_va035_offline.sh calibrate
    bash afd_va035_offline.sh benchmark
    bash afd_va035_offline.sh profile
)
```

下例沿用最大 MBT 至少为 16384 的构建，固定请求长度，只修改各 DP 每步的请求数。两组每步合计均为 10 条 4K 请求。
Native 各 rank 仍受每卡 MBT 约束。

```bash
(
    set -e
    export INPUT_LEN=4096
    NATIVE_MBT=8192 DP_BATCH_SIZES=2,2,1,1,1,1,1,1 bash afd_va035_offline.sh native-benchmark
    export AFD_MBT=16384 DP_BATCH_SIZES=4,3,2,1
    bash afd_va035_offline.sh calibrate
    bash afd_va035_offline.sh benchmark
)
```

若同时指定两个列表，逐 rank 检查乘积不超过对应 MBT。例如 `DP_BATCH_SIZES=4,3,2,1` 配合 4K 输入至少需要 16384 的 MBT。
要单独比较 AFD 负载偏斜，可在相同 MBT 下对比 `2,2,2,2` 和 `3,2,2,1`，保持总请求数相同。
性能输入由原有八个模板轮换、截取或重复构造。冒烟和精度模式始终使用原来的输入与批量。
自定义校准按目标负载预热和检查，原配置继续执行单条、混合长度和不同 DP 进度的附加检查。

### 核对实际负载

- `preflight.json` 与 `summary.json` 的 `dg_build` 记录最大 MBT、单槽行数、归并容量和每卡对称窗口字节数。`summary.json` 的 `merge_limit` 记录本次运行的归并上限。
- `preflight.json` 的 `shape` 和 `summary.json` 的 `workload` 给出 MBT、各 DP 请求长度和请求数。`effective0.json` 等文件记录各 rank 实际的 `mbt`、`budget` 和 `slots`。
- `A*.json` 的 `probe.schedules` 和 `steady.calls` 可核对调度结果、输入行数与微批划分。若实际批次偏离目标，测量会失败。
- `dp_completed_tokens` 给出公共稳态窗口内各 DP 完成的输入 token 数。`input_tps` 用这些 token 的总和除以窗口秒数。`including_drain_tps` 使用全部请求和完整墙钟时间。
- 仅在各自负载均匀、输入长度一致且公共环境匹配时自动关联最近一次 Native 结果。`native_workload` 给出关联的配置。负载偏斜时分别读取两份 `summary.json` 比较，注意各 DP 的排空时间。
- 若公共稳态窗口不足每个 DP 各 100 批，增大 `AFD_STEPS` 后重新校准并测试。一次只保存最新的校准记录。

## URMA Combine 对照

本分支固定使用 URMA Combine 和分片回读。与无分片 74ce8f70 对照时请使用独立检出和编译目录，避免复用对方的窗口与校准。详见[四算子说明](../../../csrc/npu/deep_gemm/NOVA_RETURN.md)。

## 跨卡交错读取对照

`AFD_DG_SOURCE_ORDER` 默认 `interleaved`。设为 `contiguous` 时按归并顺序读取每个来源。启用交错读取时，F 在每个专家内部按 [Native DG 的互质步长](../../../csrc/npu/deep_gemm/README.md#va035-同层归并)交错拉取已领取的多张 A 卡的数据。同一张 A 的两个微批按一个物理来源计数。只收到一张 A 的数据时仍连续读取。无额外等待，不改变归并上限、工作区或通信协议。

升级后需重新构建一次。下面固定默认负载，先跑完整校验，再用相同的校准预算各测一次性能。两次 `benchmark` 独立启动。

```bash
(
    set -e
    unset DP_INPUT_LENS DP_BATCH_SIZES
    export INPUT_LEN=4096 AFD_MBT=8192 AFD_DG_MERGE_LIMIT=4
    AFD_MAX_MBT=8192 bash afd_va035_offline.sh build
    AFD_DG_SOURCE_ORDER=interleaved bash afd_va035_offline.sh full
    for order in contiguous interleaved; do
        AFD_DG_SOURCE_ORDER="$order" bash afd_va035_offline.sh benchmark
    done
)
```

核对两份 `summary.json` 的 `source_order`、`merge_limit` 和各 F 的 `steady_merge`，比较 `input_tps` 和 `dp_latency`。归并宽度可能随时序变化，优先看 `cross_dp`。若需固定来源数，使用[单算子对照](../../../csrc/npu/deep_gemm/SWEEP.md)。Native 基线不受此参数影响。

## 同层归并对照

每个 F 独立轮转扫描 8 个槽。第一笔就绪任务确定层号，随后一轮扫描把已就绪的同层任务并入本次计算。跨 DP、同一 DP 的两个微批均可归并，各自的序号和 token 数可以不同。只有一笔也立即执行。每个来源仍用自己的票据和槽位接收结果。A 侧保留原来的双槽和 DBO 交接顺序。

`AFD_DG_MERGE_LIMIT` 在每次启动时设置，允许 1 到 8 的整数。上限 1 用作单任务基线。上限 8 允许一笔计算覆盖四个 DP 各自的两个槽。实际归并数取决于领取时同层任务的就绪情况。

以下对照沿用准备阶段的构建。固定负载后校准一次，依次测试各档，保留每次输出的 `RUN_DIR`。需要跑满八档时将循环列表改为 `1 2 3 4 5 6 7 8`。

```bash
(
    set -e
    unset DP_INPUT_LENS DP_BATCH_SIZES
    export INPUT_LEN=4096 AFD_MBT=8192 AFD_DG_MERGE_LIMIT=4
    bash afd_va035_offline.sh check
    bash afd_va035_offline.sh calibrate
    for limit in 1 2 4 8; do
        export AFD_DG_MERGE_LIMIT="$limit"
        for mode in smoke accuracy benchmark; do
            bash afd_va035_offline.sh "$mode"
        done
    done
)
```

- `smoke` 在各 F 验证空闲返回后，先让四个 A 的双槽都发布，再允许 F 领取，检查满宽归并和尾组。例如上限为 3 时，八笔任务分成 3、3、2。逆序接收结果后，各 A 依次单独执行同一输入，逐元素比对。仅冒烟阶段设置这两个同步点。
- `benchmark` 先比较 `summary.json` 中的 `input_tps` 和 `dp_latency`。再看 `steady_merge`，数组顺序为 F0 到 F3。每张卡分别报告 `layers_0_19` 和 `layers_20_39`。同一张卡同一阶段的 `mean_width = tickets / claims`，分子是原始任务数，分母是实际领取到任务的 FFN 调用次数。`by_width` 按实际归并份数统计调用次数，空闲和关闭均排除。
- `cross_dp` 统计包含多个 DP 的调用次数，`same_dp_both_slots` 统计包含同一 DP 两个槽的调用次数。一笔归并可同时满足两项。`merge_all_phases` 包括预热与测试，性能分析只用 `steady_merge`。
- 各 F 可独立分组。`F*.json` 的 `claim_sizes` 依次记录每次有效领取的份数，按此切分 `receipts` 中代号非零的记录即可还原每次归并。每张 F 都必须覆盖相同的原始任务集合。

## 建议顺序

每次只运行一条。确认 8 卡空闲、宿主机有足够内存容纳约 190 GiB 的共享 Engram 表及其他进程，检查共享内存、memlock 和容器内存额度。构建及预检不执行模型。首次 JIT 可能较慢。每条命令均打印新的 `RUN_DIR`。

```bash
bash afd_va035_offline.sh smoke
bash afd_va035_offline.sh native-accuracy
bash afd_va035_offline.sh accuracy
bash afd_va035_offline.sh calibrate
bash afd_va035_offline.sh native-benchmark
bash afd_va035_offline.sh benchmark
bash afd_va035_offline.sh profile
```

| 命令 | 判断依据 |
| --- | --- |
| `full` | 单次加载，顺序执行冒烟、精度和校准，性能测试另启 |
| `smoke` | 4A4F 加载第一层真实专家，每个 F 验证空闲恢复和满宽领取，A 双槽分别发出 128 行正负输入并逆序接收，与单独执行结果逐一核对，观察排空和退出。建议连跑两次 |
| `native-accuracy` | 可选。DP8 原生 VA 每卡一长一短，保存 16 个首 token |
| `accuracy` | 关闭专家强均，使用独立的保守 KV。每个 A 两道 4K 题和两道短选择题，验证首 token 和单条 4K 的空尾。已有同配置原生答案时还核对 token ID |
| `calibrate` | 强均开启，先用保守 KV，按配置预热并运行连续请求。按最紧张 A 卡生成校准文件 |
| `native-benchmark` | 可选。原生 VA DP8 默认每卡每批 4K，保留原生 384+32 专家配置，作为同工作量对照 |
| `benchmark` | 重新启动，核对校准签名，使用正式 KV。默认各 A 满批 8192 行、四个请求槽、两级异步队列、两个 DBO 微批。端到端吞吐按整机 8 卡折算 |
| `profile` | 单独运行 msprof。检查 `profile_index.csv` 和各角色目录，使用预热后最后三次真实满批。采集包含初始化和排空，禁止用此轮计算性能 |

若只调 AFD，可暂时跳过两条 native 命令。缺失对照时不能声称已和原生结果一致。性能模式真实计算 Gate，只替换专家 ID，输出不能用于精度验证。

## 结果解释

FlashMLA 工作区按 DBO 微批独立分配。A 侧加载时为微批 0 预留索引和 KV 的合计空间，微批 1 首次进入第 0 层 Attention 时做同样的预留。仅在第一次 4K 生成时检查每次 FlashMLA 调用的索引和 KV 地址区间，重叠则中止。`first_generate_min_calls` 中的 `workspace_s0` 和 `workspace_s1` 是各微批跨 A 卡的最小通过次数，双 4K 输入每个微批至少 40 次。原生对照仅有 `workspace_s0`。稳态计时不做地址检查。

- `effective0.json` 中的 `deepselect_eligible` 记录 VA 的实际选择条件。每个 A 进程的 `path*.json` 保存首次默认 4K generate 的调用计数，`first_generate_min_calls` 取各项的跨进程最小值。每个 4K 微批应至少有 8 次 MQA 和 9 次 DeepSelect TopK，C1 生产层额外选一次候选块。异步排空可能引入额外调用。
- A/F 共用一个八卡 HCCL 域。A 的两个 DBO 微批分别写入槽 0 和槽 1。每个槽保存 E4M3 激活、成对的 E8M0 缩放和 Top6 路由。F 在一条流上按就绪情况选择 DP 和槽。每个微批交出执行权后，恢复时领取自己的结果。
- 仅 VA035 离线构建启用空闲返回，独立算子测试仍按固定次数投递。
- 每个 F 在单条流上持续预投递，最多排队 8 次。设备扫描各 DP 的两个槽，有任务就领取。空闲约 1 秒返回一次，保留槽位进度，由 F 补投。A 无需按层通知。每个 A 收完最后一笔结果后通知排空并通过 `finish()` 发出 `closed`。F 收到所有 A 的排空通知后停止补投，等待已投递的调用退出。检查 `AFD_UNION_OK drain` 和启动器的 `PASS`。
- `summary.json` 按 F 分列 `F_idle_polls` 和 `F_close_polls`。两者均从真实任务和路由统计中剔除。冒烟时每个 F 的空闲次数应至少为 1。
- 启动器发现进程失败、启动 300 秒仍缺心跳或心跳中断 60 秒时，在本轮目录写入 `abort`。检测到标记的 worker 停止投递并跳过正常排空，启动器等 2 秒后清理残留进程。设备执行超时和整轮超时仍生效。
- `effective0.json` 记录生效配置。VA 原生配置阶段不启用双微批，专用 Worker 在分配工作区之前启用，创建两个微批。A 先装载语言模型和共享专家，F 只加载 MXFP4 分片。F 就绪后 A 才能做早期试跑。
- `A0.json` 至 `A3.json` 记录路径、微批行数、调度、NPU 耗时和墙钟完成时间。单条 4K 应拆成 2048+2048 行，尾部 0+128 行。两条 4K 应拆成 4096+4096 行，尾部 128+128 行。异步调度下对照 `probe.schedules` 中的在途请求和分配量。计时覆盖第一个微批进入语言模型至最后一个微批退出。每步不加跨 DP 屏障。
- `DBO_LAYOUT` 的 `lengths` 表示提交顺序，`parent_lengths` 来自 MRV2 切分前的实际父批。先核对长度及重复次数，再逐层检查两个微批与各请求保留区的交集。例如提交 4096、3072，若实际顺序为 3072、4096，则切点 3584 的两侧各保留 128 行。
- `fusion0.json` 记录 A0 的第 0、20、39 层，抽取微批 0 首行和微批 1 末行。额外发送路由权重全零的同一行来隔离共享输出，计算观测合并值减共享值，再同 CPU 解包权重计算的 FP32 参考比较。参考没有模拟所有中间舍入。相对 L2 小于 0.15、余弦大于 0.99 为初步排错阈值，不能替代完整精度评测。Gate 排名分和权重的最大误差阈值均为 0.001。
- AFD `accuracy` 保留 16 个原生对照题，另做每个 A 的两条 4K 题交换顺序、第二题复制两份的检查。两组均要求命中真实答案。原始结果在 `answers*.json`，附加结果在 `slots*.json`。相同输入时在 A0 采样各层首末行，`twin0.json` 保存差异，`TWIN_DIFF` 给出首个采样差异、首个相对 L2 超过 0.1 的非索引项和最终归一化输出差异。采样仅辅助定位，未覆盖行仍可能有误差。计时和校准阶段不运行这些对照。
- `F0.json` 至 `F3.json` 记录真实 F 内核导出的接收量。按各 DP 首批实测的前段和尾段行数计算路由量，空尾段跳过。默认配置下每个 F 对每个 4K 微批应接收 6144 条路由，每个 128 行尾批 192 条。各 F 接收顺序允许不同。`receipts` 每行是代号、逻辑槽、层号、行数、本 F 的路由数。汇总时核对四个 F 处理的是同一组任务，每项合计应为行数乘 6。
- `calibration.json` 只供同签名的强均压测和采集使用。KV 按物理 storage 去重。取 KV 创建前峰值与 KV 驻留峰值减实际 KV 二者较大值，再从每卡 92% 显存上限扣除该值和安全余量。非 Torch 占用来自边界采样，可能漏掉短时峰值。冷启动必须另验。在进入真实压测前发生 OOM，先核对外部占用、KV 规格和日志，避免直接上调预算。
- `summary.json` 的 `input_tps` 取所有 A 的首、末完成时间交集，统计左开右闭区间内已完成的输入 token。先预热 10 批，再以最大请求数的 DP 为准探测约 10 条请求（至少一整批，所有 DP 探测步数相同），默认稳态 120 批。交集少于每 A 100 个满批工作量时增大 `AFD_STEPS` 并重新校准。`including_drain_tps` 含请求提交和输出排空。原生对照运行后可读 `ratio_to_native`。没有完成实机验收前，所有结果都按调试数据处理。

## 出错时

先看首个 `error_A*.txt` 或 `error_F*.txt`，再看 `A.log`、`F.log` 和 `run.log`。汇总缺失时不要手动拼接旧目录。若进程被外部终止，先用 `npu-smi info` 确认两组已退出，再复测。

```bash
R=$(ls -td ../afd_va035_runs/*/ | head -1)
tail -40 "$R/run.log"
grep -Eh 'AFD_UNION_OK|AFD_READY|AFD_A_MODEL_OK|F_LOAD|Error:|Exception:' "$R"/[AF].log | tail -30
```

### Nova URMA sharded return builds

For this experimental branch see [Nova return](../../../csrc/npu/deep_gemm/NOVA_RETURN.md).
Use `AFD_DG_COMBINE_TRANSPORT=urma`, `AFD_DG_SOURCE_ORDER=interleaved` and
`AFD_DG_MERGE_LIMIT=8` (or 1 for a single ticket). Rebuild in this checkout
before running. The CCU shared object is a separate build product.

### Variable-length local APC replay (A5 CLOS)

Use the in-container entry `bash recipe/npu/va035/variable/run.sh` with
`check` on CPU and `all` under the eight-device reservation. The existing
fixed-length modes are unchanged. Build the four operators with
`AFD_MAX_MBT=32768 bash afd_va035_offline.sh build inside` first. This
experimental Flash 1017 runner uses the eight pretokenized shards specified
in `variable/data.py`. Each original shard has a separate prefix cache salt.
The runner checks answers with real routing against native DP8, calibrates
the DBO memory budget, then uses forced routing and a merge limit of one for
a JIT pass and a fresh-engine measurement. Both passes prefill the first
turns at 8192 tokens per A, drain, and replay every turn with chunking off
and a 32768-token budget. Each A has 256 slots. No profiler is required.

For each execution, `runs/` contains separate A/F logs, per-request APC and
per-forward timings, and a receipt audit. Use the final `apc-bench` metrics
archive. Per-card rates divide by all eight devices. The steady interval
counts completions in the intersection of the four independent A windows.
Only the probe evaluates answer quality. The forced workload is for speed.

## CLOS timing experiment

The [timing build](../../../csrc/npu/deep_gemm/NOVA_RETURN.md#finite-clos-timing-branch)
supports a bounded, drained 32K unmerged run. Set `AFD_TIMING_DIR` to a
different empty directory for each phase. `native-profile` uses msprof
with eight native workers. By default the native operator has no timing probes.

## 同步 MegaMoE 打点

目标为镜像 9191355f 的 Flash 1017、TP1、DP8 EP8、384+32 个物理专家、Top6 和一个共享专家。仅用于原生 eager 离线实验。当前为未编译、未实机验证的改动。默认关闭，沿用原镜像。开启时在模型构造期间只替换 VA 的同步 MoE 适配器，权重转换、对称区、dry run 和执行使用同一份本地扩展，其他算子沿用镜像。

后续验证时在容器内仓库根目录按需使用下列命令。同步扩展在源码目录单独构建，和四算子构建目录相互独立。打点版首次在 VA 的 dry run 中完成特化。

```bash
bash csrc/npu/deep_gemm/build.sh
AFD_DG_SYNC_TIMING=1 bash afd_va035_offline.sh native-accuracy inside
AFD_DG_SYNC_TIMING=1 INPUT_LEN=32768 NATIVE_MBT=32768 \
  bash afd_va035_offline.sh native-benchmark inside
```

精度模式采集长短题，若同目录有匹配的未打点答案则核对 token ID。性能模式只搬出 steady 窗口，排除初始化、预热和 probe。采集不依赖 msprof，另可用 `native-profile` 同时导出最后三步的打点和整轮 msprof。打点运行不覆盖父目录的原生精度或性能基线。比较吞吐请单跑关闭打点的基线。

每个 rank 在同一条流上复用一个 40 层的独立计时页。按实际层号记录，执行一次 forward 后异步搬出有效部分到锁页内存，40 层共 640 KiB。默认 120 步预留 122 页，约 76 MiB 每个进程。使用 worker 原有的结束同步再写盘。每卡保留 `sync_<rank>.bin` 和 `A<rank>.json`，只需复制这 16 个文件即可在办公机通过 `python3 recipe/npu/va035/sync_report.py RUN_DIR` 重解析，使用 Python 3.10 以上标准库。

启动器自动生成 `sync_timing/sync.csv`、`batches.csv` 和 `summary.json`。逐层表记录本卡系统时钟、实收路由、执行行数、提前规约完的 token 数和以微秒为单位的各段耗时。批次表保留 dummy 及实际下发量，性能和 profile 模式还包含原有 forward 事件耗时。汇总按层号 0–19、20–39 和全部层分别输出每卡每个有效 EP 轮次的平均毫秒数及每条路由的卡时。八卡均空的轮次只展示。部分 DP 空闲时，其专家仍可服务其他卡，整轮均计入。

### 时间口径

按照本卡 32 个 Cube 和 64 个 Vector 核的最早入口和最晚结束点计算 `total_us`。这是核内时间范围，省略启动和退出等开销。以下五段合计等于它。共享专家可以早于元数据完成，部分规约也可提前进行，重叠部分按时间边界归属。

| CSV 列 | 归属 |
| --- | --- |
| `dispatch_send_us` | 入口到最后一个 AIV0 完成元数据，扣除下面的计数等待。含发送、前缀和、反向映射及同段并行工作 |
| `wait_count_us` | 只取实际读到未就绪计数的轮询段，每核保留最长一段。将其并集与全部 Cube 同时等待元数据的窗口相交 |
| `megaffn_us` | 从元数据完成到全部 Cube 发完计算任务且全部 AIV 进入末端规约。包含拉取、计算、推送、提前规约和内部停顿 |
| `wait_output_us` | 进入末端后，所有尚未结束的 AIV 同时处在路由等待或最终完成标记等待的时间。每核保留最长一段路由等待及完整的标记等待 |
| `combine_recv_us` | 剩余的末端规约、排空、清理等开销 |

`exposed_wait_us` 是上述两段暴露等待的估计之和。`execution_us` 为总耗时扣除该估计值。主对比优先看 `total_us` 和 `execution_us`。该拆分不能精确推导取消等待后的加速比。元数据阶段按 AIV0 的发起、完成点线性映射本核 VF 的相对位置，包含排队误差。分散的短等待可能被漏计。保留的最长路由阻塞段只记录最后一次观察到的对端。等待某个本地共享专家、输入、第一层或输出环的时间仅作诊断，不能再次从主表中扣除。

`vf_*` 列按原版超时常量 1.65 GHz 估算本核持续时间。卡级时间按 A5 系统计数器 1 GHz 换算。原始两类时间戳不直接相减，也不跨卡相减。[设备记录布局](../../../csrc/npu/deep_gemm/README.md#同步计时接口)包含各平面的定义。

## 变长数据集的同步和异步分段计时

适用于 Flash 1017、VA 0.35、P253 镜像。同步版本基于变长脚本 1761afc，保留 DP8 EP8、32 个冗余专家、128 个槽位和 16384 的预算。异步版本在 bb72aa7a 上使用 CLOS 四算子，每卡 32768 行，分成两个微批，256 个槽位，归并上限 1。使用同份离线 ID 和原始片号作为前缀缓存盐。引擎内先分块预热首轮，清空调度队列后保留 KV，再关闭分块回放全部请求。两边每次运行均重新构造 KV。计时结果中的 dummy 使用调度 token 数判别。

在已挂载数据与权重的原始容器中，从插件根目录执行以下 CPU 准备步骤。预编译打点内核使用 arch=3510。每张卡为有限计数器另外预留 128 MiB，以容纳预热及正式请求。

```bash
source csrc/npu/deep_gemm/env.sh
export PYTHONDONTWRITEBYTECODE=1 MAX_JOBS=5
export AFD_MAX_MBT=32768 AFD_MBT=32768 AFD_DG_MERGE_LIMIT=1
export AFD_DG_COMBINE_TRANSPORT=urma AFD_DG_SOURCE_ORDER=interleaved AFD_DG_FFN_PROFILE=0
export AFD_RUN_ROOT="$PWD/runs"
(
  cd csrc/npu/deep_gemm
  python3 setup.py build_ext --inplace
  export DG_JIT_CACHE_DIR="$PWD/build/sync-cache"
  mkdir -p "$DG_JIT_CACHE_DIR"
  python3 -B - <<'PY'
import afd_deep_gemm as dg
for n in (16384, 128, 1, 4096):
    for enabled in (True, False):
        print(dg.precompile(8, 416, n, 6, 5120, 2304, 1, arch=3510, sync_timing=enabled))
PY
)
bash afd_va035_offline.sh build inside
bash recipe/npu/va035/variable/run.sh check
(
  cd recipe/npu/va035/stages/ep8
  python3 -B inputs.py
  python3 -B checks.py
)
```

原始环境的运行时可能复用设备上过期的通信组件。入口为当前进程构造临时目录，用带版本号的文件名重新加载原厂 P253 通信包，内容与安装包逐字节相同。容器 CANN 安装目录保持原样。入口只针对该镜像。独立 JIT 缓存第一次会编译部分形状，需检查正式回放时间窗的写入。可以预先复用同镜像 /opt/deep-build-cache/dg_jit 中已提交的通用内核，保留各自独立构建的 MegaMoE 与异步算子。

八卡连续空闲 300 秒并获得作业锁后运行。异步使用与无打点版相同的 KV 容量。本次沿用上一轮已核验的 runs/calibration-apc.json，每张 A 卡 44656607395 字节。不同硬件和模型配置需要重新校准。单独选择 probe 或 sync 不需要这份文件。

```bash
export STAGE_BASE=$(mktemp -d /dev/shm/dgstages.XXXXXXXX)
cp runs/calibration-apc.json "$STAGE_BASE/"
bash recipe/npu/va035/stages/run.sh all
```

入口还支持 probe、sync 和 async。probe 比较开启计时前后的 BF16 输出、逐专家计数、同卡时间顺序和时间守恒。sync 的原始记录为 sync/sync_0.bin 至 sync/sync_7.bin，分析表在 sync/sync_timing。async 的原始记录为 timing/rank0.bin 至 timing/rank7.bin。按 work 文件中的 first_slots、last_slots 与 F 回执裁剪，使用槽位、序号、层号、行数关联，不能按不同 F 卡的执行次序直接对齐。每一张 F 卡须独立匹配所有 A 任务。只用同一时钟域的差值，不能跨卡或跨 AI CPU 和 AIV 时钟直接相减。工作目录为临时内存盘，运行完成后将结果保存到持久存储。
