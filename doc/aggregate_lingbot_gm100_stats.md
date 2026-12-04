# Lingbot-GM100 按机器人型号汇总统计量

先在每个子数据集生成 55D 的 `meta/causal_action_stats.json`，再按机型汇总。
脚本只读取这些统计文件和 `meta/info.json`，不读取轨迹或视频，不修改子集统计。
数据自带的 `meta/stats.json` 不能代替 `causal_action_stats.json`。

## 使用

在 `data-cleaning` 目录执行，Python 环境只需 NumPy：

```bash
python3 -m pip install -r processor/lingbot-gm100/requirements.txt

# 先验证三个型号的所有输入和统计口径，不创建输出目录或写文件。
bash processor/lingbot-gm100/aggregate_lingbot_gm100_stats.sh \
  /mnt/obs/egodata/Pretrain/Lingbot-GM100/standard_v3 \
  /path/to/training_statistics --dry-run

# 正式汇总，输出目录需可写。
bash processor/lingbot-gm100/aggregate_lingbot_gm100_stats.sh \
  /mnt/obs/egodata/Pretrain/Lingbot-GM100/standard_v3 \
  /path/to/training_statistics
```

支持在 Bash 顶部填写 `dataset_root` 和 `output_dir` 后不带参数运行，
或通过前两个位置参数覆盖。`PYTHON_BIN=/path/to/python` 可指定解释器。
在另一台机器执行时指定那台机器的数据路径；保留 `processor/robocoin/aggregate_causal_action_stats.py`，
因为 Lingbot 入口会直接复用其中的通用实现。

只处理部分型号或使用极值边界：

```bash
bash processor/lingbot-gm100/aggregate_lingbot_gm100_stats.sh \
  /path/to/standard_v3 /path/to/training_statistics \
  --robots agibot_g1 galaxea_r1pro --bounds min_max
```

Python 入口支持多个根目录，也可直接传入若干子数据集目录：

```bash
python3 -B processor/lingbot-gm100/aggregate_lingbot_gm100_stats.py \
  --dataset-root /path/to/standard_v3/AgiBotG1__BM-001 \
                 /path/to/standard_v3/AgiBotG1__BM-002 \
  --output-dir /path/to/training_statistics --robots agibot_g1
```

## 分组与输出

递归发现带 `meta/info.json` 的子数据集后停止向下扫描，避免遍历 data/videos。
输入目录重复或包含另一个输入目录时，同一子集只计一次。
以 `robot_type` 为分组依据，同时要求子数据集目录名使用对应前缀且有非空任务名。
未知型号或前缀冲突会在写入前报错；即使该子集不在 `--robots` 选择范围内也会检查身份。

| 目录前缀 | `robot_type` / `--robots` | 输出文件 |
| --- | --- | --- |
| `AgiBotG1__` | `agibot_g1` | `stats_lingbot_gm100_agibot_g1.json` |
| `AgileX__` | `agilex_cobot_magic` | `stats_lingbot_gm100_agilex_cobot_magic.json` |
| `GalaxeaR1Pro__` | `galaxea_r1pro` | `stats_lingbot_gm100_galaxea_r1pro.json` |

`standard_v3` 当前每种型号有 100 个子集。脚本按实际发现的子集汇总，不硬编码数量，
因此只传一个子集目录时会汇总该子集；每份输出的 `provenance.dataset_count` 记录实际数量。

## 合并规则与失败处理

复用 [RoboCOIN 汇总规则](aggregate_causal_action_stats.md)：

- `count/valid_counts` 累加，`mean/std` 按每维有效样本数合并，包含子集之间的均值差。
- `min/max` 取有效子集的极值；全部无效的维度为零，`valid=false`。
- `q01=min(子集 q01)`、`q99=max(子集 q99)`，结果是分位数包络，不是总体分位数。
- 默认 `low/high` 取上述包络；`--bounds min_max` 改用实测极值。
- 有效四元数按 xyzw 设置 `low=[-1,-1,-1,0]`、`high=[1,1,1,1]`；实测统计保持原值。
- 夹爪随其他标量维度使用所选统计边界，不强制设为 `[0,1]`，不裁剪原始数据。

四元数边界对应训练模板选择 `w >= 0` 半球后的表示，state/action 的左右两组均应用，
与 `--bounds` 无关。全部无效的四元数组保持 `low=high=[0,0,0,0]`。
汇总脚本只设置训练边界，不对输入统计做四元数符号变换。

仅接受 `unified55-xyzw-absolute-gripper-hand-v4` 模板、55D、Unified55 xyzw 四元数组的
直接计算结果（`exact` 或 `reservoir`，总体标准差 `std_ddof=0`）。
同一型号内的模板、窗口、读取列、动作偏移和划分等统计口径必须一致。
输入统计 provenance 中的源数据路径用于追溯和查重，不要求路径在当前机器存在。

缺少文件、统计口径不兼容或源数据重复时，该型号失败，保留它已有的输出，
继续处理其他型号；最终返回非零退出码并列出失败型号。
未匹配的型号会跳过，全部未匹配也返回非零退出码。
`--dry-run` 同样读取并验证统计，不只是列文件；未选择型号的统计文件不参与验证。
任意输入 `partial=true` 会传递到汇总结果并打印，表示包含不完整统计。

每种型号验证和合并成功后才原子替换对应输出，禁止输出覆盖任何已发现子集的统计文件。
输出保留输入路径、原始 provenance，并记录 `data_source=lingbot-gm100`、
`robot_type`、`embodiment`、`dataset_count` 和夹爪边界策略。
`quaternion_bounds` 用 `low/high` 四维数组记录上述 xyzw 边界，
`quaternion_bounds_policy=canonical_xyzw_w_nonnegative` 标记其半球约定。
训练配置需自行引用输出文件。失败或跳过的型号可能保留旧文件，请以本轮结束摘要为准。

验证：

```bash
python3 -B -m unittest discover -s processor/lingbot-gm100 -p 'test_*.py' -v
```
