# EgoSuite 按来源汇总训练统计

先为每个子数据集计算 55D 的 `meta/causal_action_stats.json`，再运行本脚本。
只读取目录及小 JSON，复用 RoboCOIN 的统计合并，不读取 Parquet 或视频，不修改子集统计。

## 使用

在 `data-cleaning` 目录执行，依赖只有 NumPy：

```bash
python3 -m pip install -r processor/egosuite/requirements.txt

# 验证输入和统计兼容性，不创建输出目录或写文件。
bash processor/egosuite/aggregate_egosuite_stats.sh \
  /mnt/obs/egodata/egosuite_processed/v0/standard \
  /path/to/training_statistics --dry-run

# 验证通过后正式汇总。
bash processor/egosuite/aggregate_egosuite_stats.sh \
  /mnt/obs/egodata/egosuite_processed/v0/standard \
  /path/to/training_statistics
```

Bash 顶部的 `dataset_root` 预填样例路径，`output_dir` 需手动填写，
也可用前两个位置参数覆盖；`PYTHON_BIN` 指定解释器。
在另一台机器执行时指定其实际数据路径，并保留依赖的
`processor/robocoin/aggregate_causal_action_stats.py`。

只选择部分来源或使用极值边界：

```bash
bash processor/egosuite/aggregate_egosuite_stats.sh \
  /path/to/standard /path/to/training_statistics \
  --groups egostandard_body --bounds min_max
```

Python 入口允许多个根目录或直接指定子数据集目录：

```bash
python3 -B processor/egosuite/aggregate_egosuite_stats.py \
  --dataset-root /path/to/standard/EgoStandard__task_a \
                 /path/to/standard/EgoStandard__task_b \
  --output-dir /path/to/training_statistics
```

## 分组

样例的 `robot_type` 为空，按子数据集目录名中 `__` 前的完整来源名分组：

| 目录前缀 | `--groups` | 输出文件 |
| --- | --- | --- |
| `EgoStandard__` | `egostandard` | `stats_egosuite_egostandard.json` |
| `EgoStandard-body__` | `egostandard_body` | `stats_egosuite_egostandard_body.json` |

样例元数据将两类数据的坐标原点分别描述为头部和骨盆，因此保持两份来源统计。
存在 `meta/info.json` 的 `custom.source` 时，会核对其第一个路径分量是否与目录前缀一致。
不要求 `robot_type`，也不要求任务名或目录深度固定；目录名需保留上述前缀和非空任务名。
递归发现 `meta/info.json` 后停止向下遍历，不扫描 data/videos；重叠的输入根目录去重。
未知前缀或冲突的来源元数据会在写入前报错，即使对应来源未被 `--groups` 选择。
来源组按实际发现的子集汇总，数量记录在 `provenance.dataset_count`，不硬编码完整集数量。

## 合并与失败处理

沿用 [通用合并规则](aggregate_causal_action_stats.md)：

- 按每维 `valid_counts` 合并均值和总体标准差，累加计数，合并实测极值。
- `q01=min(子集 q01)`、`q99=max(子集 q99)`，是包络，不是总体分位数。
- `low/high` 默认使用上述包络，`--bounds min_max` 改用极值。
- 有效 xyzw 四元数固定 `low=[-1,-1,-1,-1]`、`high=[1,1,1,1]`，两种模式均适用。
- 夹爪与其他标量维度使用所选统计边界；不裁剪数据，实测统计保持原值。
- 全部无效的维度保持零值和 `valid=false`。

仅接受 55D、`unified55-xyzw-absolute-gripper-hand-v4` 模板及对应 xyzw 四元数组的
直接计算统计（exact/reservoir，`std_ddof=0`）。同一来源内的窗口、读取列、偏移、
划分等统计口径必须一致，禁止重复源数据和已经汇总的输入。
源数据 provenance 中的路径用于追溯和查重，不要求其在当前机器存在。

缺文件或统计不兼容时，该来源失败，保留已有输出，继续处理另一来源，最后返回非零退出码。
无匹配子集的来源会跳过，全部未匹配也返回非零退出码；未选择来源的统计文件不参与验证。
`--dry-run` 同样检查输入和统计兼容性，始终不写文件。
任意子集 `partial=true` 会传递到汇总结果并打印；各份输出成功后才原子替换。
禁止输出覆盖已发现子集的统计文件；不会修改训练配置。
输出 provenance 记录 `data_source=egosuite`、`source_group`、`embodiment`、
`dataset_count`、输入路径、各子集的 provenance 和边界策略。

验证：

```bash
python3 -B -m unittest discover -s processor/egosuite -p 'test_*.py' -v
```
