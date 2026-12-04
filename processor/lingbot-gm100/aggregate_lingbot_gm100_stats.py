# SPDX-License-Identifier: OpenMDW-1.1
"""按机器人型号汇总 Lingbot-GM100 子集统计，只读取 JSON，不读取轨迹或视频。"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path


# 与 InternData-A1 相同，直接复用输入校验、矩合并、分位数包络和原子写入。
_shared_path = Path(__file__).resolve().parents[1] / "robocoin/aggregate_causal_action_stats.py"
_spec = importlib.util.spec_from_file_location("_lingbot_gm100_stats_common", _shared_path)
_common = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_common)

# meta/info.json 的 robot_type -> standard_v3 中的目录前缀。
ROBOT_TYPES = {
    "agibot_g1": "AgiBotG1__",
    "agilex_cobot_magic": "AgileX__",
    "galaxea_r1pro": "GalaxeaR1Pro__",
}
TEMPLATE_ID = "unified55-xyzw-absolute-gripper-hand-v4"
ROTATION_GROUPS = [[17, 18, 19, 20], [24, 25, 26, 27]]
QUATERNION_LOW = (-1.0, -1.0, -1.0, 0.0)
QUATERNION_HIGH = (1.0, 1.0, 1.0, 1.0)


def discover_robot_groups(dataset_roots, robots=None):
    """按元数据分组并核对目录前缀；重复或嵌套的输入根目录只计一次。"""
    groups = {robot: [] for robot in (ROBOT_TYPES if robots is None else robots)}
    for root in _common.discover_dataset_roots(dataset_roots):
        info = json.loads((root / "meta/info.json").read_text())
        if not isinstance(info, dict):
            raise ValueError(f"{root}: expected a JSON object in meta/info.json")
        robot = info.get("robot_type")
        if not isinstance(robot, str) or robot not in ROBOT_TYPES:
            raise ValueError(f"{root}: unknown robot_type {robot!r}")
        prefix = ROBOT_TYPES[robot]
        if not root.name.startswith(prefix) or len(root.name) == len(prefix):
            raise ValueError(f"{root}: expected dataset name {prefix}<task> for robot_type={robot!r}")
        if robot in groups:
            groups[robot].append(root)
    return groups


def aggregate_statistics(paths, *, bounds="q01_q99"):
    """校验 Unified55 口径，为 w >= 0 的 xyzw 四元数设置固定训练边界。"""
    result = _common.aggregate_statistics(paths, bounds=bounds)
    provenance = result["provenance"]
    if provenance["template_id"] != TEMPLATE_ID:
        raise ValueError(f"Expected template_id={TEMPLATE_ID}, got {provenance['template_id']!r}")
    if provenance["rotation_groups"] != ROTATION_GROUPS:
        raise ValueError("Expected Unified55 xyzw quaternion groups")
    for kind in ("state", "action"):
        stats = result[kind]
        if len(stats["valid"]) != 55:
            raise ValueError(f"{kind}: expected 55 dimensions")
        # 训练模板会选择 w >= 0 的半球；只覆盖边界，实测统计完整保留。
        for group in ROTATION_GROUPS:
            if all(stats["valid"][index] for index in group):
                for index, low, high in zip(group, QUATERNION_LOW, QUATERNION_HIGH):
                    stats["low"][index], stats["high"][index] = low, high
    provenance.update(
        data_source="lingbot-gm100",
        gripper_bounds_policy="same_as_scalar_bounds",
        quaternion_bounds={"low": list(QUATERNION_LOW), "high": list(QUATERNION_HIGH)},
        quaternion_bounds_policy="canonical_xyzw_w_nonnegative",
    )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", nargs="+", type=Path, required=True,
                        help="standard_v3 根目录或单个子数据集目录，可填写多个")
    parser.add_argument("--output-dir", type=Path, required=True, help="按型号输出汇总统计的目录")
    parser.add_argument("--robots", nargs="+", choices=list(ROBOT_TYPES),
                        help="仅处理指定型号，默认处理全部三种")
    parser.add_argument("--bounds", choices=("q01_q99", "min_max"), default="q01_q99",
                        help="标量维度（含夹爪）的统计边界；有效四元数 xyz 为 [-1,1]，w 为 [0,1]")
    parser.add_argument("--dry-run", action="store_true", help="显示输入并验证汇总，不写文件")
    args = parser.parse_args(argv)
    try:
        # 先验证所有已发现子集的身份，再选择型号，避免错误元数据被过滤后掩盖。
        groups = discover_robot_groups(args.dataset_root)
        robots = list(dict.fromkeys(args.robots if args.robots is not None else ROBOT_TYPES))
        outputs = {robot: args.output_dir / f"stats_lingbot_gm100_{robot}.json" for robot in robots}
        inputs = {(root / _common.STATS_RELATIVE_PATH).resolve()
                  for roots in groups.values() for root in roots}
        if any(output.resolve() in inputs for output in outputs.values()):
            raise ValueError("Output must not overwrite per-dataset statistics")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))

    success, skipped, failed = 0, 0, []
    for robot in robots:
        roots, output = groups[robot], outputs[robot]
        print(f"\n{robot}: {len(roots)} 个子数据集 -> {output}", flush=True)
        if not roots:
            print("跳过：没有匹配的子数据集。", flush=True)
            skipped += 1
            continue
        paths = [root / _common.STATS_RELATIVE_PATH for root in roots]
        try:
            missing = []
            for path in paths:
                exists = path.is_file()
                if args.dry_run:
                    print(f"  {'存在' if exists else '缺少'}: {path}", flush=True)
                if not exists:
                    missing.append(str(path))
            if missing:
                raise FileNotFoundError("Missing per-dataset statistics:\n" + "\n".join(missing))
            result = aggregate_statistics(paths, bounds=args.bounds)
            result["provenance"].update(robot_type=robot, embodiment=robot, dataset_count=len(roots))
            if not args.dry_run:
                _common.save_statistics(result, output)
            provenance = result["provenance"]
            print(f"{'验证通过' if args.dry_run else '汇总成功'}: blocks={provenance['blocks']}; "
                  f"partial={provenance['partial']}", flush=True)
            success += 1
        except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError) as error:
            print(f"汇总失败 {robot}: {error}", file=sys.stderr, flush=True)
            failed.append(robot)

    print(f"\n{'预览结束' if args.dry_run else '结束'}：成功 {success}，未匹配 {skipped}，失败 {len(failed)}。",
          flush=True)
    print("q01/q99 是子集分位数的包络，不是全量总体分位数；夹爪沿用所选统计边界。", flush=True)
    if failed:
        print("失败型号：" + ", ".join(failed), file=sys.stderr, flush=True)
    return 1 if failed or success == 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
