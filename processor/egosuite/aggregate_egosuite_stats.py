# SPDX-License-Identifier: OpenMDW-1.1
"""按 EgoStandard / EgoStandard-body 分组汇总 EgoSuite 的 55D 训练统计。"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path


_shared_path = Path(__file__).resolve().parents[1] / "robocoin/aggregate_causal_action_stats.py"
_spec = importlib.util.spec_from_file_location("_egosuite_stats_common", _shared_path)
_common = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_common)

# robot_type 在样例中为空；使用明确的来源前缀，避免混合不同坐标原点的数据。
SOURCE_GROUPS = {"EgoStandard": "egostandard", "EgoStandard-body": "egostandard_body"}
TEMPLATE_ID = "unified55-xyzw-absolute-gripper-hand-v4"
ROTATION_GROUPS = [[17, 18, 19, 20], [24, 25, 26, 27]]


def discover_source_groups(dataset_roots, groups=None):
    """按完整目录前缀分组；存在 custom.source 时交叉核对，不要求 robot_type。"""
    result = {group: [] for group in (SOURCE_GROUPS.values() if groups is None else groups)}
    for root in _common.discover_dataset_roots(dataset_roots):
        prefix, separator, task = root.name.partition("__")
        if prefix not in SOURCE_GROUPS or not separator or not task:
            raise ValueError(f"{root}: expected EgoStandard__<task> or EgoStandard-body__<task>")
        info = json.loads((root / "meta/info.json").read_text())
        if not isinstance(info, dict):
            raise ValueError(f"{root}: expected a JSON object in meta/info.json")
        custom = info.get("custom", {})
        if not isinstance(custom, dict):
            raise ValueError(f"{root}: expected custom to be a JSON object")
        if "source" in custom:
            source = custom["source"]
            if not isinstance(source, str) or source.split("/", 1)[0] != prefix:
                raise ValueError(f"{root}: custom.source {source!r} conflicts with directory prefix {prefix!r}")
        group = SOURCE_GROUPS[prefix]
        if group in result:
            result[group].append(root)
    return result


def aggregate_statistics(paths, *, bounds="q01_q99"):
    """复用通用合并；四元数四维为 [-1,1]，夹爪使用所选统计边界。"""
    result = _common.aggregate_statistics(paths, bounds=bounds)
    provenance = result["provenance"]
    if provenance["template_id"] != TEMPLATE_ID:
        raise ValueError(f"Expected template_id={TEMPLATE_ID}, got {provenance['template_id']!r}")
    if provenance["rotation_groups"] != ROTATION_GROUPS:
        raise ValueError("Expected Unified55 xyzw quaternion groups")
    for kind in ("state", "action"):
        if len(result[kind]["valid"]) != 55:
            raise ValueError(f"{kind}: expected 55 dimensions")
    provenance.update(data_source="egosuite", gripper_bounds_policy="same_as_scalar_bounds")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", nargs="+", type=Path, required=True,
                        help="standard 根目录或子数据集目录，可填写多个")
    parser.add_argument("--output-dir", type=Path, required=True, help="按来源组输出汇总统计的目录")
    parser.add_argument("--groups", nargs="+", choices=list(SOURCE_GROUPS.values()),
                        help="仅处理指定来源组，默认处理两组")
    parser.add_argument("--bounds", choices=("q01_q99", "min_max"), default="q01_q99",
                        help="标量维度（含夹爪）的统计边界；有效四元数四维固定为 [-1,1]")
    parser.add_argument("--dry-run", action="store_true", help="显示输入并验证汇总，不写文件")
    args = parser.parse_args(argv)
    try:
        discovered = discover_source_groups(args.dataset_root)
        groups = list(dict.fromkeys(args.groups if args.groups is not None else SOURCE_GROUPS.values()))
        outputs = {group: args.output_dir / f"stats_egosuite_{group}.json" for group in groups}
        inputs = {(root / _common.STATS_RELATIVE_PATH).resolve()
                  for roots in discovered.values() for root in roots}
        if any(output.resolve() in inputs for output in outputs.values()):
            raise ValueError("Output must not overwrite per-dataset statistics")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))

    success, skipped, failed = 0, 0, []
    for group in groups:
        roots, output = discovered[group], outputs[group]
        print(f"\n{group}: {len(roots)} 个子数据集 -> {output}", flush=True)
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
            result["provenance"].update(
                source_group=next(prefix for prefix, key in SOURCE_GROUPS.items() if key == group),
                embodiment=group, dataset_count=len(roots),
            )
            if not args.dry_run:
                _common.save_statistics(result, output)
            provenance = result["provenance"]
            print(f"{'验证通过' if args.dry_run else '汇总成功'}: blocks={provenance['blocks']}; "
                  f"partial={provenance['partial']}", flush=True)
            success += 1
        except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError, AttributeError) as error:
            print(f"汇总失败 {group}: {error}", file=sys.stderr, flush=True)
            failed.append(group)

    print(f"\n{'预览结束' if args.dry_run else '结束'}：成功 {success}，未匹配 {skipped}，失败 {len(failed)}。",
          flush=True)
    print("q01/q99 是子集分位数的包络，不是全量总体分位数；有效四元数四维均使用 [-1,1]。", flush=True)
    if failed:
        print("失败来源组：" + ", ".join(failed), file=sys.stderr, flush=True)
    return 1 if failed or success == 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
