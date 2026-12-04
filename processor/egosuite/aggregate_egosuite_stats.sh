#!/usr/bin/env bash
set -euo pipefail

# 手动填写，也可通过前两个命令行参数覆盖；输出目录应选择可写位置。
dataset_root="/mnt/obs/egodata/egosuite_processed/v0/standard"
output_dir=""

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python_bin=${PYTHON_BIN:-python3}

usage() {
    printf '用法：bash %s [standard根目录] [输出目录] [其他汇总选项]\n' "$0"
    printf '可填写脚本顶部的 dataset_root 和 output_dir 后直接运行。\n'
    printf '其他选项：--groups egostandard egostandard_body、--bounds min_max、--dry-run。\n'
}
if [[ ${1:-} == -h || ${1:-} == --help ]]; then
    usage
    exit 0
fi
if [[ $# -gt 0 && $1 != -* ]]; then
    dataset_root=$1
    shift
fi
if [[ $# -gt 0 && $1 != -* ]]; then
    output_dir=$1
    shift
fi
if [[ -z $dataset_root || -z $output_dir ]]; then
    usage >&2
    exit 2
fi
[[ -d $dataset_root ]] || { printf '数据集目录不存在：%s\n' "$dataset_root" >&2; exit 2; }

exec "$python_bin" -B -u "$script_dir/aggregate_egosuite_stats.py" \
    --dataset-root "$dataset_root" --output-dir "$output_dir" "$@"
