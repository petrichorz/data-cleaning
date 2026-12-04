"""验证全部 EgoSuite 子集统一合并、统计边界和失败时的文件保留。"""

from contextlib import redirect_stderr, redirect_stdout
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

import aggregate_egosuite_stats as aggregator


class EgoSuiteAggregateTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def source(self, name="EgoStandard__task_a", *, samples=(0.2, 0.4, 0.6),
               partial=False, right_valid=True, quaternion_w=1.0):
        path = self.root / "datasets" / name / "meta/causal_action_stats.json"
        path.parent.mkdir(parents=True)
        prefix = path.parent.parent.name.partition("__")[0]
        (path.parent / "info.json").write_text(json.dumps({
            "robot_type": None, "custom": {"source": f"{prefix}/mcap/task"},
        }))
        n = len(samples)
        records = {}
        for kind, shift in (("state", 0.0), ("action", 0.125)):
            values = np.zeros((n, 55))
            masks = np.zeros((n, 55), dtype=bool)
            values[:, 14] = values[:, 28] = np.asarray(samples) + shift
            values[:, 17:21] = [0.0, 0.0, 0.0, quaternion_w]
            masks[:, [14, 17, 18, 19, 20, 28]] = True
            if right_valid:
                values[:, 24:28] = [0.0, 0.0, 0.0, quaternion_w]
                values[:, 29] = np.asarray(samples) + shift
                masks[:, [24, 25, 26, 27, 29]] = True
            stats = {}
            for key, fn in (
                ("min", np.min), ("max", np.max), ("mean", np.mean), ("std", np.std),
                ("q01", lambda x: np.quantile(x, 0.01)),
                ("q99", lambda x: np.quantile(x, 0.99)),
            ):
                stats[key] = [float(fn(values[masks[:, d], d])) if masks[:, d].any() else 0.0
                              for d in range(55)]
            stats.update(valid=masks.any(0).tolist(), valid_counts=masks.sum(0).tolist(), count=[n],
                         low=stats["q01"].copy(), high=stats["q99"].copy())
            records[kind] = stats
        records["provenance"] = dict(
            kind="fitted", method="exact", std_ddof=0, template_id=aggregator.TEMPLATE_ID,
            geometry={"action_chunk_size": 32}, population="all_valid_single_block_starts",
            start_stride=1, rotation_groups=copy.deepcopy(aggregator.ROTATION_GROUPS),
            columns={"target": "action_unified", "target_offset": 0},
            dataset_root=str(path.parent.parent), partial=partial, blocks=n, available_blocks=n,
        )
        path.write_text(json.dumps(records))
        return path

    def run_main(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = aggregator.main(list(map(str, args)))
        return code, stdout.getvalue(), stderr.getvalue()

    def test_moments_masks_envelope_and_scalar_bounds(self):
        first, second = (-0.15, 0.2, 1.136), (0.3, 0.8)
        a = self.source(samples=first)
        b = self.source("EgoStandard__task_b", samples=second, partial=True)
        before = [p.read_bytes() for p in (a, b)]
        for bounds in ("q01_q99", "min_max"):
            result = aggregator.aggregate_statistics([a, b], bounds=bounds)
            for kind, shift in (("state", 0.0), ("action", 0.125)):
                stats = result[kind]
                population = np.array(first + second) + shift
                for index in (14, 28):
                    self.assertEqual(stats["valid_counts"][index], 5)
                    for metric, fn in (("min", np.min), ("max", np.max), ("mean", np.mean), ("std", np.std)):
                        self.assertAlmostEqual(stats[metric][index], float(fn(population)))
                    q01 = min(np.quantile(first, 0.01), np.quantile(second, 0.01)) + shift
                    q99 = max(np.quantile(first, 0.99), np.quantile(second, 0.99)) + shift
                    self.assertAlmostEqual(stats["q01"][index], q01)
                    self.assertAlmostEqual(stats["q99"][index], q99)
                    expected = (population.min(), population.max()) if bounds == "min_max" else (q01, q99)
                    np.testing.assert_allclose([stats["low"][index], stats["high"][index]], expected)
                self.assertEqual(stats["count"], [5])
                self.assertFalse(stats["valid"][0])
                self.assertEqual(stats["low"][0], 0)
                self.assertEqual(stats["high"][0], 0)
            self.assertTrue(result["provenance"]["partial"])
            self.assertEqual(result["provenance"]["data_source"], "egosuite")
            self.assertEqual(result["provenance"]["blocks"], 5)
        self.assertEqual(before, [p.read_bytes() for p in (a, b)])

    def test_quaternion_bounds_keep_all_four_components_minus_one_to_one(self):
        path = self.source(quaternion_w=-1.0, right_valid=False)
        for bounds in ("q01_q99", "min_max"):
            result = aggregator.aggregate_statistics([path], bounds=bounds)
            for kind in ("state", "action"):
                stats = result[kind]
                self.assertEqual(stats["low"][17:21], [-1.0] * 4)
                self.assertEqual(stats["high"][17:21], [1.0] * 4)
                self.assertEqual(stats["min"][20], -1.0)
                self.assertEqual(stats["low"][24:28], [0.0] * 4)
                self.assertEqual(stats["high"][24:28], [0.0] * 4)
                self.assertEqual(stats["valid"][24:28], [False] * 4)
            self.assertEqual(result["provenance"]["quaternion_bounds"], [-1, 1])

    def test_nested_discovery_includes_both_prefixes_and_deduplicates(self):
        a = self.source("package/EgoStandard__same_task")
        b = self.source("package/nested/EgoStandard-body__same_task")
        # 兼容没有 custom.source / robot_type 的元数据。
        (a.parent / "info.json").write_text("{}")
        roots = aggregator.discover_dataset_roots([self.root / "datasets", a.parent.parent])
        self.assertCountEqual(roots, [a.parent.parent, b.parent.parent])

    def test_cli_merges_both_prefixes_into_one_file_and_preserves_inputs(self):
        paths = [self.source(samples=(1.0, 3.0)), self.source("EgoStandard__task_b", samples=(5.0,)),
                 self.source("EgoStandard-body__task_a", samples=(100.0,))]
        before = [p.read_bytes() for p in paths]
        output = self.root / "statistics"
        code, _, errors = self.run_main("--dataset-root", self.root / "datasets", "--output-dir", output)
        self.assertEqual(code, 0, errors)
        self.assertEqual([p.name for p in output.glob("*.json")], ["stats_egosuite.json"])
        data = json.loads((output / "stats_egosuite.json").read_text())
        for kind, shift in (("state", 0.0), ("action", 0.125)):
            population = np.array([1.0, 3.0, 5.0, 100.0]) + shift
            self.assertAlmostEqual(data[kind]["mean"][14], population.mean())
            self.assertAlmostEqual(data[kind]["std"][14], population.std())
            self.assertEqual(data[kind]["count"], [4])
            self.assertEqual(data[kind]["low"][17:21], [-1.0] * 4)
            self.assertEqual(data[kind]["low"][24:28], [-1.0] * 4)
        self.assertEqual(data["provenance"]["embodiment"], "egosuite")
        self.assertEqual(data["provenance"]["dataset_count"], 3)
        self.assertEqual(len(data["provenance"]["input_statistics"]), 3)
        self.assertNotIn("source_group", data["provenance"])
        self.assertEqual(before, [p.read_bytes() for p in paths])

    def test_any_bad_subset_preserves_existing_combined_output(self):
        self.source()
        self.source("EgoStandard__task_b")
        bad = self.source("EgoStandard-body__task_a")
        record = json.loads(bad.read_text())
        record["provenance"]["columns"]["target_offset"] = 1
        output = self.root / "statistics"
        output.mkdir()
        old_output = output / "stats_egosuite.json"
        old_output.write_bytes(b"previous complete statistics")
        for text, error in ((None, "Missing per-dataset statistics"), ("{invalid", "汇总失败 egosuite"),
                            ('{"provenance": null}', "汇总失败 egosuite"), (json.dumps(record), "columns")):
            with self.subTest(error=error, text=text):
                if text is None:
                    bad.unlink()
                else:
                    bad.write_text(text)
                code, _, errors = self.run_main("--dataset-root", self.root / "datasets", "--output-dir", output)
                self.assertEqual(code, 1)
                self.assertIn(error, errors)
                self.assertEqual(old_output.read_bytes(), b"previous complete statistics")
                self.assertEqual([p.name for p in output.glob("*.json")], ["stats_egosuite.json"])

    def test_dry_run_validates_and_creates_no_output(self):
        path = self.source()
        other = self.source("EgoStandard-body__task_a")
        output = self.root / "not created"
        args = ("--dataset-root", self.root / "datasets", "--output-dir", output, "--dry-run")
        code, stdout, errors = self.run_main(*args)
        self.assertEqual(code, 0, errors)
        self.assertIn(str(path), stdout)
        self.assertIn(str(other), stdout)
        self.assertIn("验证通过", stdout)
        self.assertFalse(output.exists())
        other.write_text("{}")
        self.assertEqual(self.run_main(*args)[0], 1)
        other.unlink()
        self.assertEqual(self.run_main(*args)[0], 1)
        self.assertFalse(output.exists())

    def test_multiple_roots_and_overlapping_inputs_merge_once(self):
        a = self.source(samples=(1.0, 3.0))
        b = self.source("EgoStandard-body__task_a", samples=(5.0,))
        output = self.root / "statistics"
        code, stdout, errors = self.run_main("--dataset-root", self.root / "datasets", a.parent.parent,
                                           b.parent.parent, "--output-dir", output)
        self.assertEqual(code, 0, errors)
        self.assertEqual(stdout.count("汇总成功"), 1)
        self.assertEqual(len(list(output.glob("*.json"))), 1)
        data = json.loads((output / "stats_egosuite.json").read_text())
        self.assertEqual(data["provenance"]["dataset_count"], 2)
        self.assertEqual(data["state"]["count"], [3])
        self.assertEqual(data["state"]["mean"][14], 3.0)

    def test_missing_or_empty_dataset_root_fails(self):
        output = self.root / "statistics"
        empty = self.root / "empty"
        empty.mkdir()
        for root in (self.root / "absent", empty):
            with self.assertRaises(SystemExit) as context:
                self.run_main("--dataset-root", root, "--output-dir", output)
            self.assertEqual(context.exception.code, 2)
            self.assertFalse(output.exists())

    def test_invalid_names_or_metadata_fail(self):
        cases = (("Unknown__task", {}), ("EgoStandard__", {}),
                 ("EgoStandard__task", {"custom": {"source": "EgoStandard-body/mcap/task"}}),
                 ("EgoStandard__task", {"custom": {"source": None}}),
                 ("EgoStandard__task", {"custom": []}), ("EgoStandard__task", []))
        output = self.root / "statistics"
        for index, (name, info) in enumerate(cases):
            with self.subTest(info=info, name=name):
                path = self.source(f"case_{index}/{name}")
                (path.parent / "info.json").write_text(json.dumps(info))
                with self.assertRaises(SystemExit) as context:
                    self.run_main("--dataset-root", path.parent.parent, "--output-dir", output)
                self.assertEqual(context.exception.code, 2)
                self.assertFalse(output.exists())

    def test_rejects_wrong_template_width_rotation_and_preaggregated_input(self):
        path = self.source()
        original = json.loads(path.read_text())
        for key, value, error in (("template_id", "legacy", "template_id"),
                                   ("rotation_groups", [], "quaternion"),
                                   ("method", "source_quantile_envelope", "directly fitted")):
            record = copy.deepcopy(original)
            record["provenance"][key] = value
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, error):
                aggregator.aggregate_statistics([path])
        record = copy.deepcopy(original)
        for kind in ("state", "action"):
            for key, value in record[kind].items():
                if len(value) == 55:
                    record[kind][key] = value[:-1]
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "55 dimensions"):
            aggregator.aggregate_statistics([path])

    def test_other_machine_source_paths_do_not_need_to_exist(self):
        path = self.source()
        record = json.loads(path.read_text())
        source_root = "/other-machine/egosuite/EgoStandard__task_a"
        record["provenance"]["dataset_root"] = source_root
        record["provenance"]["method"] = "reservoir"
        path.write_text(json.dumps(record))
        result = aggregator.aggregate_statistics([path])
        self.assertEqual(result["provenance"]["dataset_roots"], [source_root])

    def test_output_cannot_alias_source_statistics(self):
        self.source()
        other = self.source("EgoStandard-body__task_a")
        before = other.read_bytes()
        output = self.root / "statistics"
        output.mkdir()
        alias = output / "stats_egosuite.json"
        alias.symlink_to(other)
        with self.assertRaises(SystemExit) as context:
            self.run_main("--dataset-root", self.root / "datasets", "--output-dir", output)
        self.assertEqual(context.exception.code, 2)
        self.assertTrue(alias.is_symlink())
        self.assertEqual(before, other.read_bytes())

    def test_bash_entry_from_other_directory_with_spaces(self):
        path = self.source("EgoStandard__task with spaces")
        output = self.root / "statistics with spaces"
        script = Path(aggregator.__file__).with_suffix(".sh")
        options = dict(cwd=self.root, env={**os.environ, "PYTHON_BIN": sys.executable},
                       text=True, capture_output=True)
        result = subprocess.run(["bash", str(script), str(path.parent.parent), str(output),
                                 "--bounds", "min_max"], **options)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        data = json.loads((output / "stats_egosuite.json").read_text())
        self.assertAlmostEqual(data["state"]["low"][28], 0.2)
        self.assertAlmostEqual(data["state"]["high"][28], 0.6)
        self.assertEqual(subprocess.run(["bash", str(script), "--help"], **options).returncode, 0)
        self.assertEqual(subprocess.run(["bash", str(script)], **options).returncode, 2)


if __name__ == "__main__":
    unittest.main()
