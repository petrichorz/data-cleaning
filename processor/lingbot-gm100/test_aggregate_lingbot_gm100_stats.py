"""验证机型隔离、实测边界、输入口径和失败时的输出保留。"""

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

import aggregate_lingbot_gm100_stats as aggregator


class LingbotAggregateTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def source(self, name="AgiBotG1__BM-001", *, robot_type="agibot_g1",
               samples=(0.2, 0.4, 0.6), right=None, partial=False, action_gripper_valid=True):
        """从原始样本计算 55D 子集统计，让期望值独立于合并实现。"""
        path = self.root / "datasets" / name / "meta/causal_action_stats.json"
        path.parent.mkdir(parents=True)
        (path.parent / "info.json").write_text(json.dumps({"robot_type": robot_type}))
        n = len(samples)
        records = {}
        for kind, shift in (("state", 0.0), ("action", 0.125)):
            values = np.full((n, 55), 1e9)
            masks = np.zeros((n, 55), dtype=bool)
            values[:, 0] = values[:, 28] = np.asarray(samples) + shift
            values[:, 17:21] = [0.0, 0.0, 0.0, 1.0]
            masks[:, [0, 17, 18, 19, 20, 28]] = True
            if kind == "action" and not action_gripper_valid:
                masks[:, 28] = False
            if right is not None:
                values[:, 29] = np.asarray(right) + shift
                values[:, 24:28] = [0.0, 0.0, 0.0, 1.0]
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

    def test_moments_envelope_and_grippers_use_measured_bounds(self):
        first, second = (-0.15, 0.2, 1.136), (0.3, 0.8)
        a = self.source(samples=first)
        b = self.source("AgiBotG1__BM-002", samples=second, partial=True)
        before = [p.read_bytes() for p in (a, b)]
        for bounds in ("q01_q99", "min_max"):
            result = aggregator.aggregate_statistics([a, b], bounds=bounds)
            for kind, shift in (("state", 0.0), ("action", 0.125)):
                stats = result[kind]
                population = np.array(first + second) + shift
                for index in (0, 28):
                    self.assertEqual(stats["valid_counts"][index], 5)
                    for metric, fn in (("mean", np.mean), ("std", np.std), ("min", np.min), ("max", np.max)):
                        self.assertAlmostEqual(stats[metric][index], float(fn(population)))
                    q01 = min(np.quantile(first, 0.01), np.quantile(second, 0.01)) + shift
                    q99 = max(np.quantile(first, 0.99), np.quantile(second, 0.99)) + shift
                    self.assertAlmostEqual(stats["q01"][index], q01)
                    self.assertAlmostEqual(stats["q99"][index], q99)
                    expected = (population.min(), population.max()) if bounds == "min_max" else (q01, q99)
                    np.testing.assert_allclose([stats["low"][index], stats["high"][index]], expected)
                self.assertEqual(stats["count"], [5])
                self.assertEqual(stats["low"][17:21], [-1.0, -1.0, -1.0, 0.0])
                self.assertEqual(stats["high"][17:21], [1.0] * 4)
                self.assertEqual(stats["valid"][24:28], [False] * 4)
                self.assertEqual(stats["low"][24:28], [0.0] * 4)
                self.assertEqual(stats["high"][24:28], [0.0] * 4)
                self.assertFalse(stats["valid"][29])
                for metric in ("low", "high", "min", "max", "mean", "std", "valid_counts"):
                    self.assertEqual(stats[metric][29], 0)
            self.assertTrue(result["provenance"]["partial"])
            self.assertEqual(result["provenance"]["blocks"], 5)
            self.assertEqual(result["provenance"]["data_source"], "lingbot-gm100")
            self.assertEqual(result["provenance"]["gripper_bounds_policy"], "same_as_scalar_bounds")
        self.assertEqual(before, [p.read_bytes() for p in (a, b)])

    def test_quaternion_bounds_use_nonnegative_w_for_both_sides(self):
        path = self.source(right=(0.4, 0.6, 0.8))
        original = json.loads(path.read_text())
        for bounds in ("q01_q99", "min_max"):
            with self.subTest(bounds=bounds):
                result = aggregator.aggregate_statistics([path], bounds=bounds)
                for kind in ("state", "action"):
                    stats = result[kind]
                    for group in aggregator.ROTATION_GROUPS:
                        self.assertEqual([stats["low"][i] for i in group], [-1.0, -1.0, -1.0, 0.0])
                        self.assertEqual([stats["high"][i] for i in group], [1.0] * 4)
                        for metric in ("min", "max", "mean", "std", "q01", "q99", "valid_counts", "valid"):
                            self.assertEqual([stats[metric][i] for i in group],
                                             [original[kind][metric][i] for i in group])
                provenance = result["provenance"]
                self.assertEqual(provenance["quaternion_bounds"],
                                 {"low": [-1.0, -1.0, -1.0, 0.0], "high": [1.0] * 4})
                self.assertEqual(provenance["quaternion_bounds_policy"], "canonical_xyzw_w_nonnegative")
        self.assertEqual(original, json.loads(path.read_text()))

    def test_state_action_masks_are_independent(self):
        path = self.source(right=(0.4, 0.6, 0.8), action_gripper_valid=False)
        result = aggregator.aggregate_statistics([path])
        self.assertEqual(result["state"]["valid"][28:30], [True, True])
        self.assertEqual(result["action"]["valid"][28:30], [False, True])
        self.assertEqual(result["action"]["low"][28], 0)
        self.assertEqual(result["action"]["valid_counts"][28:30], [0, 3])
        self.assertEqual(result["action"]["high"][24:28], [1.0] * 4)

    def test_nested_discovery_deduplicates_and_selects_robots(self):
        a = self.source("package/AgiBotG1__BM-001")
        b = self.source("another/package/AgileX__BM-001", robot_type="agilex_cobot_magic")
        groups = aggregator.discover_robot_groups([self.root / "datasets", a.parent.parent])
        self.assertEqual(groups["agibot_g1"], [a.parent.parent])
        self.assertEqual(groups["agilex_cobot_magic"], [b.parent.parent])
        self.assertEqual(groups["galaxea_r1pro"], [])
        selected = aggregator.discover_robot_groups([self.root / "datasets"], ["agilex_cobot_magic"])
        self.assertEqual(selected, {"agilex_cobot_magic": [b.parent.parent]})

    def test_cli_keeps_three_robots_separate_and_records_members(self):
        inputs = [self.source(samples=(1.0, 3.0)), self.source("AgiBotG1__BM-002", samples=(5.0,))]
        inputs.append(self.source("AgileX__BM-001", robot_type="agilex_cobot_magic", samples=(100.0,)))
        inputs.append(self.source("GalaxeaR1Pro__BM-001", robot_type="galaxea_r1pro", samples=(-20.0,)))
        before = [p.read_bytes() for p in inputs]
        output = self.root / "statistics"
        code, _, errors = self.run_main("--dataset-root", self.root / "datasets", "--output-dir", output)
        self.assertEqual(code, 0, errors)
        self.assertEqual(len(list(output.glob("*.json"))), 3)
        for robot, expected, count in (("agibot_g1", 3.0, 2), ("agilex_cobot_magic", 100.0, 1),
                                       ("galaxea_r1pro", -20.0, 1)):
            result = json.loads((output / f"stats_lingbot_gm100_{robot}.json").read_text())
            self.assertEqual(result["state"]["mean"][0], expected)
            provenance = result["provenance"]
            self.assertEqual(provenance["robot_type"], robot)
            self.assertEqual(provenance["embodiment"], robot)
            self.assertEqual(provenance["dataset_count"], count)
            self.assertEqual(len(provenance["input_statistics"]), count)
            self.assertEqual(result["state"]["low"][17:21], [-1.0, -1.0, -1.0, 0.0])
            self.assertEqual(result["action"]["low"][17:21], [-1.0, -1.0, -1.0, 0.0])
        self.assertEqual(before, [p.read_bytes() for p in inputs])

    def test_missing_statistics_preserve_old_output_and_continue_other_robot(self):
        self.source()
        missing = self.source("AgileX__BM-001", robot_type="agilex_cobot_magic")
        missing.unlink()
        output = self.root / "statistics"
        output.mkdir()
        old_output = output / "stats_lingbot_gm100_agilex_cobot_magic.json"
        old_output.write_bytes(b"previous complete statistics")
        code, _, errors = self.run_main("--dataset-root", self.root / "datasets", "--output-dir", output)
        self.assertEqual(code, 1)
        self.assertIn(str(missing), errors)
        self.assertEqual(old_output.read_bytes(), b"previous complete statistics")
        self.assertTrue((output / "stats_lingbot_gm100_agibot_g1.json").is_file())
        self.assertFalse((output / "stats_lingbot_gm100_galaxea_r1pro.json").exists())

    def test_incompatible_or_malformed_statistics_preserve_old_output(self):
        self.source()
        bad = self.source("AgiBotG1__BM-002")
        self.source("AgileX__BM-001", robot_type="agilex_cobot_magic")
        record = json.loads(bad.read_text())
        record["provenance"]["columns"]["target_offset"] = 1
        output = self.root / "statistics"
        output.mkdir()
        old_output = output / "stats_lingbot_gm100_agibot_g1.json"
        old_output.write_bytes(b"previous complete statistics")
        for text, error in ((json.dumps(record), "columns"), ("{invalid JSON", "汇总失败 agibot_g1")):
            with self.subTest(error=error):
                bad.write_text(text)
                code, _, errors = self.run_main("--dataset-root", self.root / "datasets", "--output-dir", output)
                self.assertEqual(code, 1)
                self.assertIn(error, errors)
                self.assertEqual(old_output.read_bytes(), b"previous complete statistics")
                self.assertTrue((output / "stats_lingbot_gm100_agilex_cobot_magic.json").is_file())

    def test_dry_run_validates_and_creates_no_output(self):
        path = self.source()
        output = self.root / "not created"
        args = ("--dataset-root", self.root / "datasets", "--output-dir", output, "--dry-run")
        before = path.read_bytes()
        code, stdout, errors = self.run_main(*args)
        self.assertEqual(code, 0, errors)
        self.assertIn(str(path), stdout)
        self.assertIn("验证通过", stdout)
        self.assertFalse(output.exists())
        self.assertEqual(before, path.read_bytes())
        path.write_text("{}")
        self.assertEqual(self.run_main(*args)[0], 1)
        path.unlink()
        self.assertEqual(self.run_main(*args)[0], 1)
        self.assertFalse(output.exists())

    def test_selection_deduplicates_and_does_not_read_other_robot_statistics(self):
        self.source()
        other = self.source("AgileX__BM-001", robot_type="agilex_cobot_magic")
        other.unlink()
        output = self.root / "statistics"
        code, stdout, errors = self.run_main("--dataset-root", self.root / "datasets", "--output-dir", output,
                                           "--robots", "agibot_g1", "agibot_g1")
        self.assertEqual(code, 0, errors)
        self.assertEqual(stdout.count("汇总成功"), 1)
        self.assertEqual(len(list(output.glob("*.json"))), 1)
        self.assertEqual(self.run_main("--dataset-root", self.root / "datasets", "--output-dir", output,
                                       "--robots", "galaxea_r1pro")[0], 1)

    def test_rejects_unknown_robot_and_prefix_conflicts_even_when_unselected(self):
        path = self.source("AgileX__BM-001", robot_type="agilex_cobot_magic")
        info = path.parent / "info.json"
        output = self.root / "statistics"
        for record in ({"robot_type": "agibot_g1"}, {"robot_type": "unknown"}, {}, [],
                       {"robot_type": ["agibot_g1"]}):
            with self.subTest(record=record):
                info.write_text(json.dumps(record))
                with self.assertRaises(SystemExit) as context:
                    self.run_main("--dataset-root", self.root / "datasets", "--output-dir", output,
                                  "--robots", "galaxea_r1pro")
                self.assertEqual(context.exception.code, 2)
                self.assertFalse(output.exists())

    def test_rejects_wrong_template_width_rotation_and_preaggregated_input(self):
        path = self.source()
        original = json.loads(path.read_text())
        for key, value, error in (("template_id", "legacy", "template_id"),
                                   ("rotation_groups", [], "quaternion"),
                                   ("method", "source_quantile_envelope", "directly fitted")):
            with self.subTest(key=key):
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

    def test_statistics_from_another_machine_keep_original_provenance(self):
        path = self.source()
        record = json.loads(path.read_text())
        source_root = "/other-machine/standard_v3/AgiBotG1__BM-001"
        record["provenance"]["dataset_root"] = source_root
        record["provenance"]["method"] = "reservoir"
        path.write_text(json.dumps(record))
        result = aggregator.aggregate_statistics([path])
        self.assertEqual(result["provenance"]["dataset_roots"], [source_root])
        self.assertEqual(result["provenance"]["input_statistics"], [str(path)])

    def test_output_cannot_alias_unselected_source_statistics(self):
        self.source()
        other = self.source("AgileX__BM-001", robot_type="agilex_cobot_magic")
        before = other.read_bytes()
        output = self.root / "statistics"
        output.mkdir()
        alias = output / "stats_lingbot_gm100_agibot_g1.json"
        alias.symlink_to(other)
        with self.assertRaises(SystemExit) as context:
            self.run_main("--dataset-root", self.root / "datasets", "--output-dir", output,
                          "--robots", "agibot_g1")
        self.assertEqual(context.exception.code, 2)
        self.assertTrue(alias.is_symlink())
        self.assertEqual(other.read_bytes(), before)

    def test_bash_entry_from_other_directory_with_spaces_and_help(self):
        path = self.source("AgiBotG1__task with spaces")
        script = Path(aggregator.__file__).with_suffix(".sh")
        output = self.root / "statistics with spaces"
        options = dict(cwd=self.root, env={**os.environ, "PYTHON_BIN": sys.executable},
                       text=True, capture_output=True)
        result = subprocess.run(["bash", str(script), str(path.parent.parent), str(output),
                                 "--robots", "agibot_g1", "--bounds", "min_max"], **options)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        data = json.loads((output / "stats_lingbot_gm100_agibot_g1.json").read_text())
        self.assertAlmostEqual(data["state"]["low"][28], 0.2)
        self.assertAlmostEqual(data["state"]["high"][28], 0.6)
        self.assertEqual(subprocess.run(["bash", str(script), "--help"], **options).returncode, 0)
        self.assertEqual(subprocess.run(["bash", str(script)], **options).returncode, 2)


if __name__ == "__main__":
    unittest.main()
