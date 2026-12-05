from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import subprocess
import sys
import unittest

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from hf_dataset_release_check.check import differences, inspect


class ReleaseCheckTest(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(dir=os.environ.get("HF_RELEASE_TEST_TMP"))
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.current = self.root / "candidate"
        self.current.mkdir()

    def card(self, root, paths, *, features=None):
        card = {"configs": [{"config_name": "default", "data_files": paths}]}
        if features is not None:
            card["dataset_info"] = {
                "features": [{"name": name, "dtype": "string"} for name in features],
            }
        text = "---\n" + yaml.safe_dump(card) + "---\n# Dataset\n"
        (root / "README.md").write_text(text, encoding="utf-8")

    def shard(self, root, relative, values, name="answer"):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({name: values}), path)

    def cli(self, root, *options):
        return subprocess.run(
            [sys.executable, "-m", "hf_dataset_release_check", str(root), *options],
            text=True, capture_output=True, check=False,
        )

    def test_explicit_split_glob_inventory(self):
        self.card(self.current, [
            {"split": "train", "path": ["data/train-*.parquet", "data/train-1.parquet"]},
            {"split": "test", "path": "data/test.parquet"},
        ])
        self.shard(self.current, "data/train-1.parquet", ["x", "y"])
        self.shard(self.current, "data/train-2.parquet", ["z"])
        self.shard(self.current, "data/test.parquet", ["held out"])
        self.shard(self.current, "data/untracked.parquet", ["excluded"])
        proc = self.cli(self.current, "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        splits = json.loads(proc.stdout)["splits"]
        self.assertEqual([split["rows"] for split in splits], [3, 1])
        self.assertEqual([len(split["files"]) for split in splits], [2, 1])

    def test_list_string_conflict_names_both_files(self):
        self.card(self.current, "data/*.parquet")
        self.shard(self.current, "data/train-a.parquet", ["x"])
        self.shard(self.current, "data/train-b.parquet", [["x"]])
        proc = self.cli(self.current)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("ERROR column-type-difference", proc.stdout)
        self.assertTrue(all(path in proc.stdout for path in ["train-a.parquet", "train-b.parquet"]))

    def test_compatible_type_change_warns(self):
        self.card(self.current, "data/*.parquet")
        self.shard(self.current, "data/train-a.parquet", pa.array([1], type=pa.int32()))
        self.shard(self.current, "data/train-b.parquet", pa.array([2], type=pa.int64()))
        result = inspect(self.current)
        self.assertFalse(result.invalid)
        self.assertEqual(result.diagnostics[0].severity, "warning")

    def test_stale_card_column_fails(self):
        self.card(self.current, "data/*.parquet", features=["old_name"])
        self.shard(self.current, "data/train.parquet", ["x"], name="new_name")
        result = inspect(self.current)
        self.assertTrue(result.invalid)
        detail = {item.code: item.detail for item in result.diagnostics}
        self.assertIn("new_name", detail["undeclared-columns"])
        self.assertIn("old_name", detail["absent-declared-columns"])

    def test_missing_paths_match_nothing(self):
        cases = [
            (["data/train.parquet", "data/old-*.parquet"], False),
            (["data/train.parquet", "data/old.parquet"], True),
            ("data/old-*.parquet", True),
            ("data/Train.parquet", True),
        ]
        self.shard(self.current, "data/train.parquet", ["x"])
        for patterns, expected_error in cases:
            with self.subTest(patterns=patterns):
                self.card(self.current, patterns)
                self.assertEqual(inspect(self.current).invalid, expected_error)

    def test_path_escape_and_non_parquet_are_errors(self):
        for pattern, code in [("../*.parquet", "invalid-path"), ("notes.txt", "unsupported-file")]:
            with self.subTest(pattern=pattern):
                (self.current / "notes.txt").write_text("not parquet", encoding="utf-8")
                self.card(self.current, pattern)
                result = inspect(self.current)
                self.assertTrue(result.invalid)
                self.assertIn(code, [item.code for item in result.diagnostics])

    def test_baseline_reports_removed_and_replaced_files(self):
        previous = self.root / "previous"
        previous.mkdir()
        self.card(previous, "data/*.parquet")
        self.card(self.current, "data/*.parquet")
        self.shard(previous, "data/one.parquet", ["one"])
        self.shard(previous, "data/old.parquet", ["old"])
        self.shard(self.current, "data/one.parquet", ["one", "two"])
        self.shard(self.current, "data/new.parquet", ["new"])
        old = inspect(previous)
        new = inspect(self.current)
        item, = differences(old, new)
        self.assertEqual(item["added_files"], ["data/new.parquet"])
        self.assertEqual(item["removed_files"], ["data/old.parquet"])
        self.assertEqual(item["changed_files"][0]["rows_after"], 2)
        self.assertEqual(self.cli(self.current, "--baseline", str(previous)).returncode, 0)

    def test_malformed_card_has_machine_readable_error(self):
        (self.current / "README.md").write_text("---\nconfigs: [\n---", encoding="utf-8")
        proc = self.cli(self.current, "--json")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("error", json.loads(proc.stdout))


if __name__ == "__main__":
    unittest.main()
