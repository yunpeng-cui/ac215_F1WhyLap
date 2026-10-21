import argparse
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from reproduction.compare_results import (
    compare_missing_patterns,
    describe_structure,
    write_failure_diagnostic,
)


class CompareResultsTest(unittest.TestCase):
    def test_missing_patterns_exclude_indexed_keys_and_compare_shared_non_keys(self):
        run = pd.DataFrame(
            {
                "Season": [2024, 2024, 2025],
                "Round": [1, 2, 1],
                "DriverId": [10, 11, 10],
                "Split": ["train", "train", "test"],
                "feature_a": [None, 2.0, 3.0],
                "feature_b": [1.0, None, 4.0],
            }
        )
        reference = pd.DataFrame(
            {
                "Season": [2024, 2024, 2025],
                "Round": [1, 2, 2],
                "DriverId": [10, 11, 12],
                "Split": ["train", "train", "test"],
                "feature_a": [1.0, 2.0, None],
                "feature_b": [1.0, None, 5.0],
            }
        )
        keys = ["Season", "Round", "DriverId"]
        structure, common_keys, missing_keys, extra_keys, _ = describe_structure(
            run,
            reference,
            keys,
            keys + ["Split", "feature_a", "feature_b"],
            expected_rows=3,
            expected_races=3,
            split_column="Split",
            expected_split_counts={"train": 2, "test": 1},
            expected_split_races={"train": 2, "test": 1},
        )

        result = compare_missing_patterns(run, reference, keys, common_keys)

        self.assertEqual(len(common_keys), 2)
        self.assertEqual(len(missing_keys), 1)
        self.assertEqual(len(extra_keys), 1)
        self.assertEqual(structure["missing_key_count"], 1)
        self.assertEqual(structure["extra_key_count"], 1)
        self.assertEqual(
            result["shared_non_key_columns"],
            ["Split", "feature_a", "feature_b"],
        )
        self.assertEqual(result["columns_with_pattern_mismatch"], ["feature_a"])
        self.assertEqual(result["pattern_mismatch_count"], 1)
        self.assertFalse(result["pass"])

    def test_duplicate_and_null_keys_are_reported_and_disable_key_alignment(self):
        run = pd.DataFrame(
            {
                "Season": [2024, 2024, 2024],
                "Round": [1, 1, 2],
                "DriverId": [10, 10, None],
                "Split": ["train", "train", "test"],
                "feature": [1.0, 2.0, None],
            }
        )
        reference = pd.DataFrame(
            {
                "Season": [2024, 2024],
                "Round": [1, 2],
                "DriverId": [10, 11],
                "Split": ["train", "test"],
                "feature": [1.0, 3.0],
            }
        )

        structure, common_keys, _, _, _ = describe_structure(
            run,
            reference,
            ["Season", "Round", "DriverId"],
            ["Season", "Round", "DriverId", "Split", "feature"],
            expected_rows=3,
            expected_races=2,
            split_column="Split",
            expected_split_counts={"train": 2, "test": 1},
            expected_split_races={"train": 1, "test": 1},
        )

        self.assertEqual(structure["run_duplicate_key_count"], 1)
        self.assertEqual(structure["run_rows_with_null_keys"], 1)
        self.assertEqual(common_keys, [])

    def test_comparison_exception_writes_structured_failure_report(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            report_path = Path(temp_dir) / "failure.json"
            args = argparse.Namespace(
                report=report_path,
                summary=Path(temp_dir) / "summary.txt",
                timestamp="20261020T154500Z",
            )
            try:
                raise KeyError("DriverId")
            except KeyError as error:
                write_failure_diagnostic(args, error)

            report = json.loads(report_path.read_text(encoding="utf-8"))

        self.assertEqual(report["overall_status"], "ERROR")
        self.assertEqual(report["exit_code"], 1)
        self.assertEqual(report["error"]["type"], "KeyError")
        self.assertIn("DriverId", report["error"]["message"])
        self.assertIn("KeyError", report["error"]["traceback"])


if __name__ == "__main__":
    unittest.main()
