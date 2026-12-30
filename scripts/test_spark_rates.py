import tempfile
import unittest
from pathlib import Path

from spark_rates import summarize


class SparkRatesTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def log(self, name, rows, header="step,positions,positions_s"):
        path = self.root / name
        path.write_text(header + "\n" + rows)
        return path

    def test_resume_replaces_abandoned_steps(self):
        first = self.log("first", "1,8,8\n2,16,1\n3,24,1\n")
        resumed = self.log("second", "2,16,4\n3,24,8\n")
        steps, count, hours, rate = summarize([first, resumed], 8, through=2)
        self.assertEqual((steps, count, rate), (2, 16, 16 / 3))
        self.assertAlmostEqual(hours * 3600, 3)

    def test_optimized_interval_after_resume(self):
        first = self.log("first", "1,8,1\n2,16,2\n")
        resumed = self.log("second", "3,24,4\n4,32,1\n")
        result = summarize([first, resumed], 8, through=3, first=2)
        self.assertEqual(result, (2, 16, 6 / 3600, 16 / 6))

    def test_partial_batch_then_legacy_counter_reset(self):
        header = "step,tokens,tok_per_sec"
        first = self.log("first", "1,8,8\n2,10,2\n", header)
        second = self.log("second", "3,24,8\n", header)
        self.assertEqual(summarize([first, second], 8), (3, 18, 3 / 3600, 6))

    def test_reject_incomplete_or_invalid_runs(self):
        for rows in ("1,8,8\n", "1,8,8\n3,24,8", "1,8,nan\n2,16,8", "1,8,8\n2,8,4"):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                summarize([self.log("bad", rows)], 8, through=2)


if __name__ == "__main__":
    unittest.main()
