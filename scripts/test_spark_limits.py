"""Cross-check full chunks, tail tiling and profiler aggregation without CUDA."""

import unittest

from spark_limits import attention, estimate, recurrence, work


class Limits(unittest.TestCase):
    def test_full_chunks(self):
        unit = 3 * 2 * 64**3
        self.assertEqual(recurrence(64, False), 13 * unit)
        self.assertEqual(recurrence(64, True), 26 * unit)
        # Second full chunk additionally propagates state backwards.
        self.assertEqual(recurrence(128, True), (2*26 + 8) * unit)
        self.assertEqual(recurrence(128, True, True), (2*26 + 4) * unit)

    def test_partial_chunk(self):
        # A 63-token tail rounds to 64 and repeats one QK product.
        self.assertEqual(recurrence(63, False), recurrence(64, False))
        self.assertEqual(recurrence(63, True), recurrence(64, True) + 3*2*64**3)
        self.assertEqual(recurrence(65, True), recurrence(65, True, True))

    def test_causal_flash(self):
        self.assertEqual(attention(64, 64, False), 2 * 2 * 64**3)
        self.assertEqual(attention(65, 64, True), 3 * 7 * 2 * 64**3)

    def test_accounting(self):
        lines = [
            f"tile_work step=2 phase={phase} width=64 heads=10 dim=64 sequences=2"
            for phase in ("gdn_prepare", "gdn_chunk_bwd", "flash_fwd", "flash_bwd")
        ] + ["gemm_work step=2 type=fp8_bf16_out calls=3 flops=2048 logical_bytes=448"]
        totals, size = work(lines)
        self.assertEqual(size, 448)
        self.assertEqual(totals["fp8_bf16_out"], 2048)
        self.assertEqual(totals["gdn_prepare"], 20 * recurrence(64, False))
        rates = dict(fp8=4, bf16=2, tf32=1)
        ms = estimate(totals, rates) * 1e3
        expected = 512 + 20*64**3 * (39*6 + 9)
        self.assertAlmostEqual(ms, expected / 1e9)
        with self.assertRaises(ValueError):
            work(lines[1:])
        with self.assertRaises(ValueError):
            work(lines + [lines[-1].replace("step=2", "step=3")])
        with self.assertRaises(ValueError):
            work(lines + [lines[0]])


if __name__ == "__main__":
    unittest.main()
