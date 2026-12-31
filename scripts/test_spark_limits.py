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

    def test_saved_dd(self):
        unit = 3 * 2 * 64**3
        self.assertEqual(recurrence(64, True, True, True), 26 * unit)
        self.assertEqual(recurrence(128, True, True, True), (2*26 + 4) * unit)
        # One partial 16-row chunk has K rounded to 72.
        self.assertEqual(recurrence(65, True, True) - recurrence(65, True, True, True),
                         3 * 2 * 16 * 128 * 72)

    def test_partial_chunk(self):
        # A 63-token tail rounds to 64 and repeats one QK product.
        self.assertEqual(recurrence(63, False), recurrence(64, False))
        self.assertEqual(recurrence(63, True), recurrence(64, True) + 3*2*64**3)
        self.assertEqual(recurrence(63, True, cached_tail=True), recurrence(64, True))
        self.assertGreater(recurrence(65, True), recurrence(64, True) + recurrence(1, True))

    def test_section_attribution_and_cached_tail(self):
        lines = [
            f"tile_work step=2 phase={phase} width=65 heads=10 dim=64 sequences=2"
            for phase in ("gdn_prepare", "gdn_chunk_bwd_cached", "flash_fwd", "flash_bwd")
        ] + [
            f"gemm_work step=2 type=fp8 calls=1 flops={flops} logical_bytes=64 section={section}"
            for section, flops in (("ffn", 512), ("gdn", 128), ("other", 64))
        ]
        sections = {}
        totals, size = work(lines, sections)
        self.assertEqual(size, 192)
        self.assertEqual(sections["ffn"], {"fp8": 512})
        self.assertEqual(sections["gdn"]["fp8"], 128)
        self.assertEqual(sections["gdn"]["gdn_chunk_bwd"], 20 * recurrence(65, True, True))
        self.assertEqual(sections["other"]["flash_bwd"], 20 * attention(65, 64, True))
        self.assertEqual(totals, sections["ffn"] + sections["gdn"] + sections["other"])
        saved, _ = work([line.replace("bwd_cached", "bwd_saved_dd") for line in lines])
        self.assertEqual(totals["gdn_chunk_bwd"] - saved["gdn_chunk_bwd"],
                         20 * 3 * 2 * 16 * 128 * 72)
        with self.assertRaises(ValueError):
            work(lines[:-1] + [lines[-1].split(" section=")[0]], {})

    def test_causal_flash(self):
        self.assertEqual(attention(64, 64, False), 2 * 2 * 64**3)
        self.assertEqual(attention(65, 64, True), 3 * 7 * 2 * 64**3)

    def test_explicit_attention_and_hybrid_layouts(self):
        for layout, heads in (("Gqa16", 24), ("Gqa12", 32), ("Gqa10", 40)):
            lines = [
                f"tile_work step=2 phase={phase} width=65 heads={heads} dim=64 sequences=2"
                for phase in ("flash_fwd", "flash_bwd")
            ] + ["gemm_work step=2 type=fp8 calls=1 flops=2048 logical_bytes=448"]
            totals, _ = work([f"architecture={layout}"] + lines)
            self.assertEqual(totals["flash_bwd"], 2 * heads * attention(65, 64, True))
            for name in ("Spark", "Hybrid12"):
                with self.assertRaises(ValueError):
                    work([f"architecture={name}"] + lines)
            if layout == "Gqa12":
                hybrid = lines + [
                    f"tile_work step=2 phase={phase} width=65 heads=16 dim=64 sequences=2"
                    for phase in ("gdn_prepare", "gdn_chunk_bwd_saved_dd")
                ]
                totals, _ = work(["architecture=Hybrid12"] + hybrid)
                self.assertEqual(totals["gdn_chunk_bwd"], 32 * recurrence(65, True, True, True))
                with self.assertRaises(ValueError):
                    work(["architecture=Gqa12"] + hybrid)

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
