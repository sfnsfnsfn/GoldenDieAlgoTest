from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from golden_stack import align_image, build_tile, estimate_shift


class GoldenStackTest(unittest.TestCase):
    def test_tukey_takes_actual_extrema_and_preserves_global_offsets(self):
        from golden_stack import build_tukey_tile

        samples = np.broadcast_to(np.arange(88, 113, dtype=np.float32)[:, None, None],
                                  (25, 32, 32)).copy()
        result = build_tukey_tile(samples)
        self.assertEqual(float(result['golden'][16, 16]), 100)
        self.assertEqual(float(result['min'][16, 16]), 88)
        self.assertEqual(float(result['max'][16, 16]), 112)
        self.assertEqual(int(result['count'][16, 16]), 25)

    def test_tukey_uses_the_fifth_weights_for_golden_and_boundaries(self):
        from golden_stack import build_tukey_tile

        samples = np.full((7, 32, 32), 100, np.float32)
        samples[:, 16, 16] += [0, 1, 2, 4, 9, 14, 30]
        result = build_tukey_tile(samples)
        self.assertAlmostEqual(float(result['golden'][16, 16]), 102.659140, delta=0.00003)
        self.assertEqual(float(result['min'][16, 16]), 100)
        self.assertEqual(float(result['max'][16, 16]), 114)
        self.assertEqual(int(result['count'][16, 16]), 6)

    def test_previous_result_folder_is_not_a_die(self):
        from golden_stack import find_die_paths

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            die = root / '6_6' / 'input.tif'
            existing_result = root / 'previous_result' / 'golden.tif'
            for path in (die, existing_result):
                path.parent.mkdir()
                path.touch()
            self.assertEqual(find_die_paths(root), [die])

    def test_subpixel_translation_keeps_die_brightness(self):
        rng = np.random.default_rng(10)
        ref = cv2.GaussianBlur(rng.normal(100, 18, (160, 192)).astype(np.float32), (7, 7), 1)
        dx, dy = 2.375, -1.625
        moving = cv2.warpAffine(ref, np.float32([[1, 0, dx], [0, 1, dy]]),
                                (192, 160), flags=cv2.INTER_CUBIC) + 13
        x, y, _ = estimate_shift(ref, moving)
        self.assertAlmostEqual(x, dx, delta=0.27)
        self.assertAlmostEqual(y, dy, delta=0.27)
        aligned = align_image(moving, x, y)
        bias = aligned[12:-12, 12:-12] - ref[12:-12, 12:-12]
        self.assertAlmostEqual(float(np.median(bias)), 13, delta=0.1)
        self.assertLess(float(np.std(bias)), 1.3)
        self.assertTrue(np.isnan(aligned[40, -1]))

    def test_flat_process_offsets_remain_in_envelope(self):
        samples = np.broadcast_to(np.arange(88, 113, dtype=np.float32)[:, None, None],
                                  (25, 64, 64)).copy()
        result = build_tile(samples)
        self.assertEqual(float(result['golden'][32, 32]), 100)
        self.assertAlmostEqual(float(result['min'][32, 32]), 89.2, places=3)
        self.assertAlmostEqual(float(result['max'][32, 32]), 110.8, places=3)
        self.assertAlmostEqual(float(result['sigma'][32, 32]), 8.8956, places=3)
        self.assertEqual(int(result['count'][32, 32]), 25)

    def test_rare_crack_samples_do_not_widen_either_tail(self):
        samples = np.full((25, 96, 96), 100, np.float32)
        samples[:4, 45:63, 48] -= 24
        samples[-4:, 45:63, 48] += 24
        result = build_tile(samples)
        for name in ('golden', 'min', 'max'):
            np.testing.assert_array_equal(result[name][49:59, 48], 100)
        np.testing.assert_array_equal(result['count'][49:59, 48], 17)

    def test_representative_grain_is_recovered_only_on_textured_side(self):
        rng = np.random.default_rng(18)
        samples = np.full((31, 128, 192), 110, np.float32)
        samples[:, :, 96:] += rng.normal(0, 6, (31, 128, 96)).astype(np.float32)
        result = build_tile(samples)
        correction = result['golden'] - result['center']
        np.testing.assert_array_equal(correction[:, :48], 0)
        self.assertGreater(float(correction[24:-24, 144:176].std()), 1.2)
        self.assertTrue(np.all(result['min'] <= result['golden']))
        self.assertTrue(np.all(result['golden'] <= result['max']))


if __name__ == '__main__':
    unittest.main()
