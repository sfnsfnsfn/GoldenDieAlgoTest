from pathlib import Path
from tempfile import TemporaryDirectory
from dataclasses import replace
import json
import unittest

import numpy as np
from PIL import Image

from aoi_experiment.core import fixed_contrast, reference_maps, robust_global
from aoi_experiment.local import annular_statistics
from aoi_experiment.results import write_tiff, candidate_products
from aoi_experiment.run import BASELINE, inspection_run


class AoiTest(unittest.TestCase):
    def test_v2_gate_evaluation_preserves_masks_and_candidate_responses(self):
        rng = np.random.default_rng(123)
        grab = rng.integers(45, 145, size=(32, 38), dtype=np.uint8)
        image = rng.integers(45, 145, size=grab.shape).astype(np.float32)
        stats = {'median': image, 'sigma': np.ones_like(image),
                 'quantile_low': image - 2, 'quantile_high': image + 2}
        thresholds = {'fixed': 10, 'contrast': 3, 'floor': 0.3, 'z': 2}
        for settings in ({}, {'statistic': 'std'}, {'statistic': 'structure'},
                         {'multiscale': True, 'closing': True}):
            cfg = replace(BASELINE, ring_samples=0, **settings)
            model = reference_maps(stats, cfg)
            args = ('ablation', grab, grab, cfg, model, thresholds)
            full, full_rows, _, _ = inspection_run(*args, generic_review=True)
            selected, selected_rows, _, _ = inspection_run(
                *args, generic_review=True, gate_evaluation=True)
            for name in ('Fixed_Defects', 'Adaptive_Defects', 'Final_Defects', 'Defect_Overlay'):
                np.testing.assert_array_equal(full[name], selected[name])
            self.assertEqual(full_rows, selected_rows)

    def test_full_ring_at_selected_centers_matches_full_response(self):
        image = np.random.default_rng(41).normal(size=(17, 20)).astype(np.float32)
        model = {'Gradient_Magnitude': np.abs(image * 9),
                 'Gradient_Orientation': np.mod(image, np.float32(np.pi)),
                 'Texture_Scale': np.abs(image * 10)}
        centers = np.nonzero(image > 0.25)
        for statistic in ('mad', 'structure'):
            full = annular_statistics(image, 7, 1, statistic, 0, model)
            selected = annular_statistics(image, 7, 1, statistic, 0, model, centers=centers)
            for name in full:
                np.testing.assert_array_equal(selected[name][centers], full[name][centers])
            self.assertTrue(np.isnan(selected['Background_Location'][image <= 0.25]).all())

    def test_first_inspection_does_not_require_reuse_cache(self):
        grab = np.full((24, 24), 90, np.uint8)
        image = grab.astype(np.float32)
        stats = {'median': image, 'sigma': np.ones_like(image),
                 'quantile_low': image - 2, 'quantile_high': image + 2}
        maps, _, _, _ = inspection_run(
            'baseline', grab, image, BASELINE, reference_maps(stats, BASELINE),
            {'fixed': 2, 'contrast': 0.5, 'floor': 0.15, 'z': 3},
            reuse_photometry=True)
        self.assertFalse(np.any(maps['Final_Defects']))
        self.assertEqual(maps['Background_Effective_Scale'].dtype, np.float32)

    def test_inspection_metrics_with_candidate_can_be_serialized(self):
        image = np.full((24, 24), 90, np.float32)
        grab = image.astype(np.uint8)
        grab[9, 5:19] = 30
        stats = {'median': image, 'sigma': np.ones_like(image),
                 'quantile_low': image - 2, 'quantile_high': image + 2}
        _, rows, summary, _ = inspection_run(
            'baseline', grab, grab, BASELINE, reference_maps(stats, BASELINE),
            {'fixed': 12, 'contrast': 2, 'floor': 0.15, 'z': 3})
        self.assertGreater(len(rows), 0)
        self.assertGreater(json.loads(json.dumps(summary))['elongated_dark_candidates'], 0)

    def test_envelope_dead_zone_is_signed(self):
        values = np.array([[0, 3, 7]], dtype=np.float32)
        np.testing.assert_array_equal(fixed_contrast(values, 2, 4), [[-2, 0, 3]])

    def test_huber_alignment_tolerates_outliers(self):
        reference = np.tile(np.arange(100, dtype=np.float32), (80, 1))
        inspection = (reference - 5) / 1.15
        inspection[::4, ::7] += 55
        _, gain, offset = robust_global(inspection, reference)
        self.assertAlmostEqual(gain, 1.15, places=2)
        self.assertAlmostEqual(offset, 5, places=1)

    def test_annular_median_excludes_center_and_off_image_samples(self):
        values = np.full((13, 13), 3, dtype=np.float32)
        values[6, 6] = 100
        result = annular_statistics(values, 2, 0, 'mad', 0)
        self.assertEqual(result['Background_Location'][6, 6], 3)
        self.assertEqual(result['Background_Raw_Scale'][6, 6], 0)
        self.assertEqual(result['Background_Support'][0, 0], 8)
        self.assertEqual(result['Background_Support'][6, 6], 24)

    def test_float_tiff_is_lossless_lzw(self):
        values = np.array([[1.2, -1, 10]], dtype=np.float32)
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'map.tif'
            write_tiff(path, values)
            with Image.open(path) as image:
                self.assertEqual(image.tag_v2[259], 5)
                self.assertEqual(image.mode, 'F')
                np.testing.assert_array_equal(values, np.asarray(image))

    def test_single_pixel_survives_and_has_branch_source(self):
        fixed = np.zeros((8, 8), np.float32)
        fixed[2, 3] = -7
        zero = np.zeros_like(fixed)
        mask, rows, overlay = candidate_products(zero.astype(np.uint8), fixed != 0,
                                                 zero != 0, fixed, zero, zero)
        self.assertEqual(np.count_nonzero(mask), 1)
        self.assertEqual((rows[0]['area'], rows[0]['source'], rows[0]['polarity']),
                         (1, 'fixed', 'dark'))
        self.assertEqual(overlay.shape, (8, 8, 3))


if __name__ == '__main__':
    unittest.main()
