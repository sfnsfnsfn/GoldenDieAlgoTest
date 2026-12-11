import unittest

import numpy as np

from aoi_experiment.core import Settings, fixed_maps, reference_maps
from aoi_experiment.local import annular_statistics
from .detector import Experiment, background
from .export_references import normalization_for, compensated_reference
from .geometry import envelope, adaptive_contrast
from .naming import (BASELINE, BILINEAR, ELLIPSE, GRADIENT, HARD_RING,
                     NO_EXPANSION, RECTANGLE, SOFT_RING, experiment_label, hard_ring_name,
                     width_weight_name)
from .selection import (calibrate_variant, extra_mesh, fixed_calibration_scales, initial_mesh,
                        sample_centers)
from .statistics import kernel_for, weighted_moments
from .synthetic import cases, render


class V3Numerics(unittest.TestCase):
    def test_exported_normalization_keeps_actual_full_width_and_statistical_width(self):
        residual = np.full((1,3),-15,np.float32)
        low = np.array([[9,20,9]],np.float32)
        high = np.array([[39,125,119]],np.float32)
        geo_low = low - np.float32(10)
        geo_high = high + np.float32(20)
        full_width,full_denom = normalization_for(low,high,geo_low,geo_high,1)
        np.testing.assert_array_equal(full_width,[[60,120,120]])
        np.testing.assert_array_equal(full_denom,1.5+.08*np.clip(geo_high-geo_low,0,120))
        half_width,half_denom = normalization_for(low,high,geo_low,geo_high,.5)
        np.testing.assert_array_equal(half_width,[[45,120,120]])
        np.testing.assert_array_equal(residual/half_denom,adaptive_contrast(
            residual,high-low,(low-geo_low)+(geo_high-high),.5))

    def test_compensated_reference_applies_saved_gain_and_offset(self):
        reference = np.array([[40,70,90]],np.float32)
        gain = np.array([[.5,1,1.25]],np.float32)
        offset = np.array([[3,-5,0]],np.float32)
        np.testing.assert_array_equal(compensated_reference(reference,gain,offset),
                                      [[23,65,112.5]])

    def test_descriptive_experiment_names_are_unique_and_path_safe(self):
        main, sweeps = initial_mesh(), extra_mesh(.6,.6)
        self.assertFalse(main.keys() & sweeps.keys())
        for name in (*main,*sweeps):
            self.assertRegex(name,r'^[a-z][a-z0-9_]*$')
        ring = Experiment(hard_ring_name(3),stat=HARD_RING,inner=3)
        self.assertIn('内半径 3 px',experiment_label(ring,main))
        self.assertEqual(width_weight_name(.5),'adaptive_geometric_width_alpha_ratio_0p5')

    def setUp(self):
        y, x = np.indices((37, 43), dtype=np.float32)
        self.reference = 80 + 3*x - 2*y
        self.low, self.high = self.reference - 2, self.reference + 3
        self.mask = np.ones(self.reference.shape, bool)

    def test_m1_zero_and_flat(self):
        zero = envelope(self.reference, self.low, self.high, self.mask, BILINEAR, 0)
        np.testing.assert_array_equal(zero.low, self.low)
        flat = np.full_like(self.reference, 80)
        bounds = envelope(flat, flat - 2, flat + 3, self.mask, BILINEAR, .8)
        np.testing.assert_allclose(bounds.low, flat - 2, atol=1e-4)
        np.testing.assert_allclose(bounds.high, flat + 3, atol=1e-4)

    def test_affine_ramp_and_invalid_support(self):
        analytic = envelope(self.reference, self.low, self.high, self.mask, GRADIENT, .6)
        sampled = envelope(self.reference, self.low, self.high, self.mask, BILINEAR, .6, angles=64)
        np.testing.assert_allclose((analytic.high-self.high)[2:-2,2:-2], .6*np.sqrt(13), atol=1e-4)
        np.testing.assert_allclose(sampled.high[2:-2,2:-2], analytic.high[2:-2,2:-2], atol=.004)
        self.mask[17, 17] = False
        for mode in (BILINEAR,GRADIENT,RECTANGLE,ELLIPSE):
            bounds = envelope(self.reference, self.low, self.high, self.mask, mode,
                              1 if mode in (RECTANGLE,ELLIPSE) else .6)
            self.assertFalse(bounds.valid[17,18])
            self.assertEqual(bounds.low[17,18], self.low[17,18])
            self.assertTrue(np.all(bounds.low <= self.low))
            self.assertTrue(np.all(bounds.high >= self.high))

    def test_radial_kernels_and_signed_statistics(self):
        soft, fast = kernel_for(SOFT_RING)
        hard, _ = kernel_for(HARD_RING)
        self.assertAlmostEqual(float(soft.sum()), 1)
        self.assertTrue(np.all(soft >= 0))
        self.assertEqual(soft[12,12], 0)
        self.assertGreater(soft[12,13], 0)
        self.assertTrue(np.all(hard[8:11,8:11] == 0))
        negative = np.full_like(self.reference, -5)
        result = weighted_moments(negative, self.mask, soft, fast)
        np.testing.assert_allclose(result.mean[result.valid], -5, atol=1e-5)
        np.testing.assert_allclose(result.std[result.valid], 0, atol=1e-5)
        impulse = np.zeros_like(negative)
        impulse[17:20,17:20] = 10
        direct = weighted_moments(impulse, self.mask, soft)
        quick = weighted_moments(impulse, self.mask, soft, fast)
        opposite = weighted_moments(-impulse, self.mask, soft, fast)
        np.testing.assert_allclose(direct.mean, quick.mean, atol=1e-6, equal_nan=True)
        np.testing.assert_allclose(direct.std, quick.std, atol=1e-6, equal_nan=True)
        np.testing.assert_allclose(opposite.mean, -quick.mean, atol=1e-6, equal_nan=True)
        np.testing.assert_allclose(opposite.std, quick.std, atol=1e-6, equal_nan=True)
        self.assertGreater(quick.std[18,18], 0)
        self.assertAlmostEqual(float(weighted_moments(impulse,self.mask,hard).std[18,18]), 0, places=5)
        result = weighted_moments(impulse, np.zeros_like(self.mask), hard)
        self.assertFalse(result.valid.any())
        self.assertTrue(np.isnan(result.std).all())

    def test_decoupling_respects_frozen_v2_clamp_and_gray_units(self):
        stat = np.array([0, 30, 105, 125], dtype=np.float32)
        geo = np.array([0, 30, 30, 8], dtype=np.float32)
        residual = np.full_like(stat, -5)
        full = adaptive_contrast(residual, stat, geo, 1)
        np.testing.assert_array_equal(full, residual/(1.5 + .08*np.clip(stat+geo,0,120)))
        self.assertTrue(np.all(np.abs(adaptive_contrast(residual,stat,geo,0)) >= np.abs(full)))
        np.testing.assert_array_equal(adaptive_contrast(residual,stat,geo*0,0),
                                      adaptive_contrast(residual,stat,geo*0,1))
        np.testing.assert_allclose(adaptive_contrast(residual*2,stat*2,geo*2,.5,3,.08,240),
                                   adaptive_contrast(residual,stat,geo,.5), atol=1e-6)

    def test_subpixel_tiles_match_and_retain_invalid_flags(self):
        self.mask[13, 18] = False
        a = envelope(self.reference,self.low,self.high,self.mask,BILINEAR,.55,tile_rows=7)
        b = envelope(self.reference,self.low,self.high,self.mask,BILINEAR,.55,tile_rows=100)
        for field in ('low','high','valid','support'):
            np.testing.assert_array_equal(getattr(a,field),getattr(b,field))

    def test_radial_fallback_reuses_full_ring_valid_support(self):
        ca = self.reference[:11,:11].astype(np.float32)
        mask = np.zeros(ca.shape,bool)
        mask[3:8,3:8] = True
        ca[~mask] = np.nan
        pos = (np.array([5]),np.array([5]))
        v2 = annular_statistics(ca,7,1,'mad',0,centers=pos)
        result = background(ca,mask,Settings(ring_samples=0),Experiment('hard_ring',stat=HARD_RING),pos)
        self.assertEqual(result['Background_Fallback'][5,5],1)
        self.assertTrue(result['Background_Valid'][5,5])
        for key in ('Background_Support','Background_Location','Background_Raw_Scale'):
            np.testing.assert_array_equal(result[key][pos], v2[key][pos])

    def test_injection_domains_share_reference_and_shifted_normal_image(self):
        group = list(cases())
        for i,j in ((0,2),(1,3),(20,22),(21,23)):
            a,b = group[i],group[j]
            ra,ga,da,ta = render(a)
            rb,gb,db,tb = render(b)
            self.assertNotEqual(a.domain,b.domain)
            np.testing.assert_array_equal(ra,rb)
            np.testing.assert_array_equal(ga,gb)
            np.testing.assert_allclose(np.max(np.abs(db-gb)[tb]),b.contrast)
            self.assertTrue(np.all(np.sign((da-ga)[ta])==a.polarity))

    def test_fixed_roi_threshold_uses_full_golden_midpoint(self):
        cfg = Settings(ring_samples=0)
        ref = np.full((110,110),95,np.float32)
        ref[:54,:54] += np.random.default_rng(17).normal(0,21,(54,54)).astype(np.float32)
        model = reference_maps({'median':ref,'sigma':np.ones_like(ref),
                                'quantile_low':ref-2,'quantile_high':ref+2},cfg)
        inspection = ref+np.random.default_rng(18).normal(0,12,ref.shape).astype(np.float32)
        frozen = {'fixed':2,'contrast':1,'z':3,'floor':.4,
                  'background_target_fraction_per_branch':.05}
        roi = np.s_[3:51,3:51]
        variant = Experiment(BASELINE)
        region = ({'x':3,'y':3},{k:v[roi] for k,v in model.items()},
                  inspection[roi],(inspection-ref)[roi])
        thresholds,_ = calibrate_variant([region],{BASELINE:{'mode':NO_EXPANSION}},
                      cfg,variant,frozen,fixed_calibration_scales(model,()))
        exact = fixed_maps(inspection,model,cfg)['Fixed_Score'][roi][sample_centers((48,48))]
        self.assertAlmostEqual(thresholds['fixed'],float(np.quantile(exact,.95)),places=5)


if __name__ == '__main__':
    unittest.main()
