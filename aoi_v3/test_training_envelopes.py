import unittest

import numpy as np

from .geometry import envelope
from .naming import BILINEAR, GRADIENT, HESSIAN, TENSOR


class TrainingEnvelopeTest(unittest.TestCase):
    def test_tensor_zero_eta_and_degenerate_matrix_match_bilinear_at_radius_three(self):
        rng = np.random.default_rng(40)
        image = rng.uniform(85, 115, size=(31, 35)).astype(np.float32)
        mask = np.ones(image.shape, bool)
        mask[14, 15] = False
        for matrix, eta in ((3*np.eye(2),0),(np.diag([3.,0.]),.3)):
            a = envelope(image,image-2,image+2,mask,BILINEAR,matrix=matrix)
            b = envelope(image,image-2,image+2,mask,TENSOR,matrix=matrix,eta=eta)
            for key in ('low','high','valid','support'):
                np.testing.assert_array_equal(getattr(a,key),getattr(b,key))

    def test_tensor_on_constant_map_and_tile_seams(self):
        y,x = np.indices((38,42),dtype=np.float32)
        mask = np.ones(x.shape,bool)
        flat = np.full_like(x,100)
        a = envelope(flat,flat-2,flat+2,mask,TENSOR,3,tile_rows=7)
        np.testing.assert_allclose(a.low,flat-2,atol=3e-5)
        np.testing.assert_allclose(a.high,flat+2,atol=3e-5)
        self.assertTrue(np.all(a.diagnostics['Direction_Confidence']==0))
        image = 100+7*np.sin(x/3)+2*y
        a = envelope(image,image-2,image+2,mask,TENSOR,3,tile_rows=7)
        b = envelope(image,image-2,image+2,mask,TENSOR,3,tile_rows=60)
        np.testing.assert_array_equal(a.low,b.low)
        np.testing.assert_array_equal(a.high,b.high)
        np.testing.assert_array_equal(a.valid,b.valid)
        self.assertTrue(np.any(a.diagnostics['Direction_Confidence']>0))

    def test_tensor_reduces_only_tangential_ramp_response_at_radius_three(self):
        y,x = np.indices((43,45),dtype=np.float32)
        reference = 20+10*x
        mask = np.ones(x.shape,bool)
        for ramp in (x,y):
            bounds = envelope(reference,ramp-2,ramp+2,mask,TENSOR,3)
            at = (21,22)
            confidence = bounds.diagnostics['Direction_Confidence'][at]
            expected = 3 if ramp is x else 3*(1-.3*confidence)
            self.assertGreater(float(confidence),.5)
            self.assertAlmostEqual(float(bounds.high[at]-(ramp[at]+2)),float(expected),places=5)

    def test_hessian_adds_second_order_bound_at_stationary_quadratic(self):
        y,x = np.indices((35,41),dtype=np.float32)
        image = 10+2*(x-20)**2+.5*(y-17)**2
        mask = np.ones(image.shape,bool)
        first = envelope(image,image-2,image+2,mask,GRADIENT,3)
        second = envelope(image,image-2,image+2,mask,HESSIAN,3)
        self.assertEqual(first.high[17,20],12)
        self.assertEqual(second.high[17,20],30)
        self.assertEqual(second.low[17,20],-10)
        self.assertTrue(np.all(second.high>=first.high))
        self.assertTrue(np.all(second.low<=first.low))

    def test_hessian_mixed_derivative_scales_quadratically(self):
        y,x = np.indices((31,31),dtype=np.float32)
        image = (x-15)*(y-15)
        mask = np.ones(image.shape,bool)
        for radius in (1.5,3.):
            bounds = envelope(image,image,image,mask,HESSIAN,radius)
            self.assertAlmostEqual(float(bounds.high[15,15]),.5*radius**2)

    def test_all_modes_accept_zero_and_reject_negative_radius(self):
        image = np.ones((13,13),np.float32)
        mask = np.ones(image.shape,bool)
        for mode in (BILINEAR,TENSOR,GRADIENT,HESSIAN):
            bounds = envelope(image,image-1,image+1,mask,mode,0)
            np.testing.assert_array_equal(bounds.high,image+1)
            with self.assertRaises(ValueError):
                envelope(image,image-1,image+1,mask,mode,-1)
