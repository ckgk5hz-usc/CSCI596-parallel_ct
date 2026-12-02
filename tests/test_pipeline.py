import unittest
import numpy as np
from ct_reference import make_dataset,reconstruct as reference_reconstruct
from ct_pipeline import Engine,ramp_filter,reconstruct,tile_pixels,numerical_error


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=make_dataset(35,90)
        cls.engine=Engine()

    def test_fp32_is_preserved_through_filter_and_output(self):
        image,record,_=reconstruct(self.data,"fp32",2)
        self.assertEqual(image.dtype,np.float32)
        self.assertEqual(record["filter_dtype"],"float32")
        self.assertEqual(record["actual_threads"],2)
        self.assertEqual(ramp_filter(self.data["sinogram"],2/35,np.float32).dtype,np.float32)

    def test_fp32_input_geometry_is_accepted_with_dtype_appropriate_tolerance(self):
        data={k:v.astype(np.float32) if v.dtype.kind=='f' else v for k,v in self.data.items()}
        image,record,_=reconstruct(data,"fp32",1)
        self.assertEqual(image.dtype,np.float32)
        self.assertEqual(record["filter_dtype"],"float32")

    def test_fp64_agrees_with_independent_numpy_reference(self):
        expected,_=reference_reconstruct(self.data)
        actual,_,_=reconstruct(self.data,"fp64",0)
        np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-12)

    def test_thread_counts_preserve_serial_values_in_every_cpu_mode(self):
        for mode in ["fp64","fp32","kahan32","mixed"]:
            reference,_,_=reconstruct(self.data,mode,0)
            for threads in [1,2,4]:
                image,_,_=reconstruct(self.data,mode,threads)
                np.testing.assert_array_equal(image,reference)

    def test_primary_fp32_arrays_use_half_the_fp64_bytes(self):
        _,high,_=reconstruct(self.data,"fp64",0)
        _,low,_=reconstruct(self.data,"fp32",0)
        self.assertEqual(2*low["principal_buffer_bytes"],high["principal_buffer_bytes"])

    def test_compensated_and_mixed_modes_have_correct_output_types(self):
        k,_,_=reconstruct(self.data,"kahan32",1)
        m,_,_=reconstruct(self.data,"mixed",1)
        self.assertEqual(k.dtype,np.float32)
        self.assertEqual(m.dtype,np.float64)
        self.assertTrue(np.isfinite(k).all() and np.isfinite(m).all())

    def test_kahan_reduces_accumulation_error_for_constant_projection_rows(self):
        data=np.full((1000,5),.001,dtype=np.float32)
        angles=np.zeros(1000)
        reference,_=self.engine.backproject(data.astype(np.float64),angles,8,.25,1.0,0)
        plain,_=self.engine.backproject(data,angles,8,.25,1.0,0)
        compensated,_=self.engine.backproject(data,angles,8,.25,1.0,0,"kahan")
        self.assertLess(np.max(np.abs(compensated-reference)),np.max(np.abs(plain-reference)))

    def test_zero_tolerance_recomputes_every_pixel_and_partial_edge_tile(self):
        reference,_,_=reconstruct(self.data,"fp64",1)
        out,_,mask=reconstruct(self.data,"sampled",2,tile=8,tolerance=0)
        self.assertTrue(mask.all())
        np.testing.assert_array_equal(out,reference)

    def test_auto_zero_tolerance_uses_fp64_before_full_low_precision_pass(self):
        out,record,_=reconstruct(self.data,"auto",2,tile=8,tolerance=0)
        expected,_,_=reconstruct(self.data,"fp64",0)
        self.assertEqual(record["selected_mode"],"fp64_fallback")
        self.assertEqual(record["refinement_seconds"],0)
        np.testing.assert_array_equal(out,expected)

    def test_probe_errors_match_the_reported_sentinel_pixels(self):
        high=ramp_filter(self.data["sinogram"],2/35)
        low=high.astype(np.float32)
        a,_=self.engine.backproject(high,self.data["angles"],35,2/35,2/35)
        b,_=self.engine.backproject(low,self.data["angles"],35,2/35,2/35)
        errors,_=self.engine.probe(high,low,self.data["angles"],35,2/35,2/35,tile=8)
        for ty in range(5):
            for tx in range(5):
                r0,c0=ty*8,tx*8
                r1,c1=min(35,r0+8)-1,min(35,c0+8)-1
                rows=[r0,(r0+r1)//2,r1];cols=[c0,(c0+c1)//2,c1]
                expected=max(abs(float(a[r,c])-float(b[r,c])) for r in rows for c in cols)
                self.assertEqual(errors[ty,tx],expected)

    def test_zero_probe_error_does_not_guarantee_zero_unsampled_error(self):
        high=np.zeros((2,51));high[0,11]=100.00001
        low=high.astype(np.float32);theta=np.array([0.0,np.pi/2])
        reference,_=self.engine.backproject(high,theta,35,2/35,2/35,0)
        image,_=self.engine.backproject(low,theta,35,2/35,2/35,0)
        errors,_=self.engine.probe(high,low,theta,35,2/35,2/35,tile=16)
        self.assertEqual(float(errors.max()),0.0)
        self.assertGreater(float(np.max(np.abs(reference-image))),1e-6)

    def test_refinement_rejects_duplicate_or_invalid_tiles(self):
        high=ramp_filter(self.data["sinogram"],2/35)
        out=np.zeros((35,35))
        for ids in [[0,0],[-1],[10000],[2**32],np.array([2**32],dtype=np.int64),[0.5],[np.nan]]:
            with self.assertRaises(ValueError):
                self.engine.refine(high,self.data["angles"],out,ids,2/35,2/35,tile=8)

    def test_error_metrics_reject_nonfinite_and_broadcastable_images(self):
        reference=np.zeros((3,3))
        for image in [np.zeros((3,1)),np.full((3,3),np.nan),
                      np.full((3,3),np.inf),np.zeros((3,3),dtype=complex)]:
            with self.assertRaises(ValueError):
                numerical_error(reference,image)
        with self.assertRaises(ValueError):
            numerical_error([],[])

    def test_complex_projection_data_is_rejected_without_discarding_imaginary_values(self):
        data=dict(self.data)
        data["sinogram"]=data["sinogram"].astype(complex)+1j
        with self.assertRaises(ValueError):
            reconstruct(data,"fp32",1)

    def test_invalid_input_is_rejected_before_native_call(self):
        filtered=np.zeros((90,51),dtype=np.float32)
        for theta in [np.zeros(89),np.full(90,np.nan),np.zeros(90,dtype=complex)+1j]:
            with self.assertRaises(ValueError):
                self.engine.backproject(filtered,theta,35,2/35,2/35)
        for kwargs in [{"tolerance":-1},{"safety":.5},{"tile":0},{"mode":"fp16"}]:
            with self.assertRaises(ValueError):
                reconstruct(self.data,**kwargs)


if __name__=="__main__":
    unittest.main()
