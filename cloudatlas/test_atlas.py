"""Small tests for the geometry, direct paths, RGB convention and reproducibility."""
import unittest
import numpy as np
from . import TYPES,simulate,layers
from .transfer import project,linear,display


class AtlasTest(unittest.TestCase):
    def setUp(self):
        self.clear=np.random.default_rng(8).integers(0,256,(96,96,3),dtype='uint8')

    def test_catalogue(self):
        self.assertEqual(len(TYPES),20)
        self.assertEqual([sum(v[1]==g for v in TYPES.values()) for g in range(4)],[5]*4)
        seen=set()
        for key in TYPES:
            air=list(layers(key,n=96))
            prev=0
            for b,m in air:
                self.assertEqual(b.dtype,np.float32)
                self.assertTrue(np.isfinite(b).all() and b.min()>=0)
                self.assertEqual(b.shape,(m['nz'],96,96))
                self.assertGreaterEqual(m['base'],prev)
                prev=m['base']+m['depth']
            tau=sum(b.sum(0)*m['dz'] for b,m in air)
            self.assertGreater(float(tau.std()),.001,key)
            seen.add(tau.tobytes())
        self.assertEqual(len(seen),len(TYPES))

    def test_multilayer(self):
        rgb,a,air,light=simulate('haze_cumulus_cirrus',self.clear,elev=90)
        self.assertEqual(len(air),len(light))
        self.assertEqual(len(air),3)
        depth=sum(b.sum(0,dtype='d')*m['dz'] for b,m in air)
        for name in ['tau','tau_sun']:
            np.testing.assert_allclose(a[name],depth,atol=3e-6,rtol=2e-6)
        np.testing.assert_allclose(a['t_up'],np.exp(-depth),atol=3e-7)
        np.testing.assert_allclose(a['t_down'],np.exp(-depth),atol=3e-7)
        ground=linear(self.clear[::-1])*(a['irradiance']*a['t_detail'])[:,:,None]
        np.testing.assert_array_equal(display(ground+a['path'])[::-1],rgb)
        valid=np.isfinite(a['base_m'])
        self.assertTrue((a['base_m'][valid]<a['top_m'][valid]).all())

    def test_clear(self):
        rgb,a,_,_=simulate('veil_cumulus',self.clear,strength=0)
        np.testing.assert_array_equal(self.clear,rgb)
        self.assertTrue((a['t_up']==1).all() and (a['t_down']==1).all())
        self.assertFalse(a['path'].any())
        self.assertTrue(np.isnan(a['base_m']).all() and np.isnan(a['top_m']).all())

    def test_solar_sign(self):
        b=np.zeros((1,32,32),'f')
        b[0,10,15]=.05
        m=dict(base=15.,dz=10.,dx=10.,kind='thin')
        for az,y,x in [(90,10,13),(0,8,15),(180,12,15),(270,10,17)]:
            a,_=project([(b,m)],45,az)
            self.assertAlmostEqual(float(a['tau_sun'][y,x]),.5*2**.5,places=6)
            self.assertAlmostEqual(float(a['tau'][10,15]),.5,places=6)

    def test_no_rng_coupling(self):
        def get(key,**kw):return list(layers(key,n=96,**kw))[0][0]
        for key in ['mist','cumulus','cellular_cumulus','cirrus']:
            b=get(key,seed=72)
            np.testing.assert_array_equal(b,get(key,seed=72))
            np.testing.assert_array_equal(b*.5,get(key,seed=72,strength=.5))
            self.assertFalse(np.array_equal(b,get(key,seed=71)))
            self.assertFalse(np.array_equal(b,get(key,seed=72,edge=1.4)))

    def test_mix(self):
        a=list(layers('mist=0.7+streets+cirrus=0.45',n=96))
        self.assertEqual([m['kind'] for b,m in a],['mist','streets','cirrus'])
        self.assertEqual([m['loading'] for b,m in a],[.7,1.,.45])
        for bad in ['fog+haze','thin+mist','mist=0.3+bogus','../mist+streets','fog=0+wispy']:
            with self.assertRaises(ValueError):list(layers(bad,n=96))

    def test_input(self):
        with self.assertRaises(ValueError):simulate('mist',self.clear,elev=0)
        with self.assertRaises(ValueError):simulate('fog',self.clear[:60])
        with self.assertRaises(ValueError):list(layers('cumulus',strength=-1))


if __name__=='__main__':
    unittest.main()

