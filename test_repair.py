import unittest
import numpy as np
from repair import repair
from geometry_kernel import predict
class RepairTests(unittest.TestCase):
 def setUp(self):
  y,x=np.mgrid[-6:7,-6:7];self.g=np.stack([20*x+1000,20*y+1000,2000+2*x+3*y],-1).astype('f');self.y=y;self.x=x
 def test_affine(self):
  for s in (3,5):
   with self.subTest(s=s):
    h=np.maximum(abs(self.y),abs(self.x))<=s//2;a=self.g.copy();a[h]=-1;v=repair(a)
    self.assertTrue(np.array_equal(v[~h],a[~h]));self.assertTrue(np.allclose(v,self.g,atol=.001,rtol=0))
 def test_no_mutation_and_exact_core(self):
  a=self.g.copy();a[5:8,5:8]=-1;a[8:,8:,2]+=0.125;q=a.copy();v=repair(a);self.assertTrue(np.array_equal(a,q));self.assertTrue(np.array_equal(v,predict(q)));self.assertTrue(np.array_equal(v,repair(q)))
 def test_noncenter(self):
  a=self.g.copy();a[3:6,3:6]=-1
  with self.assertRaises(ValueError):repair(a)
 def test_partial_missing(self):
  a=self.g.copy();a[5:8,5:8]=-1;a[0,0,1]=-1
  with self.assertRaises(ValueError):repair(a)
 def test_bad_shape(self):
  with self.assertRaises(ValueError):repair(self.g[:12])
 def test_nan(self):
  a=self.g.copy();a[5:8,5:8]=-1;a[0,0,0]=np.nan
  with self.assertRaises(ValueError):repair(a)
if __name__=='__main__':unittest.main()
