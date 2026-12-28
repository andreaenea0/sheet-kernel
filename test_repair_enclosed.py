import unittest
import numpy as np
from geometry_kernel import predict
from repair import repair
from repair_enclosed import repair_enclosed


class EnclosedTests(unittest.TestCase):
    def setUp(self):
        self.base = np.stack((*np.meshgrid(np.arange(13), np.arange(13), indexing='xy'), np.full((13,13), 100.)), axis=-1).astype('f') + 100

    def masked(self, coords):
        q = self.base.copy()
        for a,b in coords:
            q[a,b] = -1
        return q

    def test_irregular_and_small(self):
        for c in [[(6,6)],[(6,6),(6,7),(7,7)],[(4,4),(4,5),(5,5),(5,6)]]:
            with self.subTest(c=c):
                q = self.masked(c)
                v = repair_enclosed(q)
                m = np.all(q == -1, axis=-1)
                self.assertTrue(np.array_equal(v[~m].view(np.uint32), q[~m].view(np.uint32)))
                self.assertTrue(np.array_equal(v, predict(q)))

    def test_legacy_central_bitwise(self):
        for s in (3,5):
            with self.subTest(s=s):
                y,x = np.mgrid[-6:7,-6:7]
                m = np.maximum(abs(y),abs(x)) <= s//2
                q = self.base.copy(); q[m] = -1
                self.assertTrue(np.array_equal(repair_enclosed(q).view(np.uint32), repair(q).view(np.uint32)))

    def test_reject_invalid_masks(self):
        for c in [[],[(1,6)],[(4,4),(8,8)],[(i,j) for i in range(3,9) for j in range(3,9)]]:
            with self.subTest(c=c):
                with self.assertRaises(ValueError):
                    repair_enclosed(self.masked(c))
        q = self.base.copy(); q[6,6,0] = -1
        with self.assertRaises(ValueError): repair_enclosed(q)
        q = self.masked([(6,6)]); q[7,7,0] = np.nan
        with self.assertRaises(ValueError): repair_enclosed(q)
        with self.assertRaises(ValueError): repair_enclosed(self.masked([(6,6)]).astype('d'))

if __name__ == '__main__':
    unittest.main()
