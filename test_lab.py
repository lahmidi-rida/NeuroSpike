import unittest
import csv
from benchmark import ROOT, T, decide, np

class Checks(unittest.TestCase):
    def test_stop(self):
        s = np.zeros((T,2,10))
        s[:,0,1] = 1
        self.assertEqual(decide(s,.5)[1].tolist(),[3,23])
        s[3,0,2] = 2
        self.assertEqual(decide(s,.5)[1][0],5)

    def test_split(self):
        with np.load(ROOT/'splits.npz') as f:
            np.testing.assert_array_equal(np.sort(np.concatenate(list(f.values()))),np.arange(1797))

    def test_recompute(self):
        groups = {}
        with (ROOT/'predictions.csv').open() as f:
            for row in list(csv.reader(f))[1:]:
                groups.setdefault(tuple(row[:4]),[]).append(row[4:])
        self.assertEqual(len(groups),60)
        with (ROOT/'results.csv').open() as f:
            for row in list(csv.reader(f))[1:]:
                ids,y,p,t,s = np.array(groups.pop(tuple(row[:4])),int).T
                self.assertEqual(len(set(ids)),360)
                self.assertTrue(np.all((t>=4)&(t<=24)))
                np.testing.assert_allclose([(y==p).mean(),t.mean(),s.mean()],np.array(row[5:],float))
        self.assertFalse(groups)

if __name__=='__main__':
    unittest.main()
