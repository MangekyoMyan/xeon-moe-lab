import unittest
from layer_metrics import merge,intersection,span
class Intervals(unittest.TestCase):
    def test_async_both_streams(self):
        c=merge([(0,4),(3,7),(11,12)]);k=merge([(1,3),(2,5),(8,10)])
        self.assertEqual(span(intersection(c,k)),4)
        self.assertEqual(span(c),8)
    def test_touch_is_not_overlap(self):
        self.assertEqual(intersection(merge([(0,2),(4,5)]),merge([(2,4)])),[])
if __name__=='__main__':unittest.main()
