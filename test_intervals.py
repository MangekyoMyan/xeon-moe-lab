"""Positive and negative overlap controls on small, hand-computable timelines."""
import unittest
from trace_analysis import clip,union,partition,length,sweep_check

class IntervalTests(unittest.TestCase):
    def check(self,ks,cs,lo,hi,expected):
        # Clip activities from all streams to a single half-open observation interval first.
        trim=lambda xs:[(x,y) for a,b in xs for x,y in [clip(a,b,lo,hi)] if x<y]
        k,c=trim(ks),trim(cs)
        actual={name:length(v) for name,v in partition(union(k),union(c),lo,hi).items()}
        self.assertEqual(actual,expected)
        self.assertEqual(sweep_check(k,c,lo,hi),expected)
        self.assertEqual(sum(actual.values()),hi-lo)
    def test_overlapping_streams_and_same_kind_overlap(self):
        self.check([(0,5),(2,7),(9,11)],[(3,9),(4,6)],0,12,
                   dict(kernel_only=5,copy_only=2,both=4,neither=1))
    def test_clipped_ties_and_zero_length(self):
        self.check([(-4,2),(4,4),(5,9)],[(2,5),(8,12)],0,10,
                   dict(kernel_only=5,copy_only=4,both=1,neither=0))
    def test_empty_interval_between_records(self):
        self.check([(10,12)],[(2,4)],0,10,dict(kernel_only=0,copy_only=2,both=0,neither=8))
if __name__=='__main__':unittest.main()
