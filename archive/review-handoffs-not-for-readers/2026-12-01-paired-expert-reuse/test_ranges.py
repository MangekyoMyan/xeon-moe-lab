import unittest
from fixture import ranges
from paired_metrics import union,overlap,duration
class Ranges(unittest.TestCase):
    def test_dedup_and_tail(self):
        self.assertEqual(ranges([1,2,1,4,383],1024),[[1024,2560],[4096,1536],[383*1024,1024]])
    def test_union_changes_grouping(self):
        self.assertEqual(ranges({0,1,2},1024),[[0,3584]])
        self.assertEqual(ranges(set(range(384)),1024),[[0,384*1024]])
        self.assertEqual(ranges([0],128),[[0,256]])
    def test_half_open_interval(self):
        k=union([(0,4),(3,6)]);c=union([(4,7),(8,10)])
        self.assertEqual(duration(overlap(k,c)),2)
        self.assertEqual(overlap([(2,5)],[(5,8)]),[])
if __name__=='__main__':unittest.main()
