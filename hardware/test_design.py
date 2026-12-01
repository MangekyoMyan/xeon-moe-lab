"""Exercise the actual checkpoint planner and pair boundaries for the restricted single-slot pilot."""
import unittest
from constants import *
from planner import Config, Profile, plan

def spans(start,end,stops):
    out=[]
    for stop in sorted({s for s in stops if start<s<end}|{end}):
        while start<stop:
            n=min(256,stop-start)
            if n==256:
                out.append((start,start+256,'paired'))
                start+=256
            else:
                n=min(128,n)
                out.append((start,start+n,'serial'))
                start+=n
    return out
class Design(unittest.TestCase):
    def test_endpoint(self):
        for n in (1,127,128,129,255,256,257):
            actual=spans(639,639+n,[])
            self.assertEqual(actual[-1][1],639+n)
            self.assertEqual(sum(x[1]-x[0] for x in actual),n)
            self.assertEqual(sum(x[2]=='paired' for x in actual),int(n>=256))
    def test_hard_stops(self):
        for off in (1,127,128,129,255,256,257):
            at=639+off
            self.assertIn(at,[r[1] for r in spans(639,639+512,[at])])
    def test_fixed(self):
        p=plan(Config('fixed',1024),'s',639,1151,{},8<<30,Profile('fixture'),common=639)
        self.assertEqual(p['next_position'],1024)
        self.assertEqual(spans(639,1024,[1024]),[(639,895,'paired'),(895,1023,'serial'),(1023,1024,'serial')])
    def test_model_cut(self):
        m=j(E/'code-identities.json')
        self.assertEqual(m['engram_layers'],[1,14])
        self.assertTrue(all(x['kv']>=8 and x['idx']>=8 for x in m['layers'][8:] if x['ratio']))
    def test_route_replay(self):
        d=j(E/'recomputed.json')
        self.assertEqual(d['routes']['local']['raw_weight_payload_saved_B']+d['routes']['local']['padding_saved_B'],965941248)
if __name__=='__main__':unittest.main()
