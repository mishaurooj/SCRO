import unittest
import torch
from cardinal.model import tilt,crps,RiskModel,sample_pairs,sample_triples,Revision
class Core(unittest.TestCase):
    def test_tilt(self):
        a=torch.randn(40,65,requires_grad=True);r=torch.linspace(.001,.999,40,requires_grad=True)
        g=torch.linspace(0,1,65);q=tilt(a,r,g)
        self.assertLess(float(((q*g).sum(-1)-r).abs().max()),2e-5)
        (q*g.square()).sum().backward()
        self.assertTrue(torch.isfinite(a.grad).all());self.assertTrue(torch.isfinite(r.grad).all())
    def test_crps(self):
        g=torch.linspace(0,1,11);q=torch.zeros(1,11);q[0,3]=1
        self.assertAlmostEqual(float(crps(q,torch.tensor([.77]),g)),.47,places=6)
    def test_masks(self):
        s,t=sample_pairs(10,32,"cpu")
        self.assertTrue((~s|t).all());self.assertTrue((s!=t).any(-1).all())
        s,u,t=sample_triples(10,32,"cpu")
        self.assertTrue((~s|u).all() and (~u|t).all())
        self.assertTrue((s!=u).any(-1).all() and (u!=t).any(-1).all())
    def test_no_leak(self):
        m=RiskModel(16).eval();z=torch.randn(2,8,16);s=torch.rand(2,1,8)>.5
        zz=torch.where(s[:,0,:,None],z,torch.randn_like(z)*100)
        with torch.no_grad():
            r,h=m.predict(z,s);rr,hh=m.predict(zz,s)
        self.assertTrue(torch.allclose(r,rr,atol=1e-6))
        self.assertTrue(torch.allclose(h,hh,atol=1e-6))
    def test_wave_revision(self):
        m=RiskModel(16).eval();s,t=sample_pairs(1,2,"cpu")
        z=m.embed(torch.randn(1,4,6,2500),torch.randn(1,4,6,5000))
        l,h=m.predict(z,s)
        q=Revision(16,17,"coupled")(h,s,t,l.sigmoid())
        self.assertEqual(tuple(q.shape),(1,2,17))
        crps(q,torch.rand(1,2),torch.linspace(0,1,17)).mean().backward()
if __name__=="__main__":unittest.main()
