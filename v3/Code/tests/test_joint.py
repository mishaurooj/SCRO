import unittest
import torch
import numpy as np
from cardinal_v2.joint import JointRisk,fit_joint,analytic,simplex_fit
from cardinal_v2.model import Risk,mask
from cardinal.model import crps

class TestJoint(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42);self.x=torch.randn(100,4,5);self.y=(self.x[:,0,0]+self.x[:,1,0]>0).long();self.fit=np.arange(70);self.val=np.arange(70,90)
        self.model=fit_joint(self.x,self.y,self.fit,self.val,16,2)
    def test_prior(self):
        r,_=self.model(self.x[90:],mask([0],4,'cpu'));self.assertTrue(torch.allclose(r,torch.full_like(r,float(self.y[self.fit].float().mean()))))
    def test_no_missing_leak(self):
        s=mask([3],4,'cpu');x=self.x[90:];z=x.clone();z[:,2:]+=999
        r,h=self.model(x,s);rr,hh=self.model(z,s);self.assertTrue(torch.allclose(r,rr));self.assertTrue(torch.allclose(h,hh))
    def test_nested_gain(self):
        for i in range(16):
            for j in range(16):
                if i&j==i:self.assertGreaterEqual(float(self.model.information[j]-self.model.information[i]),-1e-5)
    def test_analytic_grid(self):
        s=mask([0,1,3],4,'cpu');t=mask([15,7,15],4,'cpu');r,_=self.model(self.x[90:],s);g=torch.linspace(0,1,129);q=analytic(self.model,r,s,t,g)
        self.assertTrue(torch.isfinite(q).all());self.assertLess(float((q.sum(-1)-1).abs().max()),1e-6);self.assertLess(float(((q*g).sum(-1)-r).abs().max()),2e-6)
    def test_gaussian_oracle(self):
        # Independent Monte Carlo check of the analytic conditional law under known Bayes model.
        model=Risk(8,1,16,True).eval();s=mask([0],8,'cpu');t=mask([255],8,'cpu');r=torch.tensor([[.3]]);g=torch.linspace(0,1,129);q=analytic(model,r,s,t,g,False)[0,0]
        a=torch.linspace(.2,1.,8);y=(torch.rand(100000)<.3).float();x=(2*y[:,None]-1)*a+torch.randn(100000,8);p=(torch.logit(r)[0,0]+(2*x*a).sum(-1)).sigmoid();cdf=(p[:,None]<=((g[:-1]+g[1:])/2)).float().mean(0)
        self.assertLess(float((cdf-q.cumsum(-1)[:-1]).abs().max()),.01)
    def test_simplex(self):
        grid=torch.linspace(0,1,3);q=torch.tensor([[[[0.,1.,0.],[1.,0.,0.],[0.,0.,1.]]]]);w=simplex_fit(q,torch.tensor([[.5]]),grid);self.assertGreater(w[0],.999);self.assertAlmostEqual(sum(w),1.)
    def test_crps(self):
        s=mask([0,1],4,'cpu');t=mask([15,7],4,'cpu');r,_=self.model(self.x[90:],s);rt,_=self.model(self.x[90:],t);g=torch.linspace(0,1,129);q=analytic(self.model,r,s,t,g);self.assertTrue((crps(q,rt,g)>=0).all())
