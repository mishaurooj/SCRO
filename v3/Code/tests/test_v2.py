import unittest
import torch
import numpy as np
from cardinal_v2.model import mask,nested,tilt,moment,calibrate,Risk,Completion,AutoregressiveCompletion,NeighbourCompletion,ShrinkageGaussian
from cardinal_v2.data import feature
from cardinal.model import crps
class TestV2(unittest.TestCase):
    def setUp(self):torch.manual_seed(42)
    def test_tilt(self):
        a=torch.randn(6,129,requires_grad=True);r=torch.tensor([.00001,.01,.1,.5,.9,.99999]);v=torch.linspace(0,1,129);q=tilt(a,r,v)
        self.assertLess(float(((q*v).sum(-1)-r).abs().max()),2e-5);crps(q,r,v).mean().backward();self.assertTrue(torch.isfinite(a.grad).all())
        p=calibrate(q.detach(),r,v,2,.1);self.assertLess(float(((p*v).sum(-1)-r).abs().max()),2e-5)
    def test_missing(self):
        r=Risk(4,5,16).eval();x=torch.randn(3,4,5);s=mask([1],4,'cpu');xx=x.clone();xx[:,1:]+=1000
        self.assertTrue(torch.allclose(r(x,s)[0],r(xx,s)[0]))
    def test_nested(self):
        s,u,t=nested(100,4,'cpu',True);self.assertTrue(((s<=u)&(u<=t)).all());self.assertTrue(((s!=u).any(1)&(u!=t).any(1)).all())
    def test_moment(self):
        w=torch.ones(10,2,3);r=torch.full((10,2),.2);self.assertAlmostEqual(float(moment(w,r)),.04,places=6)
    def test_features(self):
        for k in ['ecg','pcg','ppg']:
            x=np.sin(np.arange(30000)*.05)+.01*np.random.default_rng(42).normal(size=30000);f=feature(x,1000,k);self.assertEqual(f.shape,(40,));self.assertTrue(np.isfinite(f).all())
    def test_completion(self):
        m=Risk(4,3,16).eval();x=torch.randn(4,4,3);s,t=nested(3,4,'cpu');grid=torch.linspace(0,1,17)
        for variant in ['gaussian_mlp','conditional_vae','supervised_latent']:
            model=Completion(4,3,16,variant);loss=model.loss(x,s,t,m,torch.tensor([0,1,0,1]));loss.backward();q=model.distribution(x,s,t,m,grid,8);self.assertTrue(torch.allclose(q.sum(-1),torch.ones_like(q[...,0]),atol=1e-5))

    def test_other_comparators(self):
        r=Risk(4,3,16).eval().requires_grad_(False);x=torch.randn(8,4,3);s,t=nested(3,4,'cpu');g=torch.linspace(0,1,17)
        a=AutoregressiveCompletion(4,3,16);a.loss(x,s,t).backward()
        for model in [a,NeighbourCompletion(x[:4]),ShrinkageGaussian(x[:4])]:
            q=model.distribution(x[4:],s,t,r,g,8);self.assertTrue(torch.allclose(q.sum(-1),torch.ones_like(q[...,0]),atol=1e-5))
    def test_crps_exact(self):
        g=torch.tensor([0.,.5,1.]);q=torch.tensor([[.25,.5,.25]])
        self.assertAlmostEqual(float(crps(q,torch.tensor([.5]),g)),.0625,places=6)
