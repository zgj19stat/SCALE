"""The census of high-probability possible hyperedges used to evaluate the comparison with CINE."""
from itertools import combinations
import unittest
from math import sqrt
import numpy as np
from scipy.special import expit
from scale.census import Census
from scale.evaluate import evaluate
from scale.generate import Graph
from scale.likelihood import Estimate, INNER

LABELS = ("cine", "orderwise")

def toy(m,n=14,scale=1.3):
    rng=np.random.default_rng([4409,n,m])
    truth=rng.normal(size=(n,3))
    g=Graph(truth,{m:-4.},{},{m:None},{},INNER,None,None)
    fits={name:Estimate(scale*rng.normal(size=truth.shape),{m:-3.}, {}) for name in LABELS}
    return g,fits

def logits(theta,intercept,edges):
    z=theta[edges,1:]
    m=edges.shape[1]
    return (intercept+theta[edges,0].sum(1)
            +sum((z[:,i]*z[:,j]).sum(1) for i,j in combinations(range(m),2))/sqrt(m*(m-1)))

class CensusTests(unittest.TestCase):
    def test_exact_against_enumerated_union(self):
        for m in (3,4,5):
            for scale in (.01,1.,3.):
                g,fits=toy(m,scale=scale)
                c=Census(g,fits,m,1000000)
                edges=np.array(list(combinations(range(14),m)),np.int32)
                val=np.array([logits(f.theta,f.beta[m],edges) for f in fits.values()])
                inside=(val>=c.cuts[:,None]).any(axis=0)
                self.assertEqual(c.size,int(inside.sum()))
                np.testing.assert_array_equal(c.contains(edges[:,::-1]),inside)
                err=(expit(val)-expit(logits(g.truth,g.beta[m],edges)))**2
                np.testing.assert_allclose(c.totals,err[:,inside].sum(axis=1),rtol=2e-12,atol=2.e-12)
                np.testing.assert_allclose(c.totals+err[:,~inside].sum(axis=1),err.sum(axis=1),rtol=2e-12)

    def test_work_limit_does_not_count_partial_pass(self):
        g,fits=toy(5)
        c=Census(g,fits,5,1000000,visit_limit=1)
        self.assertEqual(c.size,0)
        self.assertTrue(np.all(c.totals==0))
        self.assertTrue(np.all(np.isinf(c.cuts)))

    def test_fallback_retains_only_last_whole_census(self):
        g,fits=toy(5,n=80)
        for fit in fits.values():
            fit.theta[:]=0.
            fit.theta[:5,0]=.8
            fit.beta[5]=-5.9
        c=Census(g,fits,5,1_000_000,visit_limit=6)
        for name in LABELS:
            self.assertEqual([s["complete"] for s in c.steps[name]],[True,False])
        self.assertEqual(c.size,1)
        self.assertEqual(list(c.cuts),[-2.,-2.])
        edge=np.array([[0,1,2,3,4]],dtype=np.int32)
        expected=(expit(-1.9)-expit(logits(g.truth,g.beta[5],edge)))**2
        np.testing.assert_allclose(c.totals,[expected[0],expected[0]])

    def test_same_draws_and_diagnostic_algebra(self):
        g,fits=toy(3,n=206,scale=.7)
        for name,model in fits.items():
            model.beta[3]=-7.
        raw=evaluate(g,fits,105,4096)
        revised=evaluate(g,fits,105,4096,precision=True)
        for name in LABELS:
            old=raw[name]["evaluation_by_order"]["3"]
            new=revised[name]["evaluation_by_order"]["3"]
            diag=new["precision"]
            self.assertEqual(old["sample_sha256"],new["sample_sha256"])
            self.assertEqual(old["denominator"],new["denominator"])
            self.assertEqual(old["numerator"],diag["baseline"])
            self.assertEqual(old["rrmse_batch_cv"],diag["baseline_rrmse_batch_cv"])
            self.assertAlmostEqual(diag["exact"]+diag["residual"]["total"],new["numerator"]["total"],places=7)

    def test_identical_methods_and_grid_cell_boundaries(self):
        m=4
        g,fits=toy(m)
        x=fits['orderwise']
        x.theta[:]=0
        x.theta[:,1]=sqrt(2*sqrt(12))/(2*m)
        x.beta[m]=0.
        fits['cine']=x
        c=Census(g,fits,m,1000000)
        self.assertEqual(c.size,1001)
        self.assertEqual(*c.totals)

if __name__=="__main__":
    unittest.main()
