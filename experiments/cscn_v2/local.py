"""Induced teams, low-order counts and exact likelihood utilities."""
import numpy as np
from scale import tensor
from experiments.real_data.data import RealGraph
from experiments.real_data.design import Layer
from experiments.real_data.reference import full_layers

def induce(g, nodes):
    chosen = np.asarray(sorted(nodes))
    index = np.full(g.n, -1, dtype=np.int32)
    index[chosen] = np.arange(len(chosen), dtype=np.int32)
    obs = {}
    for k, edges in g.observed.items():
        e = index[edges % g.n]
        e = e[(e >= 0).all(1)]
        if g.directed:
            e[:, k[0] :] += len(chosen)
        obs[k] = np.unique(e, axis=0)
    return RealGraph(tuple(g.authors[i] for i in chosen), g.directed, obs)


def limited(g):
    return RealGraph(g.authors,g.directed,{k:e for k,e in g.observed.items() if (max(k)<=2 if g.directed else k<=3)})


def exact(g):
    layers={}
    for key,batches in full_layers(g).items():
        e,y,off,_=zip(*batches())
        layer=Layer(np.concatenate(e),np.concatenate(y),np.concatenate(off))
        assert not layer.offset.any() and len(layer.y)==tensor.risk_size(g.n,key)
        np.testing.assert_array_equal(layer.edges[layer.y],g.observed[key])
        layers[key]=layer
    return layers

def rebalance(obj, prior):
    # Fix W and z = A beta + d. The only part of the criterion that changes is
    # 0.5 * layer_ridge * (beta' P beta + ||z - A beta||^2), P=diag(0,1,...).
    A = obj.xmat
    x = obj.pack(prior)
    w, beta, d = obj.unpack(x)
    z = A @ beta + d
    P = np.eye(len(beta))
    P[0, 0] = 0.0
    b = np.linalg.solve(A.T @ A + P, A.T @ z)
    dev = z - A @ b
    assert max(abs(b).max(), abs(dev).max()) < 40.0
    np.testing.assert_allclose(A @ b + dev, z, atol=1.0e-13, rtol=0)
    np.testing.assert_allclose(A.T @ dev, P @ b, atol=1.0e-11, rtol=0)
    old = beta @ P @ beta + d @ d
    new = b @ P @ b + dev @ dev
    assert old >= new - 1.0e-10
    point = tensor.TensorEstimate(obj.n, w.copy(), b, dict(zip(obj.keys, dev, strict=True)), {})
    return point, 0.5 * obj.layer_ridge * (old - new)
