import numpy as np
import torch

from pinn import models, numpy_mlp, spring


def _net64(seed=0):
    torch.manual_seed(seed)
    return models.mlp().double()


def _data():
    t_data, _ = spring.data(spring.grid())
    return t_data[:, None], spring.exact(t_data)[:, None]


def test_param_count():
    assert sum(p.numel() for p in models.mlp().parameters()) == 2209


def test_forward_matches_torch():
    net = _net64()
    t = spring.grid()[:, None]
    x, _ = numpy_mlp.forward(numpy_mlp.params_from_torch(net), t)
    with torch.no_grad():
        ref = net(torch.from_numpy(t)).numpy()
    assert np.max(np.abs(x - ref)) < 1e-12


def test_grads_match_torch():
    net = _net64()
    t, x = _data()
    loss, grads = numpy_mlp.grads(numpy_mlp.params_from_torch(net), t, x)
    ref = ((net(torch.from_numpy(t)) - torch.from_numpy(x)) ** 2).mean()
    ref.backward()
    assert abs(loss - ref.item()) < 1e-14
    torch_grads = [p.grad.numpy() for p in net.parameters()]
    ours = [g for pair in grads for g in pair]
    for g, r in zip(ours, torch_grads, strict=True):
        assert np.max(np.abs(g - r)) / np.max(np.abs(r)) < 1e-10


def test_adam_matches_torch():
    net = _net64()
    t, x = _data()
    params = numpy_mlp.params_from_torch(net)
    state = None
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    tt, xx = torch.from_numpy(t), torch.from_numpy(x)
    for _ in range(50):
        _, g = numpy_mlp.grads(params, t, x)
        params, state = numpy_mlp.adam_step(params, g, state, lr=1e-3)
        opt.zero_grad()
        ((net(tt) - xx) ** 2).mean().backward()
        opt.step()
    for ours, ref in zip(params, numpy_mlp.params_from_torch(net), strict=True):
        for a, b in zip(ours, ref, strict=True):
            assert np.max(np.abs(a - b)) < 1e-10
