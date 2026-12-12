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


def _autograd_derivs(net, t):
    tt = torch.from_numpy(t).requires_grad_(True)
    x = net(tt)
    x1 = torch.autograd.grad(x, tt, torch.ones_like(x), create_graph=True)[0]
    x2 = torch.autograd.grad(x1, tt, torch.ones_like(x1), create_graph=True)[0]
    return x, x1, x2


def _phys_t():
    return np.linspace(0, 1, 30)[:, None]


def test_derivs_match_autograd():
    net = _net64()
    t = _phys_t()
    x, x1, x2, _ = numpy_mlp.derivs(numpy_mlp.params_from_torch(net), t)
    rx, rx1, rx2 = (v.detach().numpy() for v in _autograd_derivs(net, t))
    for ours, ref in ((x, rx), (x1, rx1), (x2, rx2)):
        assert np.max(np.abs(ours - ref)) < 1e-12


def _torch_residual_loss(net, t, d=spring.D, w0=spring.W0):
    x, x1, x2 = _autograd_derivs(net, t)
    return ((x2 + 2 * d * x1 + w0**2 * x) ** 2).mean()


def _check_grads(ours, net):
    for g, p in zip([g for pair in ours for g in pair], net.parameters(), strict=True):
        r = p.grad.numpy()
        assert np.max(np.abs(g - r)) / np.max(np.abs(r)) < 1e-10


def test_physics_grads_match_autograd():
    net = _net64()
    t = _phys_t()
    loss, grads = numpy_mlp.physics_grads(numpy_mlp.params_from_torch(net), t, spring.D, spring.W0)
    ref = _torch_residual_loss(net, t)
    ref.backward()
    assert abs(loss - ref.item()) / ref.item() < 1e-12
    _check_grads(grads, net)


def test_pinn_grads_match_autograd():
    net = _net64(seed=3)
    t, x = _data()
    tp = _phys_t()
    loss, parts, grads = numpy_mlp.pinn_grads(
        numpy_mlp.params_from_torch(net), t, x, tp, spring.D, spring.W0, 1e-4)
    data = ((net(torch.from_numpy(t)) - torch.from_numpy(x)) ** 2).mean()
    phys = _torch_residual_loss(net, tp)
    ref = data + 1e-4 * phys
    ref.backward()
    assert abs(parts["data"] - data.item()) / data.item() < 1e-12
    assert abs(parts["physics"] - phys.item()) / phys.item() < 1e-12
    assert abs(loss - ref.item()) / ref.item() < 1e-12
    _check_grads(grads, net)


def test_pinn_adam_matches_torch():
    net = _net64()
    t, x = _data()
    tp = _phys_t()
    params = numpy_mlp.params_from_torch(net)
    state = None
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    tt, xx = torch.from_numpy(t), torch.from_numpy(x)
    for _ in range(50):
        _, _, g = numpy_mlp.pinn_grads(params, t, x, tp, spring.D, spring.W0, 1e-4)
        params, state = numpy_mlp.adam_step(params, g, state, lr=1e-3)
        opt.zero_grad()
        (((net(tt) - xx) ** 2).mean() + 1e-4 * _torch_residual_loss(net, tp)).backward()
        opt.step()
    for ours, ref in zip(params, numpy_mlp.params_from_torch(net), strict=True):
        for a, b in zip(ours, ref, strict=True):
            assert np.max(np.abs(a - b)) < 1e-10
