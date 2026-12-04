import torch

from metpert.models import VelocityMLP, flow_matching_loss, sample

M, B_DIM, G = 8, 4, 16


def _inputs(n=5):
    return torch.randn(n, M), torch.rand(n), torch.randn(n, M), torch.randn(n, B_DIM), torch.randn(n, G)


def test_output_shape_and_zero_init():
    model = VelocityMLP(M, B_DIM, G, hidden_dim=32, depth=2)
    v = model(*_inputs())
    assert v.shape == (5, M)
    assert torch.all(v == 0)  # output layer is zero-initialised


def test_without_background_ignores_b_ctrl():
    model = VelocityMLP(M, 0, G, hidden_dim=32, depth=2)
    x, t, m, _, g = _inputs()
    assert model(x, t, m, None, g).shape == (5, M)


def test_loss_backpropagates_to_all_parameters():
    model = VelocityMLP(M, B_DIM, G, hidden_dim=32, depth=2)
    torch.nn.init.normal_(model.out.weight, std=0.1)  # undo zero-init so gradients reach earlier layers
    x, _, m, b, g = _inputs()
    flow_matching_loss(model, x, m, b, g).backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_sample_shape_and_reproducibility():
    model = VelocityMLP(M, B_DIM, G, hidden_dim=32, depth=2)
    torch.nn.init.normal_(model.out.weight, std=0.1)
    _, _, m, b, g = _inputs()
    a = sample(model, m, b, g, num_steps=5, generator=torch.Generator().manual_seed(1))
    c = sample(model, m, b, g, num_steps=5, generator=torch.Generator().manual_seed(1))
    assert a.shape == m.shape
    assert torch.equal(a, c)


def test_learns_conditional_shift_on_toy_data():
    """After brief training, sampling must beat predicting 'no change', which requires using the
    conditioning and requires the loss and sampler to agree on the time convention."""
    torch.manual_seed(0)
    gene_embs = torch.randn(10, G)
    effect = torch.randn(G, M) / G**0.5

    def batch(n):
        m_ctrl, b_ctrl = torch.randn(n, M), torch.randn(n, B_DIM)
        gene_emb = gene_embs[torch.randint(10, (n,))]
        m_pert = m_ctrl + gene_emb @ effect + 0.1 * torch.randn(n, M)
        return m_pert, m_ctrl, b_ctrl, gene_emb

    model = VelocityMLP(M, B_DIM, G, hidden_dim=128, depth=3)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    for _ in range(600):
        loss = flow_matching_loss(model, *batch(256))
        opt.zero_grad()
        loss.backward()
        opt.step()
    m_pert, m_ctrl, b_ctrl, gene_emb = batch(1024)
    pred = sample(model.eval(), m_ctrl, b_ctrl, gene_emb, num_steps=30)
    assert (pred - m_pert).pow(2).mean() < 0.5 * (m_ctrl - m_pert).pow(2).mean()
