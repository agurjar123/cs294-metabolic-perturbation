"""Train the flow matching MLP on precomputed latents.

    uv run python scripts/train.py --data data/processed/train.pt --steps 3000

--data is a torch file holding a dict of float tensors with one row per training pair:
    m_pert (N, m_dim), m_ctrl (N, m_dim), b_ctrl (N, b_dim), gene_emb (N, gene_dim)
"""

import argparse
from pathlib import Path

import torch

from metpert.models import VelocityMLP, flow_matching_loss


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden-dim", type=int, default=512)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--no-background", action="store_true", help="condition on m_ctrl only")
    p.add_argument("--out", type=Path, default=Path("outputs/flow_mlp.pt"))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = torch.load(args.data)
    keys = ["m_pert", "m_ctrl", "gene_emb"] + ([] if args.no_background else ["b_ctrl"])
    data = {k: data[k].float().to(device) for k in keys}
    n = data["m_pert"].shape[0]
    model = VelocityMLP(
        m_dim=data["m_pert"].shape[1],
        b_dim=0 if args.no_background else data["b_ctrl"].shape[1],
        gene_dim=data["gene_emb"].shape[1],
        hidden_dim=args.hidden_dim,
        depth=args.depth,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    model.train()
    for step in range(1, args.steps + 1):
        idx = torch.randint(n, (args.batch_size,), device=device)
        loss = flow_matching_loss(
            model,
            data["m_pert"][idx],
            data["m_ctrl"][idx],
            None if args.no_background else data["b_ctrl"][idx],
            data["gene_emb"][idx],
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0 or step == 1:
            print(f"step {step:5d}  loss {loss.item():.4f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "args": vars(args)}, args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
