"""Phase 9 test: configurable loss reduction.

Verifies that ``reduction="sum"`` on RankingBCELoss produces the literal sum
over masked positions (matching paper §4.1.2 formula L_ranking = Σ_u Σ_k BCE),
and that ``reduction="mean"`` matches the previous default. Also confirms the
gradient through the ranking head is non-zero in both modes.

(SampledSoftmaxLoss is exercised under the same code path, but its forward
requires fbgemm GPU ops, so we don't unit-test it on CPU.)
"""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, ROOT)

import torch  # noqa: E402

from generative_recommenders.modeling.sequential.autoregressive_losses import (  # noqa: E402
    RankingBCELoss,
)
from generative_recommenders.modeling.sequential.ranking_head import (  # noqa: E402
    RankingHead,
)


def main() -> None:
    torch.manual_seed(0)

    B, N, D = 2, 5, 4
    head = RankingHead(embedding_dim=D, hidden_dim=8, dropout_rate=0.0)
    head.eval()

    # 4 valid positions in row 0, 3 in row 1.
    output_embeddings = torch.randn(B, N, D, requires_grad=True)
    click_labels = torch.tensor(
        [[1, 0, 1, 0, 0],
         [0, 1, 0, 0, 0]], dtype=torch.long,
    )
    weights = torch.tensor(
        [[1, 1, 1, 1, 0],
         [1, 1, 1, 0, 0]], dtype=torch.float,
    )
    n_valid = weights.sum().item()
    assert n_valid == 7

    # ---- mean ----
    loss_mean_fn = RankingBCELoss(head, reduction="mean")
    mean_loss, _ = loss_mean_fn(output_embeddings, click_labels, weights)

    # ---- sum ----
    # New head instance to keep gradients clean; reuse the same parameters.
    head_sum = RankingHead(embedding_dim=D, hidden_dim=8, dropout_rate=0.0)
    head_sum.load_state_dict(head.state_dict())
    head_sum.eval()
    loss_sum_fn = RankingBCELoss(head_sum, reduction="sum")
    sum_loss, _ = loss_sum_fn(output_embeddings, click_labels, weights)

    # The exact relationship: sum = mean * n_valid.
    assert torch.allclose(sum_loss, mean_loss * n_valid, atol=1e-5), (
        sum_loss.item(), mean_loss.item() * n_valid,
    )

    # ---- backward in both modes produces gradients ----
    loss_mean_fn.zero_grad()
    output_embeddings.grad = None
    mean_loss.backward()
    g_mean = output_embeddings.grad.clone()
    assert g_mean.abs().sum() > 0

    output_embeddings.grad = None
    sum_loss.backward()
    g_sum = output_embeddings.grad.clone()
    assert g_sum.abs().sum() > 0

    # Gradient ratio should equal n_valid up to floating-point noise.
    ratio = g_sum.abs().sum() / g_mean.abs().sum()
    assert abs(ratio.item() - n_valid) < 0.1 * n_valid, ratio.item()

    # ---- bad reduction is rejected ----
    try:
        RankingBCELoss(head, reduction="prod")
        raise AssertionError("expected reject for invalid reduction")
    except AssertionError as e:
        msg = str(e)
        if "expected reject" in msg:
            raise
        # ok — got the in-class assert

    print("phase 9 OK")


if __name__ == "__main__":
    main()
