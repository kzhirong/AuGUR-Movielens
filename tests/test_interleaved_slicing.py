"""Phase 4+5 test: interleaved output slicing aligns with the paper.

Verifies:
  - slice_interleaved_outputs splits a [B, 2N, D] tensor into ranking
    (positions 0::2 -> e^b'_k) and retrieval (positions 1::2 -> e^i'_{k+1}) views.
  - The retrieval view's last slot is e^i'_{n+1}, which the caller drops to
    get the paper-strict k=2..n training set (n-1 supervision targets).
  - Ranking output for position k corresponds to seeing item i_k (output
    after position 2k-1, i.e. seq_embeddings[:, 2k-2, :]) — verified by
    constructing seq_embeddings whose value at each position equals the
    position index, then asserting the slice values.
"""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, ROOT)

import torch  # noqa: E402

from generative_recommenders.modeling.sequential.features import (  # noqa: E402
    slice_interleaved_outputs,
)


def main() -> None:
    B, n, D = 2, 4, 3   # interleaved length = 2n = 8

    # Build a synthetic [B, 2n, D] where seq[b, p, d] = p (position index, broadcast)
    pos = torch.arange(2 * n).view(1, 2 * n, 1).expand(B, 2 * n, D).float()
    seq_embeddings = pos.clone()

    ranking_view, retrieval_view = slice_interleaved_outputs(seq_embeddings)
    assert ranking_view.shape == (B, n, D), ranking_view.shape
    assert retrieval_view.shape == (B, n, D), retrieval_view.shape

    # Ranking outputs are at 0-indexed positions 0, 2, 4, 6 (paper: e^b'_1..e^b'_4).
    expected_ranking_positions = torch.tensor([0, 2, 4, 6], dtype=torch.float)
    assert torch.equal(ranking_view[0, :, 0], expected_ranking_positions)

    # Retrieval outputs are at 0-indexed positions 1, 3, 5, 7 (paper: e^i'_2..e^i'_{n+1}).
    expected_retrieval_positions = torch.tensor([1, 3, 5, 7], dtype=torch.float)
    assert torch.equal(retrieval_view[0, :, 0], expected_retrieval_positions)

    # Paper-strict retrieval drops the last slot (we don't train e^i'_{n+1}).
    retrieval_train = retrieval_view[:, :-1, :]
    assert retrieval_train.shape == (B, n - 1, D)
    assert torch.equal(
        retrieval_train[0, :, 0], torch.tensor([1, 3, 5], dtype=torch.float)
    )

    # ---- supervision indexing sanity ----
    # Suppose past_ids = [10, 20, 30, 40] for one row (1-indexed items i_1..i_n).
    past_ids = torch.tensor([[10, 20, 30, 40]], dtype=torch.long)
    # Retrieval supervision in non-interleaved style uses past_ids[:, 1:] = [20, 30, 40]
    # which are i_2..i_n. Paper-strict retrieval predicts i_2..i_n from
    # retrieval_view[:, :-1, :] = e^i'_2..e^i'_n. Shapes match.
    sup_ids = past_ids[:, 1:]
    assert tuple(sup_ids.shape) == (1, n - 1)
    # Time axis (index 1) must match the retrieval-train view's time axis.
    assert sup_ids.shape[1] == retrieval_train.shape[1]

    # ---- ranking labels ----
    # Ratings -> binary clicks for k=1..n.
    ratings = torch.tensor([[5, 2, 4, 3]], dtype=torch.long)
    click_threshold = 3
    click_labels = (ratings > click_threshold).long()
    expected = torch.tensor([[1, 0, 1, 0]], dtype=torch.long)  # b_1..b_n
    assert torch.equal(click_labels, expected)
    # n axis must match (B varies across the synthetic builders in this test)
    assert click_labels.shape[1] == ranking_view.shape[1]

    print("phase 4+5 OK")


if __name__ == "__main__":
    main()
