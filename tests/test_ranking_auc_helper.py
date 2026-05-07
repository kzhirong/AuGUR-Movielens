"""Phase 7 test: eval_ranking_scores_from_tensors splits history vs target.

Stubs the model with a callable that returns a position-marker tensor, then
verifies:
  - In interleaved mode the helper slices ranking outputs from positions 0::2.
  - History (logit, label) pairs cover only the in-history slots.
  - When target_ids + target_ratings are provided, the helper scatters target_id
    into past_ids[past_lengths] (so the model sees it) and reads the logit at
    that slot — one (logit, label) pair per row.
  - The history pool excludes the target slot.
"""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, ROOT)

import torch  # noqa: E402

from generative_recommenders.data.eval import (  # noqa: E402
    eval_ranking_scores_from_tensors,
)
from generative_recommenders.modeling.sequential.features import (  # noqa: E402
    SequentialFeatures,
)


class _StubModel(torch.nn.Module):
    """Stand-in for HSTU. Output[b, p, d] = p (broadcast over batch and dim)."""

    def __init__(self, d: int, item_emb_dim: int):
        super().__init__()
        self._d = d
        self._item_embedding_dim = item_emb_dim

    def get_item_embeddings(self, item_ids: torch.Tensor) -> torch.Tensor:
        return torch.zeros(*item_ids.shape, self._d)

    def forward(
        self,
        past_lengths,
        past_ids,
        past_embeddings,
        past_payloads,
    ) -> torch.Tensor:
        # Interleaved length = past_payloads["timestamps"].shape[1]; otherwise
        # just twice the per-item length so positions 0::2 vs 1::2 are distinct.
        seq_len = past_payloads["timestamps"].shape[1]
        B = past_ids.size(0)
        d = self._d
        pos = torch.arange(seq_len).view(1, seq_len, 1).expand(B, seq_len, d).float()
        return pos


class _IdentityRankingHead(torch.nn.Module):
    """Returns logits = mean(x, -1) so the position marker shows through."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(-1)


def main() -> None:
    D = 3
    past_lengths = torch.tensor([3], dtype=torch.long)
    past_ids = torch.tensor([[10, 20, 30, 0]], dtype=torch.long)
    ratings = torch.tensor([[5, 2, 4, 0]], dtype=torch.long)
    timestamps = torch.tensor([[100, 200, 300, 0]], dtype=torch.long)

    model = _StubModel(d=D, item_emb_dim=D)
    head = _IdentityRankingHead()
    click_threshold = 3

    # ---- Non-interleaved, history only ----
    seq_features = SequentialFeatures(
        past_lengths=past_lengths,
        past_ids=past_ids,
        past_embeddings=None,
        past_payloads={"timestamps": timestamps, "ratings": ratings},
    )
    h_log, h_lbl, t_log, t_lbl = eval_ranking_scores_from_tensors(
        model=model,
        ranking_head=head,
        seq_features=seq_features,
        click_threshold=click_threshold,
        target_ids=None,
        target_ratings=None,
        interleaved_clicks=False,
    )
    assert torch.equal(h_log, torch.tensor([0.0, 1.0, 2.0])), h_log
    assert torch.equal(h_lbl, torch.tensor([1, 0, 1])), h_lbl
    assert t_log.numel() == 0 and t_lbl.numel() == 0

    # ---- Interleaved, history only ----
    interleaved_timestamps = torch.tensor(
        [[100, 100, 200, 200, 300, 300, 0, 0]], dtype=torch.long
    )
    seq_features_il = SequentialFeatures(
        past_lengths=past_lengths,
        past_ids=past_ids,
        past_embeddings=None,
        past_payloads={"timestamps": interleaved_timestamps, "ratings": ratings},
    )
    h_log, h_lbl, t_log, t_lbl = eval_ranking_scores_from_tensors(
        model=model,
        ranking_head=head,
        seq_features=seq_features_il,
        click_threshold=click_threshold,
        target_ids=None,
        target_ratings=None,
        interleaved_clicks=True,
    )
    # 0::2 of length-8 = [0, 2, 4, 6]. History takes the first 3 → [0, 2, 4].
    assert torch.equal(h_log, torch.tensor([0.0, 2.0, 4.0])), h_log
    assert torch.equal(h_lbl, torch.tensor([1, 0, 1])), h_lbl
    assert t_log.numel() == 0 and t_lbl.numel() == 0

    # ---- Interleaved, with held-out target ----
    target_ids = torch.tensor([[42]], dtype=torch.long)         # held-out item
    target_ratings = torch.tensor([[4]], dtype=torch.long)      # → click=1
    h_log, h_lbl, t_log, t_lbl = eval_ranking_scores_from_tensors(
        model=model,
        ranking_head=head,
        seq_features=seq_features_il,
        click_threshold=click_threshold,
        target_ids=target_ids,
        target_ratings=target_ratings,
        interleaved_clicks=True,
    )
    # History pool unchanged — target slot is excluded from history.
    assert torch.equal(h_log, torch.tensor([0.0, 2.0, 4.0])), h_log
    assert torch.equal(h_lbl, torch.tensor([1, 0, 1])), h_lbl
    # Target slot: one (logit, label) pair per row.
    # Slice 0::2 of length-8 = [0, 2, 4, 6]; index past_lengths=3 → 6.
    assert t_log.shape == (1,) and t_log.item() == 6.0, t_log
    assert t_lbl.shape == (1,) and t_lbl.item() == 1, t_lbl

    print("phase 7 OK")


if __name__ == "__main__":
    main()
