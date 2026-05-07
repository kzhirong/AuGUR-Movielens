"""Verify eval_ranking_scores_from_tensors's jagged-bounds fix.

Two properties this nails down:

1. **hist vs target are read from disjoint positions.** They are not the same
   pool reduced two ways. `hist_logits` is gathered over positions
   0..past_lengths-1 (excluding past_lengths); `target_logits` is gathered
   exactly at past_lengths.

2. **The `past_lengths + 1` fix actually puts the target slot inside HSTU's
   jagged range.** The old bug was: scatter the target into past_ids[past_lengths]
   but pass un-incremented past_lengths to the model. Real HSTU's
   `dense_to_jagged → ...→ jagged_to_padded_dense` round-trip then zeros
   positions >= effective_length, so the head read a constant on the target
   slot and AUC(tgt) ~ 0.5.

We can't run real HSTU on CPU (fbgemm is CUDA-only), so we use a stub model
that imitates that truncation behavior:
    output[b, p, :] = position_marker(p)  if p < effective_length(b)
                    = 0                   otherwise
That mirrors what HSTU's output looks like after the jagged round-trip. We
then verify that the eval helper produces meaningful target logits with the
fix, and demonstrate (by manually calling with the *old* un-incremented
past_lengths) that the target slot would otherwise be zeroed.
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


class _JaggedAwareStubModel(torch.nn.Module):
    """Mimics HSTU's jagged-truncation contract.

    Real HSTU (interleaved): preprocessor returns `past_lengths * 2`, the body
    operates jagged on positions 0..2*past_lengths-1, and `jagged_to_padded_dense`
    pads back to 2N with zeros. Real HSTU (non-interleaved): same with
    expansion=1.

    For diagnostic purposes the stub emits per-position markers (so we can
    distinguish "real output" from "zeroed-by-truncation"):
        output[b, p, d] = (p + 1)   if p < effective_length(b)
                        = 0          otherwise
    """

    def __init__(self, d: int, item_emb_dim: int, expansion: int):
        super().__init__()
        self._d = d
        self._item_embedding_dim = item_emb_dim
        self._expansion = expansion  # 1 for non-interleaved, 2 for interleaved

    def get_item_embeddings(self, item_ids: torch.Tensor) -> torch.Tensor:
        return torch.zeros(*item_ids.shape, self._d)

    def forward(self, past_lengths, past_ids, past_embeddings, past_payloads):
        # preprocessor would have multiplied past_lengths by self._expansion;
        # here we just take the expansion factor from the payload shape.
        ts_len = past_payloads["timestamps"].shape[1]
        B = past_ids.size(0)
        N = past_ids.size(1)
        # Effective per-row length the model "operates on" (jagged inside HSTU).
        eff_lengths = past_lengths * self._expansion  # shape [B]
        # Position-marker output, then zero out past the per-row effective length.
        pos = torch.arange(ts_len).view(1, ts_len, 1).expand(B, ts_len, self._d).float()
        valid = (
            torch.arange(ts_len).view(1, ts_len) < eff_lengths.view(-1, 1)
        ).unsqueeze(-1).float()
        return pos * valid + 1.0 * valid  # +1 so position 0 isn't ambiguous with zero


class _IdentityRankingHead(torch.nn.Module):
    """Mean over D so the position marker shows through as the logit."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(-1)


def _make_features(past_lengths, past_ids, ratings, interleaved):
    """Pack into SequentialFeatures, doubling timestamps for interleaved mode."""
    N = past_ids.size(1)
    ts = torch.arange(1, N + 1).unsqueeze(0).expand_as(past_ids).long()
    if interleaved:
        # Mirror what `interleave_payload_with_clicks` does for timestamps.
        ts = ts.unsqueeze(2).expand(-1, -1, 2).reshape(past_ids.size(0), N * 2)
    return SequentialFeatures(
        past_lengths=past_lengths,
        past_ids=past_ids,
        past_embeddings=None,
        past_payloads={"timestamps": ts, "ratings": ratings},
    )


def test_hist_and_target_are_disjoint_positions() -> None:
    """hist_logits and target_logits read from different positions of the
    logits tensor — verified by giving each logit position a unique value
    and checking the resulting (hist, target) tensors don't overlap."""
    past_lengths = torch.tensor([3], dtype=torch.long)
    past_ids = torch.tensor([[10, 20, 30, 0]], dtype=torch.long)
    ratings = torch.tensor([[5, 2, 4, 0]], dtype=torch.long)
    target_ids = torch.tensor([[42]], dtype=torch.long)
    target_ratings = torch.tensor([[5]], dtype=torch.long)

    feats = _make_features(past_lengths, past_ids, ratings, interleaved=True)
    model = _JaggedAwareStubModel(d=3, item_emb_dim=3, expansion=2)
    head = _IdentityRankingHead()

    h_log, h_lbl, t_log, t_lbl = eval_ranking_scores_from_tensors(
        model=model,
        ranking_head=head,
        seq_features=feats,
        click_threshold=3,
        target_ids=target_ids,
        target_ratings=target_ratings,
        interleaved_clicks=True,
    )

    # Interleaved logits = stub output sliced 0::2; positions are 1, 3, 5, 7
    # (per the stub: marker = ts position + 1). Slice [0::2] gives [1, 3, 5, 7].
    # past_lengths=3 → history positions [0,1,2] → logit values [1, 3, 5].
    # Target position = past_lengths=3 → logit value 7.
    assert h_log.tolist() == [1.0, 3.0, 5.0], h_log
    assert t_log.item() == 7.0, t_log
    # And: target logit is NOT in hist logits. They are disjoint.
    assert t_log.item() not in h_log.tolist()
    assert h_lbl.tolist() == [1, 0, 1]    # ratings 5,2,4 vs threshold 3
    assert t_lbl.item() == 1              # target rating 5 > 3


def test_target_slot_is_inside_jagged_range_after_fix() -> None:
    """With past_lengths_for_forward = past_lengths + 1, the model sees
    position 2*past_lengths and produces a real (non-zero) output there.

    Without the fix the stub model (which mimics HSTU's truncation) would
    have zeroed that slot, and target_logits would have been a constant
    across all rows (the head's bias)."""
    past_lengths = torch.tensor([3, 5], dtype=torch.long)
    past_ids = torch.tensor(
        [
            [10, 20, 30, 0, 0, 0, 0],
            [11, 22, 33, 44, 55, 0, 0],
        ],
        dtype=torch.long,
    )
    ratings = torch.tensor(
        [
            [5, 2, 4, 0, 0, 0, 0],
            [4, 5, 2, 5, 4, 0, 0],
        ],
        dtype=torch.long,
    )
    target_ids = torch.tensor([[42], [99]], dtype=torch.long)
    target_ratings = torch.tensor([[5], [2]], dtype=torch.long)

    feats = _make_features(past_lengths, past_ids, ratings, interleaved=True)
    model = _JaggedAwareStubModel(d=4, item_emb_dim=4, expansion=2)
    head = _IdentityRankingHead()

    _, _, t_log, t_lbl = eval_ranking_scores_from_tensors(
        model=model,
        ranking_head=head,
        seq_features=feats,
        click_threshold=3,
        target_ids=target_ids,
        target_ratings=target_ratings,
        interleaved_clicks=True,
    )

    # Stub: pos marker = ts_pos + 1, then zero past effective_length.
    # Effective_length per row (with the fix) = (past_lengths + 1) * 2 = 8, 12.
    # Slice 0::2 of length-14 = positions [0,2,4,...,12] → markers [1,3,5,7,9,11,13].
    # Target at index past_lengths in the sliced view:
    #   row 0: index 3 → marker 7
    #   row 1: index 5 → marker 11
    assert t_log.tolist() == [7.0, 11.0], t_log
    assert t_lbl.tolist() == [1, 0]
    # Per-row distinct → not a constant. This is the property the bug killed.
    assert t_log[0] != t_log[1], "target logits are constant — fix didn't take effect"


def test_target_slot_would_be_zero_without_fix() -> None:
    """Demonstrates the original bug. Manually call the model with the OLD
    (un-incremented) past_lengths and verify the stub zeros out the target
    slot — exactly what real HSTU does, and what produced the constant
    target logits / AUC ~ 0.5 in the previous run.

    This isn't testing eval.py — it's pinning down the failure mode the fix
    addresses, so anyone reading this test understands why the +1 matters.
    """
    past_lengths = torch.tensor([3], dtype=torch.long)
    past_ids = torch.tensor([[10, 20, 30, 42, 0, 0]], dtype=torch.long)  # target at idx 3
    ts = torch.arange(1, 7).unsqueeze(0).long()
    ts_doubled = ts.unsqueeze(2).expand(-1, -1, 2).reshape(1, 12)

    model = _JaggedAwareStubModel(d=4, item_emb_dim=4, expansion=2)
    out = model(
        past_lengths=past_lengths,  # ← OLD behavior: not +1
        past_ids=past_ids,
        past_embeddings=None,
        past_payloads={"timestamps": ts_doubled, "ratings": None},
    )
    # Effective length under OLD behavior = 3 * 2 = 6. Stub zeros positions >= 6.
    # Slice 0::2 → indices [0,2,4,6,8,10]; first three are inside the jagged
    # range, last three are zero. Target index = past_lengths = 3 → out[:, 6, :]
    # which is zeroed.
    head_input_at_target = out[:, 0::2, :][:, 3, :]  # would feed the head
    assert torch.equal(head_input_at_target, torch.zeros(1, 4)), (
        f"expected zeros at the un-trained target slot under the old behavior, "
        f"got {head_input_at_target}"
    )


def test_non_interleaved_mode_also_uses_the_fix() -> None:
    """Same fix applies to the non-interleaved path. Verify the bug there
    too: scatter target into past_ids[past_lengths], pass past_lengths+1, and
    confirm the stub returns a non-zero output at the target slot."""
    past_lengths = torch.tensor([3], dtype=torch.long)
    past_ids = torch.tensor([[10, 20, 30, 0, 0]], dtype=torch.long)
    ratings = torch.tensor([[5, 2, 4, 0, 0]], dtype=torch.long)
    target_ids = torch.tensor([[42]], dtype=torch.long)
    target_ratings = torch.tensor([[5]], dtype=torch.long)

    feats = _make_features(past_lengths, past_ids, ratings, interleaved=False)
    model = _JaggedAwareStubModel(d=3, item_emb_dim=3, expansion=1)
    head = _IdentityRankingHead()

    h_log, h_lbl, t_log, t_lbl = eval_ranking_scores_from_tensors(
        model=model,
        ranking_head=head,
        seq_features=feats,
        click_threshold=3,
        target_ids=target_ids,
        target_ratings=target_ratings,
        interleaved_clicks=False,
    )
    # Non-interleaved logits = stub output (no 0::2 slice). Markers at positions
    # 0..3 with effective length = past_lengths+1 = 4 → values [1, 2, 3, 4].
    # History positions [0,1,2] → [1, 2, 3]; target position = 3 → 4.
    assert h_log.tolist() == [1.0, 2.0, 3.0], h_log
    assert t_log.item() == 4.0, t_log
    assert t_log.item() not in h_log.tolist()


def main() -> None:
    test_hist_and_target_are_disjoint_positions()
    print("disjoint positions OK")
    test_target_slot_is_inside_jagged_range_after_fix()
    print("target slot in-range after fix OK")
    test_target_slot_would_be_zero_without_fix()
    print("old-behavior failure mode pinned OK")
    test_non_interleaved_mode_also_uses_the_fix()
    print("non-interleaved fix OK")
    print("test_eval_target_jagged_bounds OK")


if __name__ == "__main__":
    main()
