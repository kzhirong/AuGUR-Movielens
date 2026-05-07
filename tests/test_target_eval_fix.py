"""Phase 8 test: eval_ranking_scores_from_tensors target-eval fix.

Background
----------
The bug fixed by this test: in interleaved mode the click preprocessor returns
``past_lengths * 2`` as the effective jagged length. HSTU's
``jagged_to_padded_dense`` zeros out positions past the jagged range. The
ranking helper used to scatter ``target_ids`` into ``past_ids[past_lengths]``
but pass the original ``past_lengths`` to the forward — so the scattered
target sat at interleaved position ``2*past_lengths``, exactly *outside* the
jagged range. Its output was always 0, the ranking head saw the same
constant input for every user, and AUC(target) was structurally pinned to
~0.5 regardless of training.

The fix is to pass ``past_lengths + 1`` so the target slot is included in the
jagged range. Timestamps are already correctly populated by
``movielens_seq_features_from_row`` (which scatters ``target_timestamps`` into
``historical_timestamps[past_lengths]``), and doubling that puts the right
timestamp at interleaved position ``2*past_lengths``.

This test simulates HSTU's jagged-padding behavior with a stub model and
verifies the fix end-to-end.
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


class _JaggedStubModel(torch.nn.Module):
    """Stand-in for HSTU that reproduces jagged-padded-dense behavior.

    For each row b, output[b, p, :] = sentinel(p) for p < jagged_length[b],
    and zero for p >= jagged_length[b]. The jagged_length is taken directly
    from the past_lengths argument the helper passes (which the real
    preprocessor would then double internally). To match that, the stub
    multiplies past_lengths by ``expansion`` (1 for non-interleaved, 2 for
    interleaved) before applying the cutoff.
    """

    def __init__(self, d: int, item_emb_dim: int, expansion: int):
        super().__init__()
        self._d = d
        self._item_embedding_dim = item_emb_dim
        self._expansion = expansion

    def get_item_embeddings(self, item_ids: torch.Tensor) -> torch.Tensor:
        # Use the item id as the embedding marker, broadcast across D.
        return item_ids.float().unsqueeze(-1).expand(*item_ids.shape, self._d)

    def forward(
        self,
        past_lengths,
        past_ids,
        past_embeddings,
        past_payloads,
    ) -> torch.Tensor:
        # Real HSTU forward shape is (B, full_seq_len, D) where full_seq_len
        # equals invalid_attn_mask.size(-1). For the stub we just use the
        # interleaved length implied by past_payloads["timestamps"].
        seq_len = past_payloads["timestamps"].shape[1]
        B = past_ids.size(0)
        d = self._d

        # Sentinel: distinguish "real" output positions per row from padded ones.
        # output[b, p, :] = (b + 1) * 1000 + p if p < expansion * past_lengths[b],
        # else 0. Each row gets a row-distinct sentinel so different rows yield
        # different gather results (otherwise the test for "varies across users"
        # is trivially satisfied by any stub).
        pos = torch.arange(seq_len).view(1, seq_len)             # (1, seq_len)
        row_marker = (torch.arange(B) + 1).view(B, 1) * 1000.0   # (B, 1)
        markers = (row_marker + pos.float()).unsqueeze(-1).expand(B, seq_len, d)

        jagged_lengths = past_lengths * self._expansion           # (B,)
        valid = (pos.expand(B, seq_len) < jagged_lengths.view(-1, 1))
        out = torch.where(valid.unsqueeze(-1), markers, torch.zeros_like(markers))
        return out


class _LinearRankingHead(torch.nn.Module):
    """Bias-only-when-zero head: returns mean(x, -1) so reading a zero vector
    gives a constant (the head's bias would be 0 here, deterministically the
    same value for every user). Reading a non-zero sentinel gives a per-row
    distinct value."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(-1)


def _reproduce_bug_via_helper(
    interleaved_clicks: bool,
    past_ids,
    past_lengths,
    ratings,
    target_ids,
    target_ratings,
    timestamps_for_forward,
):
    expansion = 2 if interleaved_clicks else 1
    model = _JaggedStubModel(d=4, item_emb_dim=4, expansion=expansion)
    head = _LinearRankingHead()
    seq_features = SequentialFeatures(
        past_lengths=past_lengths,
        past_ids=past_ids,
        past_embeddings=None,
        past_payloads={"timestamps": timestamps_for_forward, "ratings": ratings},
    )
    return eval_ranking_scores_from_tensors(
        model=model,
        ranking_head=head,
        seq_features=seq_features,
        click_threshold=3,
        target_ids=target_ids,
        target_ratings=target_ratings,
        interleaved_clicks=interleaved_clicks,
    )


def main() -> None:
    # Two users with different past_lengths so any "constant target logit" bug
    # is detectable as identical target_logits across rows.
    past_ids = torch.tensor(
        [
            [11, 12, 13, 0, 0, 0, 0, 0],
            [21, 22, 23, 24, 25, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    ratings = torch.tensor(
        [
            [4, 2, 5, 0, 0, 0, 0, 0],
            [3, 4, 1, 5, 2, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    past_lengths = torch.tensor([3, 5], dtype=torch.long)
    target_ids = torch.tensor([[91], [92]], dtype=torch.long)
    target_ratings = torch.tensor([[5], [2]], dtype=torch.long)

    # Non-interleaved timestamps: per-item, length 8.
    ts = torch.tensor(
        [
            [100, 200, 300, 400, 0, 0, 0, 0],
            [10, 20, 30, 40, 50, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    # Interleaved timestamps: doubled to length 16.
    interleaved_ts = ts.unsqueeze(2).expand(*ts.shape, 2).reshape(*ts.shape[:-1], -1)

    # ---- Interleaved + target eval ----
    h_log, h_lbl, t_log, t_lbl = _reproduce_bug_via_helper(
        interleaved_clicks=True,
        past_ids=past_ids,
        past_lengths=past_lengths,
        ratings=ratings,
        target_ids=target_ids,
        target_ratings=target_ratings,
        timestamps_for_forward=interleaved_ts,
    )
    # In interleaved with the fix, jagged length is 2*(past_lengths+1).
    # Slice 0::2 of stub output gives positions [0, 2, 4, 6, 8, 10, 12, 14].
    # For row 0 (past_lengths=3, +1 → fwd_lengths=4, jagged 8): valid positions
    #   0..7. After slicing 0::2 → positions [0, 2, 4, 6] valid; [8, 10, 12, 14] zero.
    # Target logit for row 0 reads slice index past_lengths=3 = position 6 (valid).
    # For row 1 (past_lengths=5, +1 → fwd_lengths=6, jagged 12): valid 0..11.
    # Slice 0::2 → positions [0, 2, 4, 6, 8, 10] valid. Target at slice index 5
    # = position 10 (valid).
    # Stub markers: row 0 pos 6 = 1006; row 1 pos 10 = 2010.
    # Head returns mean = same value (D-dim broadcast).
    assert t_log.shape == (2,), t_log.shape
    assert t_log[0].item() == 1006.0, t_log[0].item()
    assert t_log[1].item() == 2010.0, t_log[1].item()
    # Distinct → fix is working. Without the fix, both would have been zero
    # (target slot outside jagged range) and identical.
    assert t_log[0] != t_log[1], "target logits should vary across users"

    # Target labels: row 0 rating 5 > 3 → click(1); row 1 rating 2 ≤ 3 → 0.
    assert torch.equal(t_lbl, torch.tensor([1, 0])), t_lbl

    # History logits unaffected: only history positions, which are within
    # jagged range either way (the fix doesn't move them).
    # Row 0 has 3 valid history slots → 3 history logits. Row 1 has 5.
    assert h_log.shape[0] == 8, h_log.shape  # 3 + 5

    # ---- Non-interleaved + target eval (sanity) ----
    h_log, h_lbl, t_log, t_lbl = _reproduce_bug_via_helper(
        interleaved_clicks=False,
        past_ids=past_ids,
        past_lengths=past_lengths,
        ratings=ratings,
        target_ids=target_ids,
        target_ratings=target_ratings,
        timestamps_for_forward=ts,
    )
    # In non-interleaved with the fix, jagged length is past_lengths+1.
    # No slicing → output position = slice index.
    # Row 0: fwd_lengths=4, valid 0..3. Target at slice index 3 = pos 3 (valid). marker=1003.
    # Row 1: fwd_lengths=6, valid 0..5. Target at slice index 5 = pos 5 (valid). marker=2005.
    assert t_log.shape == (2,), t_log.shape
    assert t_log[0].item() == 1003.0, t_log[0].item()
    assert t_log[1].item() == 2005.0, t_log[1].item()

    # ---- Interleaved, target_ids=None (sanity: forward path unchanged) ----
    h_log, h_lbl, t_log, t_lbl = _reproduce_bug_via_helper(
        interleaved_clicks=True,
        past_ids=past_ids,
        past_lengths=past_lengths,
        ratings=ratings,
        target_ids=None,
        target_ratings=None,
        timestamps_for_forward=interleaved_ts,
    )
    # No target eval → past_lengths_for_forward = past_lengths (no +1).
    # Jagged length = 2*past_lengths. History slice indices < past_lengths
    # are within range (positions 0..2*past_lengths-1).
    # Row 0 history: 3 slots — positions 0, 2, 4 of stub output.
    #   Markers: 1000, 1002, 1004.
    # Row 1 history: 5 slots — positions 0, 2, 4, 6, 8.
    #   Markers: 2000, 2002, 2004, 2006, 2008.
    expected_h = torch.tensor([1000, 1002, 1004, 2000, 2002, 2004, 2006, 2008]).float()
    assert torch.equal(h_log, expected_h), (h_log, expected_h)
    assert t_log.numel() == 0 and t_lbl.numel() == 0

    # ---- Demonstrate that WITHOUT the fix the bug returns ----
    # Reach into the helper's logic: scatter target_id but DON'T extend past_lengths.
    # Verify that outputs at the target slot are zero (so target logits are equal).
    expansion = 2
    model = _JaggedStubModel(d=4, item_emb_dim=4, expansion=expansion)
    past_ids_buggy = past_ids.clone()
    past_ids_buggy.scatter_(
        dim=1, index=past_lengths.view(-1, 1), src=target_ids.view(-1, 1)
    )
    out = model(
        past_lengths=past_lengths,        # NOT incremented = old buggy behavior
        past_ids=past_ids_buggy,
        past_embeddings=None,
        past_payloads={"timestamps": interleaved_ts, "ratings": ratings},
    )
    sliced = out[:, 0::2, :]                                 # (B, 8, 4)
    buggy_target_logits = sliced.gather(
        dim=1,
        index=past_lengths.view(-1, 1, 1).expand(-1, 1, sliced.size(-1)),
    ).squeeze(1).mean(-1)
    assert torch.equal(
        buggy_target_logits, torch.zeros(2)
    ), f"expected the bug to produce zero logits at target slot, got {buggy_target_logits}"

    print("phase 8 OK")


if __name__ == "__main__":
    main()
