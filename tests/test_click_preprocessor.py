"""Phase 1 test: CombinedItemAndClickInputFeaturesPreprocessor.

Verifies:
  - output sequence length is 2N
  - even positions carry item content, odd positions carry click content
  - padding rows are zeroed
  - click_id derivation from ratings respects the threshold
  - past_lengths is doubled
"""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, ROOT)

import torch  # noqa: E402

from generative_recommenders.modeling.sequential.input_features_preprocessors import (  # noqa: E402
    CombinedItemAndClickInputFeaturesPreprocessor,
)


def main() -> None:
    torch.manual_seed(0)

    B, N, D = 2, 5, 8
    item_emb_table = torch.nn.Embedding(100, D, padding_idx=0)
    torch.nn.init.normal_(item_emb_table.weight, mean=0.0, std=0.02)
    with torch.no_grad():
        item_emb_table.weight[0].zero_()

    pp = CombinedItemAndClickInputFeaturesPreprocessor(
        max_sequence_len=N,
        item_embedding_dim=D,
        dropout_rate=0.0,
        click_threshold=3,
    )

    past_ids = torch.tensor(
        [
            [10, 20, 30, 0, 0],   # 3 valid items
            [11, 22, 33, 44, 0],  # 4 valid items
        ],
        dtype=torch.long,
    )
    ratings = torch.tensor(
        [
            [4, 2, 5, 0, 0],      # click, no-click, click, pad, pad
            [1, 5, 4, 3, 0],      # no-click, click, click, no-click, pad
        ],
        dtype=torch.long,
    )
    past_lengths = torch.tensor([3, 4], dtype=torch.long)
    past_embeddings = item_emb_table(past_ids)

    # ---- internal click_ids derivation ----
    click_ids = pp._click_ids_from_ratings(past_ids, ratings)
    expected_click_ids = torch.tensor(
        [
            [2, 1, 2, 0, 0],
            [1, 2, 2, 1, 0],
        ],
        dtype=torch.long,
    )
    assert torch.equal(click_ids, expected_click_ids), (click_ids, expected_click_ids)

    # ---- forward ----
    pp.eval()  # disable dropout
    out_lengths, user_emb, valid_mask = pp(
        past_lengths=past_lengths,
        past_ids=past_ids,
        past_embeddings=past_embeddings,
        past_payloads={"ratings": ratings},
    )

    # past_lengths doubled
    assert torch.equal(out_lengths, past_lengths * 2), out_lengths

    # shape (B, 2N, D)
    assert user_emb.shape == (B, 2 * N, D), user_emb.shape

    # padding rows zeroed: row 0 has items at positions 0..2; positions 6..9 should be zero
    assert torch.allclose(user_emb[0, 6:, :], torch.zeros(4, D)), "row0 padding not zero"
    # row 1 has 4 valid items, positions 8..9 should be zero
    assert torch.allclose(user_emb[1, 8:, :], torch.zeros(2, D)), "row1 padding not zero"

    # valid mask: 2*past_lengths slots active per row
    assert valid_mask.sum(dim=(1, 2)).tolist() == [6, 8], valid_mask.sum(dim=(1, 2))

    # Even positions (0, 2, 4, ...) carry item content; odd positions (1, 3, 5, ...) carry click content.
    # Verify by reproducing the preprocessor math by hand for row 0, position 0 (item) vs position 1 (click).
    item_part = past_embeddings[0, 0, :]                             # i_1 (item 10)
    click_part = pp._click_emb(click_ids)[0, 0, :]                    # b_1 (click for rating 4)
    pos_part_item = pp._pos_emb(torch.tensor(0))                     # pos 0
    pos_part_click = pp._pos_emb(torch.tensor(1))                    # pos 1

    expected_pos0 = item_part * (D ** 0.5) + pos_part_item
    expected_pos1 = click_part * (D ** 0.5) + pos_part_click

    assert torch.allclose(user_emb[0, 0, :], expected_pos0, atol=1e-5), (
        user_emb[0, 0, :], expected_pos0
    )
    assert torch.allclose(user_emb[0, 1, :], expected_pos1, atol=1e-5), (
        user_emb[0, 1, :], expected_pos1
    )

    print("phase 1 OK")


if __name__ == "__main__":
    main()
