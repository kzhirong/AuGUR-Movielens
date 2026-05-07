"""Phase 6 test: eval encode reads from position 2*past_lengths - 1.

The click preprocessor returns past_lengths * 2. HSTU's get_current_embeddings
reads at lengths - 1. So the eval encode lands at 2*past_lengths - 1, which
in the interleaved layout is the output right after the user's last click —
i.e. e^i'_{n+1} in paper notation. This test verifies that math directly on
the get_current_embeddings primitive without running the GPU-only HSTU forward.
"""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, ROOT)

import torch  # noqa: E402

from generative_recommenders.modeling.sequential.utils import (  # noqa: E402
    get_current_embeddings,
)


def main() -> None:
    B, full_N, D = 2, 6, 4

    # Synthetic encoded sequence of length 2 * full_N where seq[b, p, d] = p.
    pos_marker = (
        torch.arange(2 * full_N).view(1, 2 * full_N, 1).expand(B, 2 * full_N, D).float()
    )
    encoded = pos_marker.clone()

    # Simulate two users with different per-item history lengths.
    past_lengths = torch.tensor([3, 5], dtype=torch.long)

    # The preprocessor returns past_lengths * 2 to the model.
    interleaved_lengths = past_lengths * 2

    current = get_current_embeddings(
        lengths=interleaved_lengths,
        encoded_embeddings=encoded,
    )
    assert current.shape == (B, D)

    # current[b, :] should equal encoded[b, 2*past_lengths[b] - 1, :], i.e.
    # the position marker should equal 2*past_lengths[b] - 1.
    expected = (2 * past_lengths - 1).float()
    assert torch.equal(current[:, 0], expected), (current[:, 0], expected)

    print("phase 6 OK")


if __name__ == "__main__":
    main()
