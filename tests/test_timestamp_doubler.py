"""Phase 2 test: interleave_payload_with_clicks."""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, ROOT)

import torch  # noqa: E402

from generative_recommenders.modeling.sequential.features import (  # noqa: E402
    interleave_payload_with_clicks,
)


def main() -> None:
    ts = torch.tensor(
        [
            [100, 200, 300, 0, 0],
            [11, 22, 33, 44, 0],
        ],
        dtype=torch.long,
    )
    out = interleave_payload_with_clicks(ts)
    expected = torch.tensor(
        [
            [100, 100, 200, 200, 300, 300, 0, 0, 0, 0],
            [11, 11, 22, 22, 33, 33, 44, 44, 0, 0],
        ],
        dtype=torch.long,
    )
    assert out.shape == (2, 10), out.shape
    assert torch.equal(out, expected), (out, expected)
    print("phase 2 OK")


if __name__ == "__main__":
    main()
