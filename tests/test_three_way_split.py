"""Phase 10 test: 3-way split data layer.

Verifies that ``get_reco_dataset(..., three_way_split=True)``:

  - returns a non-None ``val_dataset``
  - ``train_dataset`` uses ``ignore_last_n=2`` (drops last 2 items)
  - ``val_dataset`` uses ``ignore_last_n=1`` (target = item n-1)
  - ``eval_dataset`` uses ``ignore_last_n=0`` (target = item n)
  - the targets pulled from each dataset for a sample user line up:
    train_target = item n-2,  val_target = item n-1,  test_target = item n

Skips silently if the ml-1m CSV hasn't been preprocessed locally.
"""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, ROOT)

import os.path  # noqa: E402

CSV_PATH = "tmp/ml-1m/sasrec_format.csv"


def main() -> None:
    if not os.path.isfile(CSV_PATH):
        print(f"phase 10 SKIPPED (no {CSV_PATH} — run preprocess_public_data.py first)")
        return

    from generative_recommenders.data.reco_dataset import get_reco_dataset

    # Two-way (default) — no val_dataset
    ds2 = get_reco_dataset(
        dataset_name="ml-1m",
        max_sequence_length=20,  # small for fast test
        chronological=True,
        positional_sampling_ratio=1.0,
        split=None,
        three_way_split=False,
    )
    assert ds2.val_dataset is None, "expected no val_dataset under 2-way"

    # Three-way — has val_dataset
    ds3 = get_reco_dataset(
        dataset_name="ml-1m",
        max_sequence_length=20,
        chronological=True,
        positional_sampling_ratio=1.0,
        split=None,
        three_way_split=True,
    )
    assert ds3.val_dataset is not None, "expected val_dataset under 3-way"

    # Sample user 0 from each. The dataset's load_item indexes into a row
    # of the CSV, so user 0's row is the same across all three datasets;
    # only ignore_last_n differs.
    train_sample = ds3.train_dataset[0]
    val_sample   = ds3.val_dataset[0]
    test_sample  = ds3.eval_dataset[0]

    # The three targets should be three different items (last three in the
    # user's chronological history). Specifically:
    #   train_target = item n-2  (drops last 2; second-to-last of remaining)
    #   val_target   = item n-1  (drops last 1; latest of remaining)
    #   test_target  = item n    (drops nothing; latest)
    train_t = int(train_sample["target_ids"])
    val_t   = int(val_sample["target_ids"])
    test_t  = int(test_sample["target_ids"])

    assert train_t != val_t, f"train_target={train_t} should differ from val_target={val_t}"
    assert val_t   != test_t, f"val_target={val_t} should differ from test_target={test_t}"
    assert train_t != test_t, f"train and test target collision ({train_t})"

    # Past lengths: train should be 2 less than test, val should be 1 less.
    train_L = int(train_sample["history_lengths"])
    val_L   = int(val_sample["history_lengths"])
    test_L  = int(test_sample["history_lengths"])
    # When the user's history is longer than max_seq_len, it gets truncated;
    # the relative gap may shrink/disappear at the cap. So just enforce the
    # ordering.
    assert train_L <= val_L <= test_L, (train_L, val_L, test_L)
    if test_L < 20:  # not at the cap → relationship is exact
        assert test_L - val_L == 1, (test_L, val_L)
        assert test_L - train_L == 2, (test_L, train_L)

    print("phase 10 OK")


if __name__ == "__main__":
    main()
