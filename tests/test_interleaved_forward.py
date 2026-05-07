"""Phase 3 test: HSTU encoder construction in interleaved mode.

This test runs on CPU. The repo depends on fbgemm-GPU ops (`dense_to_jagged`,
`asynchronous_complete_cumsum`) for the actual HSTU forward, which are CUDA-only,
so we don't execute model.forward() here. Instead we verify that:

  - the encoder is constructible with doubled max_sequence_length /
    max_output_length
  - HSTU's internal causal mask is sized for the interleaved length 2N
  - the relative-attention bias was built with max_seq_len = 2 * (orig)
  - the click preprocessor's positional embedding has 2 * max_sequence_len rows
  - the click embedding has 3 rows (pad / no-click / click)

The full forward smoke test is run end-to-end on GPU as Phase 8.
"""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, ROOT)

import torch  # noqa: E402

from generative_recommenders.modeling.sequential.embedding_modules import (  # noqa: E402
    LocalEmbeddingModule,
)
from generative_recommenders.modeling.sequential.encoder_utils import (  # noqa: E402
    get_sequential_encoder,
)
from generative_recommenders.modeling.sequential.input_features_preprocessors import (  # noqa: E402
    CombinedItemAndClickInputFeaturesPreprocessor,
)
from generative_recommenders.modeling.sequential.output_postprocessors import (  # noqa: E402
    L2NormEmbeddingPostprocessor,
)
from generative_recommenders.modeling.similarity_utils import (  # noqa: E402
    get_similarity_function,
)


def main() -> None:
    torch.manual_seed(0)

    N = 6
    gr_output_length = 1
    D = 8
    num_items = 50

    embedding_module = LocalEmbeddingModule(num_items=num_items, item_embedding_dim=D)
    interaction_module, _ = get_similarity_function(
        module_type="DotProduct",
        query_embedding_dim=D,
        item_embedding_dim=D,
    )
    pp = CombinedItemAndClickInputFeaturesPreprocessor(
        max_sequence_len=N + gr_output_length + 1,
        item_embedding_dim=D,
        dropout_rate=0.0,
        click_threshold=3,
    )
    output_postproc_module = L2NormEmbeddingPostprocessor(embedding_dim=D, eps=1e-6)

    encoder_max_sequence_length = 2 * N
    encoder_max_output_length = 2 * (gr_output_length + 1)

    model = get_sequential_encoder(
        module_type="HSTU",
        max_sequence_length=encoder_max_sequence_length,
        max_output_length=encoder_max_output_length,
        embedding_module=embedding_module,
        interaction_module=interaction_module,
        input_preproc_module=pp,
        output_postproc_module=output_postproc_module,
        verbose=False,
    )

    # ---- HSTU internals are sized for the interleaved length ----
    expected_full_len = encoder_max_sequence_length + encoder_max_output_length
    assert model._attn_mask.shape == (expected_full_len, expected_full_len), (
        model._attn_mask.shape,
        expected_full_len,
    )

    rel_bias = model._hstu._attention_layers[0]._rel_attn_bias
    # RelativeBucketedTimeAndPositionBasedBias is built with
    # max_seq_len = max_sequence_len + max_output_len.
    assert rel_bias._max_seq_len == expected_full_len, rel_bias._max_seq_len

    # ---- Click preprocessor internals ----
    assert pp._pos_emb.num_embeddings == 2 * (N + gr_output_length + 1)
    assert pp._click_emb.num_embeddings == 3

    print("phase 3 OK")


if __name__ == "__main__":
    main()
