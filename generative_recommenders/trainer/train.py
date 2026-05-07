# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# pyre-unsafe

import logging
import os
import random

import time

from datetime import date
from typing import Optional

import gin

import torch
import torch.distributed as dist

from tqdm import tqdm
import pickle
import pandas as pd
import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

from generative_recommenders.data.eval import (
    _avg,
    add_to_summary_writer,
    eval_metrics_v2_from_tensors,
    eval_model,
    eval_ranking_scores_from_tensors,
    get_eval_state,
    get_recos_and_target,
)

from generative_recommenders.data.reco_dataset import get_reco_dataset
from generative_recommenders.indexing.utils import get_top_k_module
from generative_recommenders.modeling.sequential.autoregressive_losses import (
    BCELoss,
    InBatchNegativesSampler,
    LocalNegativesSampler,
    RankingBCELoss,
    SampledSoftmaxLoss,
)
from generative_recommenders.modeling.sequential.ranking_head import RankingHead
from generative_recommenders.modeling.sequential.embedding_modules import (
    EmbeddingModule,
    LocalEmbeddingModule,
)
from generative_recommenders.modeling.sequential.encoder_utils import (
    get_sequential_encoder,
)
from generative_recommenders.modeling.sequential.features import (
    interleave_payload_with_clicks,
    maybe_interleave_seq_features,
    movielens_seq_features_from_row,
    slice_interleaved_outputs,
)
from generative_recommenders.modeling.sequential.input_features_preprocessors import (
    CombinedItemAndClickInputFeaturesPreprocessor,
    LearnablePositionalEmbeddingInputFeaturesPreprocessor,
)
from generative_recommenders.modeling.sequential.output_postprocessors import (
    L2NormEmbeddingPostprocessor,
    LayerNormEmbeddingPostprocessor,
)
from generative_recommenders.modeling.similarity_utils import get_similarity_function
from generative_recommenders.trainer.data_loader import create_data_loader
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter

K_rectools = 10
from rectools.metrics import NDCG, HitRate
ndcg = NDCG(K_rectools, divide_by_achievable=True)
hitrate = HitRate(K_rectools)





def _safe_binary_metrics(logits, labels):
    if logits.size == 0 or len(np.unique(labels)) < 2:
        return None, None
    probs = 1.0 / (1.0 + np.exp(-logits))
    auc = float(roc_auc_score(labels, probs))
    ll = float(log_loss(labels, probs, labels=[0, 1]))
    return auc, ll


def setup(rank: int, world_size: int, master_port: int) -> None:
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(master_port)

    # initialize the process group
    dist.init_process_group("nccl", rank=rank, world_size=world_size)


def cleanup() -> None:
    dist.destroy_process_group()


@gin.configurable
def train_fn(
    rank: int,
    world_size: int,
    master_port: int,
    split: str,
    source_folder: str,
    dataset_name: str = "ml-20m",
    max_sequence_length: int = 200,
    positional_sampling_ratio: float = 1.0,
    local_batch_size: int = 128,
    eval_batch_size: int = 128,
    eval_user_max_batch_size: Optional[int] = None,
    main_module: str = "SASRec",
    main_module_bf16: bool = False,
    dropout_rate: float = 0.2,
    user_embedding_norm: str = "l2_norm",
    sampling_strategy: str = "in-batch",
    loss_module: str = "SampledSoftmaxLoss",
    num_negatives: int = 1,
    loss_activation_checkpoint: bool = False,
    item_l2_norm: bool = False,
    temperature: float = 0.05,
    num_epochs: int = 101,
    learning_rate: float = 1e-3,
    num_warmup_steps: int = 0,
    weight_decay: float = 1e-3,
    top_k_method: str = "MIPSBruteForceTopK",
    eval_interval: int = 100,
    full_eval_every_n: int = 1,
    save_ckpt_every_n: int = 1000,
    partial_eval_num_iters: int = 32,
    embedding_module_type: str = "local",
    item_embedding_dim: int = 240,
    interaction_module_type: str = "",
    gr_output_length: int = 10,
    l2_norm_eps: float = 1e-6,
    enable_tf32: bool = False,
    random_seed: int = 42,
    enable_ranking: bool = False,
    ranking_loss_weight: float = 1.0,
    retrieval_loss_weight: float = 1.0,
    ranking_head_hidden_dim: int = 128,
    click_threshold: int = 3,
    interleaved_clicks: bool = False,
    loss_reduction: str = "mean",
    three_way_split: bool = False,
    ranking_warmup_epochs: int = 0,
    ranking_ramp_epochs: int = 0,
) -> None:
    # to enable more deterministic results.
    random.seed(random_seed)
    torch.backends.cuda.matmul.allow_tf32 = enable_tf32
    torch.backends.cudnn.allow_tf32 = enable_tf32
    logging.info(f"cuda.matmul.allow_tf32: {enable_tf32}")
    logging.info(f"cudnn.allow_tf32: {enable_tf32}")
    logging.info(f"Training model on rank {rank}.")
    setup(rank, world_size, master_port)
    if split is not None:
        assert split in ['leave_one_out','time_split']
        
    logging.info(f'split = {split}', )


    dataset = get_reco_dataset(
        dataset_name=dataset_name,
        max_sequence_length=max_sequence_length,
        chronological=True,
        positional_sampling_ratio=positional_sampling_ratio,
        split=split,
        three_way_split=three_way_split,
    )

    

    train_data_sampler, train_data_loader = create_data_loader(
        dataset.train_dataset,
        batch_size=local_batch_size,
        world_size=world_size,
        rank=rank,
        shuffle=True,
        drop_last=world_size > 1,
    )
    eval_data_sampler, eval_data_loader = create_data_loader(
        dataset.eval_dataset,
        batch_size=eval_batch_size,
        world_size=world_size,
        rank=rank,
        shuffle=False,  # needed for partial eval
        drop_last=world_size > 1,
    )
    if dataset.val_dataset is not None:
        val_data_sampler, val_data_loader = create_data_loader(
            dataset.val_dataset,
            batch_size=eval_batch_size,
            world_size=world_size,
            rank=rank,
            shuffle=False,
            drop_last=world_size > 1,
        )
    else:
        val_data_sampler, val_data_loader = None, None

    model_debug_str = main_module
    if embedding_module_type == "local":
        embedding_module: EmbeddingModule = LocalEmbeddingModule(
            num_items=dataset.max_item_id,
            item_embedding_dim=item_embedding_dim,
        )
    else:
        raise ValueError(f"Unknown embedding_module_type {embedding_module_type}")
    model_debug_str += f"-{embedding_module.debug_str()}"

    interaction_module, interaction_module_debug_str = get_similarity_function(
        module_type=interaction_module_type,
        query_embedding_dim=item_embedding_dim,
        item_embedding_dim=item_embedding_dim,
    )

    assert (
        user_embedding_norm == "l2_norm" or user_embedding_norm == "layer_norm"
    ), f"Not implemented for {user_embedding_norm}"
    output_postproc_module = (
        L2NormEmbeddingPostprocessor(
            embedding_dim=item_embedding_dim,
            eps=1e-6,
        )
        if user_embedding_norm == "l2_norm"
        else LayerNormEmbeddingPostprocessor(
            embedding_dim=item_embedding_dim,
            eps=1e-6,
        )
    )
    retrieval_active = retrieval_loss_weight > 0
    ranking_active = enable_ranking and ranking_loss_weight > 0
    assert retrieval_active or ranking_active, (
        "Both retrieval_loss_weight and ranking_loss_weight are 0 (or "
        "enable_ranking is False); nothing to optimize."
    )

    if interleaved_clicks:
        input_preproc_module = CombinedItemAndClickInputFeaturesPreprocessor(
            max_sequence_len=dataset.max_sequence_length + gr_output_length + 1,
            item_embedding_dim=item_embedding_dim,
            dropout_rate=dropout_rate,
            click_threshold=click_threshold,
        )
        encoder_max_sequence_length = 2 * dataset.max_sequence_length
        encoder_max_output_length = 2 * (gr_output_length + 1)
    else:
        input_preproc_module = LearnablePositionalEmbeddingInputFeaturesPreprocessor(
            max_sequence_len=dataset.max_sequence_length + gr_output_length + 1,
            embedding_dim=item_embedding_dim,
            dropout_rate=dropout_rate,
        )
        encoder_max_sequence_length = dataset.max_sequence_length
        encoder_max_output_length = gr_output_length + 1

    model = get_sequential_encoder(
        module_type=main_module,
        max_sequence_length=encoder_max_sequence_length,
        max_output_length=encoder_max_output_length,
        embedding_module=embedding_module,
        interaction_module=interaction_module,
        input_preproc_module=input_preproc_module,
        output_postproc_module=output_postproc_module,
        verbose=True,
    )
    model_debug_str = model.debug_str()

    # loss
    loss_debug_str = loss_module
    if loss_module == "BCELoss":
        loss_debug_str = loss_debug_str[:-4]
        assert temperature == 1.0
        ar_loss = BCELoss(temperature=temperature, model=model)
    elif loss_module == "SampledSoftmaxLoss":
        loss_debug_str = "ssl"
        if temperature != 1.0:
            loss_debug_str += f"-t{temperature}"
        ar_loss = SampledSoftmaxLoss(
            num_to_sample=num_negatives,
            softmax_temperature=temperature,
            model=model,
            activation_checkpoint=loss_activation_checkpoint,
            reduction=loss_reduction,
        )
        loss_debug_str += (
            f"-n{num_negatives}{'-ac' if loss_activation_checkpoint else ''}"
        )
    else:
        raise ValueError(f"Unrecognized loss module {loss_module}.")

    # sampling
    if sampling_strategy == "in-batch":
        negatives_sampler = InBatchNegativesSampler(
            l2_norm=item_l2_norm,
            l2_norm_eps=l2_norm_eps,
            dedup_embeddings=True,
        )
        sampling_debug_str = (
            f"in-batch{f'-l2-eps{l2_norm_eps}' if item_l2_norm else ''}-dedup"
        )
    elif sampling_strategy == "local":
        negatives_sampler = LocalNegativesSampler(
            num_items=dataset.max_item_id,
            item_emb=model._embedding_module._item_emb,
            all_item_ids=dataset.all_item_ids,
            l2_norm=item_l2_norm,
            l2_norm_eps=l2_norm_eps,
        )
    else:
        raise ValueError(f"Unrecognized sampling strategy {sampling_strategy}.")
    sampling_debug_str = negatives_sampler.debug_str()

    # Creates model and moves it to GPU with id rank
    device = rank
    if main_module_bf16:
        model = model.to(torch.bfloat16)
    model = model.to(device)
    ar_loss = ar_loss.to(device)
    negatives_sampler = negatives_sampler.to(device)

    if enable_ranking:
        ranking_head = RankingHead(
            embedding_dim=item_embedding_dim,
            hidden_dim=ranking_head_hidden_dim,
            dropout_rate=dropout_rate,
        ).to(device)
        ranking_loss_fn = RankingBCELoss(
            ranking_head, reduction=loss_reduction
        ).to(device)
        ranking_head_ddp = DDP(
            ranking_head, device_ids=[rank], broadcast_buffers=False
        )
    else:
        ranking_head = None
        ranking_loss_fn = None
        ranking_head_ddp = None

    model = DDP(model, device_ids=[rank], broadcast_buffers=False)

    # TODO: wrap in create_optimizer.
    opt_params = list(model.parameters())
    if ranking_head_ddp is not None:
        opt_params += list(ranking_head_ddp.parameters())
    opt = torch.optim.AdamW(
        opt_params,
        lr=learning_rate,
        betas=(0.9, 0.98),
        weight_decay=weight_decay,
    )

    date_str = date.today().strftime("%Y-%m-%d")
    
    if split is not None: #NEW
        model_subfolder = f"{dataset_name}-l{max_sequence_length}/{split}" #NEW
    else:
        model_subfolder = f"{dataset_name}-l{max_sequence_length}"
    model_desc = (
        f"{model_subfolder}"
        + f"/{model_debug_str}_{interaction_module_debug_str}_{sampling_debug_str}_{loss_debug_str}"
        + f"{f'-ddp{world_size}' if world_size > 1 else ''}-b{local_batch_size}-lr{learning_rate}-wu{num_warmup_steps}-wd{weight_decay}{'' if enable_tf32 else '-notf32'}-{date_str}"
    )
    if full_eval_every_n > 1:
        model_desc += f"-fe{full_eval_every_n}"
    if positional_sampling_ratio is not None and positional_sampling_ratio < 1:
        model_desc += f"-d{positional_sampling_ratio}"
    # creates subfolders.
    os.makedirs(f"./exps/{model_subfolder}", exist_ok=True)
    os.makedirs(f"./ckpts/{model_subfolder}", exist_ok=True)
    
    log_dir = f"./exps/{model_desc}"
    predictions_dir  = f"./predictions/{model_desc}" #NEW
    logging.info(f'predictions_dir = {predictions_dir}')
    os.makedirs(predictions_dir, exist_ok=True) #NEW
    
    if rank == 0:
        writer = SummaryWriter(log_dir=log_dir)
        logging.info(f"Rank {rank}: writing logs to {log_dir}")
    else:
        writer = None
        logging.info(f"Rank {rank}: disabling summary writer")
    
    last_training_time = time.time()
    torch.autograd.set_detect_anomaly(True)

    batch_id = 0
    epoch = 0
    
    eval_elapse = 0
    train_elapse = 0
    
    for epoch in tqdm(range(num_epochs)):
        if train_data_sampler is not None:
            train_data_sampler.set_epoch(epoch)
        if eval_data_sampler is not None:
            eval_data_sampler.set_epoch(epoch)
        if val_data_sampler is not None:
            val_data_sampler.set_epoch(epoch)

        if epoch < ranking_warmup_epochs:
            effective_ranking_weight = 0.0
        elif ranking_ramp_epochs > 0 and epoch < ranking_warmup_epochs + ranking_ramp_epochs:
            progress = (epoch - ranking_warmup_epochs + 1) / ranking_ramp_epochs
            effective_ranking_weight = ranking_loss_weight * progress
        else:
            effective_ranking_weight = ranking_loss_weight
        if rank == 0 and writer is not None:
            writer.add_scalar("schedule/ranking_loss_weight_effective",
                              effective_ranking_weight, epoch)

        model.train()
        train_elapse -= time.time()
        for row in iter(train_data_loader):
            seq_features, target_ids, target_ratings = movielens_seq_features_from_row(
                row,
                device=device,
                max_output_length=gr_output_length + 1,
            )

            if (batch_id % eval_interval) == 0:
                model.eval()

                seq_features, target_ids, target_ratings = (
                    movielens_seq_features_from_row(
                        row,
                        device=device,
                        max_output_length=gr_output_length + 1,
                    )
                )
                eval_state = get_eval_state(
                    model=model.module,
                    all_item_ids=dataset.all_item_ids,
                    negatives_sampler=negatives_sampler,
                    top_k_module_fn=lambda item_embeddings, item_ids: get_top_k_module(
                        top_k_method=top_k_method,
                        model=model.module,
                        item_embeddings=item_embeddings,
                        item_ids=item_ids,
                    ),
                    device=device,
                    float_dtype=torch.bfloat16 if main_module_bf16 else None,
                )
                eval_features = maybe_interleave_seq_features(
                    seq_features, interleaved_clicks=interleaved_clicks
                )
                eval_dict = eval_metrics_v2_from_tensors(
                    eval_state,
                    model.module,
                    eval_features,
                    target_ids=target_ids,
                    target_ratings=target_ratings,
                    user_max_batch_size=eval_user_max_batch_size,
                    dtype=torch.bfloat16 if main_module_bf16 else None,
                )
                add_to_summary_writer(
                    writer, batch_id, eval_dict, prefix="eval", world_size=world_size
                )
                batch_auc_str = ""
                if ranking_head is not None:
                    hist_logits, hist_labels, tgt_logits, tgt_labels = (
                        eval_ranking_scores_from_tensors(
                            model=model.module,
                            ranking_head=ranking_head,
                            seq_features=eval_features,
                            click_threshold=click_threshold,
                            target_ids=target_ids,
                            target_ratings=target_ratings,
                            dtype=torch.bfloat16 if main_module_bf16 else None,
                            interleaved_clicks=interleaved_clicks,
                        )
                    )
                    hist_l = hist_logits.float().cpu().numpy()
                    hist_y = hist_labels.cpu().numpy()
                    tgt_l = tgt_logits.float().cpu().numpy()
                    tgt_y = tgt_labels.cpu().numpy()

                    hist_auc, hist_ll = _safe_binary_metrics(hist_l, hist_y)
                    tgt_auc, tgt_ll = _safe_binary_metrics(tgt_l, tgt_y)
                    if rank == 0 and writer is not None:
                        if hist_auc is not None:
                            writer.add_scalar("eval/ranking_auc", hist_auc, batch_id)
                            writer.add_scalar("eval/ranking_logloss", hist_ll, batch_id)
                        if tgt_auc is not None:
                            writer.add_scalar("eval/ranking_auc_target", tgt_auc, batch_id)
                            writer.add_scalar("eval/ranking_logloss_target", tgt_ll, batch_id)
                    parts = []
                    if hist_auc is not None:
                        parts.append(f"AUC(hist) {hist_auc:.4f}")
                        parts.append(f"LL(hist) {hist_ll:.4f}")
                    if tgt_auc is not None:
                        parts.append(f"AUC(tgt) {tgt_auc:.4f}")
                        parts.append(f"LL(tgt) {tgt_ll:.4f}")
                    if parts:
                        batch_auc_str = ", " + ", ".join(parts)
                logging.info(
                    f"rank {rank}:  batch-stat (eval): iter {batch_id} (epoch {epoch}): "
                    + f"NDCG@10 {_avg(eval_dict['ndcg@10'], world_size):.4f}, "
                    f"HR@10 {_avg(eval_dict['hr@10'], world_size):.4f}, "
                    f"HR@50 {_avg(eval_dict['hr@50'], world_size):.4f}, "
                    + f"MRR {_avg(eval_dict['mrr'], world_size):.4f}"
                    + batch_auc_str
                )
                model.train()

            # TODO: consider separating this out?
            B, N = seq_features.past_ids.shape
            if not interleaved_clicks:
                seq_features.past_ids.scatter_(
                    dim=1,
                    index=seq_features.past_lengths.view(-1, 1),
                    src=target_ids.view(-1, 1),
                )

            opt.zero_grad()
            input_embeddings = model.module.get_item_embeddings(seq_features.past_ids)

            fwd_features = maybe_interleave_seq_features(
                seq_features, interleaved_clicks=interleaved_clicks
            )

            seq_embeddings = model(
                past_lengths=fwd_features.past_lengths,
                past_ids=fwd_features.past_ids,
                past_embeddings=input_embeddings,
                past_payloads=fwd_features.past_payloads,
            )

            supervision_ids = seq_features.past_ids

            if sampling_strategy == "in-batch":
                # get_item_embeddings currently assume 1-d tensor.
                in_batch_ids = supervision_ids.view(-1)
                negatives_sampler.process_batch(
                    ids=in_batch_ids,
                    presences=(in_batch_ids != 0),
                    embeddings=model.module.get_item_embeddings(in_batch_ids),
                )
            else:
                negatives_sampler._item_emb = model.module._embedding_module._item_emb

            if interleaved_clicks:
                ranking_view, retrieval_view = slice_interleaved_outputs(
                    seq_embeddings
                )
                retrieval_output = retrieval_view[:, :-1, :]
            else:
                retrieval_output = seq_embeddings[:, :-1, :]
                ranking_view = seq_embeddings

            ar_mask = supervision_ids[:, 1:] != 0
            if retrieval_active:
                retrieval_loss = ar_loss(
                    lengths=seq_features.past_lengths,
                    output_embeddings=retrieval_output,
                    supervision_ids=supervision_ids[:, 1:],
                    supervision_embeddings=input_embeddings[:, 1:, :],
                    supervision_weights=ar_mask.float(),
                    negatives_sampler=negatives_sampler,
                )
            else:
                retrieval_loss = None

            if ranking_active and ranking_loss_fn is not None:
                ratings = seq_features.past_payloads["ratings"]
                click_labels = (ratings > click_threshold).long()
                pos_idx = torch.arange(N, device=device).unsqueeze(0).expand(B, N)
                rank_mask = (
                    (pos_idx < seq_features.past_lengths.unsqueeze(1))
                    & (seq_features.past_ids != 0)
                ).float()
                ranking_loss, _ = ranking_loss_fn(
                    output_embeddings=ranking_view,
                    click_labels=click_labels,
                    weights=rank_mask,
                )
            else:
                ranking_loss = None

            loss_terms = []
            if retrieval_loss is not None:
                loss_terms.append(retrieval_loss_weight * retrieval_loss)
            if ranking_loss is not None:
                loss_terms.append(effective_ranking_weight * ranking_loss)
            assert loss_terms
            loss = sum(loss_terms)

            if rank == 0:
                assert writer is not None
                if retrieval_loss is not None:
                    writer.add_scalar("losses/ar_loss", retrieval_loss, batch_id)
                if ranking_loss is not None:
                    writer.add_scalar("losses/ranking_loss", ranking_loss, batch_id)
                writer.add_scalar("losses/total_loss", loss, batch_id)

            loss.backward()

            if batch_id < num_warmup_steps:
                lr_scalar = min(1.0, float(batch_id + 1) / num_warmup_steps)
                for pg in opt.param_groups:
                    pg["lr"] = lr_scalar * learning_rate
                lr = lr_scalar * learning_rate
            else:
                lr = learning_rate

            if (batch_id % eval_interval) == 0:
                logging.info(
                    f" rank: {rank}, batch-stat (train): step {batch_id} "
                    f"(epoch {epoch} in {time.time() - last_training_time:.2f}s): {loss:.6f}"
                )
                last_training_time = time.time()
                if rank == 0:
                    assert writer is not None
                    writer.add_scalar("loss/train", loss, batch_id)
                    writer.add_scalar("lr", lr, batch_id)

            opt.step()

            batch_id += 1
        train_elapse += time.time()

        def is_full_eval(epoch: int) -> bool:
            return (epoch % full_eval_every_n) == 0

        # eval per epoch
        eval_dict_all = None
        eval_start_time = time.time()
        model.eval()
        eval_state = get_eval_state(
            model=model.module,
            all_item_ids=dataset.all_item_ids,
            negatives_sampler=negatives_sampler,
            top_k_module_fn=lambda item_embeddings, item_ids: get_top_k_module(
                top_k_method=top_k_method,
                model=model.module,
                item_embeddings=item_embeddings,
                item_ids=item_ids,
            ),
            device=device,
            float_dtype=torch.bfloat16 if main_module_bf16 else None,
        )
        
        eval_top_k_ids_lst = []
        eval_top_k_prs_lst = []
        target_ids_lst = []
        eval_ranks_lst = []

        hist_logits_lst = []
        hist_labels_lst = []
        tgt_logits_lst = []
        tgt_labels_lst = []

        eval_elapse -= time.time()
        for eval_iter, row in enumerate(iter(eval_data_loader)):
            seq_features, target_ids, target_ratings = movielens_seq_features_from_row(
                row, device=device, max_output_length=gr_output_length + 1
            )
            eval_features = maybe_interleave_seq_features(
                seq_features, interleaved_clicks=interleaved_clicks
            )
            eval_dict = eval_metrics_v2_from_tensors(
                eval_state,
                model.module,
                eval_features,
                target_ids=target_ids,
                target_ratings=target_ratings,
                user_max_batch_size=eval_user_max_batch_size,
                dtype=torch.bfloat16 if main_module_bf16 else None,
            )

            if ranking_head is not None:
                hist_logits, hist_labels, tgt_logits, tgt_labels = (
                    eval_ranking_scores_from_tensors(
                        model=model.module,
                        ranking_head=ranking_head,
                        seq_features=eval_features,
                        click_threshold=click_threshold,
                        target_ids=target_ids,
                        target_ratings=target_ratings,
                        dtype=torch.bfloat16 if main_module_bf16 else None,
                        interleaved_clicks=interleaved_clicks,
                    )
                )
                hist_logits_lst.append(hist_logits.float().cpu())
                hist_labels_lst.append(hist_labels.cpu())
                tgt_logits_lst.append(tgt_logits.float().cpu())
                tgt_labels_lst.append(tgt_labels.cpu())

            if eval_dict_all is None:
                eval_dict_all = {}
                for k, v in eval_dict.items():
                    eval_dict_all[k] = []

            for k, v in eval_dict.items():
                eval_dict_all[k] = eval_dict_all[k] + [v]
            del eval_dict

            if (eval_iter + 1 >= partial_eval_num_iters) and (not is_full_eval(epoch)):
                logging.info(
                    f"Truncating epoch {epoch} eval to {eval_iter + 1} iters to save cost.."
                )
                break
        eval_elapse += time.time()

        val_dict_all = None
        val_hist_logits_lst = []
        val_hist_labels_lst = []
        val_tgt_logits_lst = []
        val_tgt_labels_lst = []
        if val_data_loader is not None:
            for val_iter, row in enumerate(iter(val_data_loader)):
                seq_features_v, target_ids_v, target_ratings_v = (
                    movielens_seq_features_from_row(
                        row, device=device, max_output_length=gr_output_length + 1
                    )
                )
                val_features = maybe_interleave_seq_features(
                    seq_features_v, interleaved_clicks=interleaved_clicks
                )
                val_dict = eval_metrics_v2_from_tensors(
                    eval_state,
                    model.module,
                    val_features,
                    target_ids=target_ids_v,
                    target_ratings=target_ratings_v,
                    user_max_batch_size=eval_user_max_batch_size,
                    dtype=torch.bfloat16 if main_module_bf16 else None,
                )

                if ranking_head is not None:
                    h_log, h_lbl, t_log, t_lbl = (
                        eval_ranking_scores_from_tensors(
                            model=model.module,
                            ranking_head=ranking_head,
                            seq_features=val_features,
                            click_threshold=click_threshold,
                            target_ids=target_ids_v,
                            target_ratings=target_ratings_v,
                            dtype=torch.bfloat16 if main_module_bf16 else None,
                            interleaved_clicks=interleaved_clicks,
                        )
                    )
                    val_hist_logits_lst.append(h_log.float().cpu())
                    val_hist_labels_lst.append(h_lbl.cpu())
                    val_tgt_logits_lst.append(t_log.float().cpu())
                    val_tgt_labels_lst.append(t_lbl.cpu())

                if val_dict_all is None:
                    val_dict_all = {k: [] for k in val_dict}
                for k, v in val_dict.items():
                    val_dict_all[k].append(v)
                del val_dict

                if (val_iter + 1 >= partial_eval_num_iters) and (not is_full_eval(epoch)):
                    break

        # NEW: save model prediction
        if epoch == num_epochs - 1:
            eval_top_k_ids_lst = []
            eval_top_k_prs_lst = []
            target_ids_lst = []
            eval_ranks_lst = []  
            
            for eval_iter, row in enumerate(iter(eval_data_loader)):
                seq_features, target_ids, target_ratings = movielens_seq_features_from_row(
                            row, device=device, max_output_length=gr_output_length + 1
                        )
                eval_features = maybe_interleave_seq_features(
                    seq_features, interleaved_clicks=interleaved_clicks
                )
                eval_top_k_ids_, eval_top_k_prs_, target_ids_, eval_ranks_ = eval_model(
                    eval_state,
                    model.module,
                    eval_features,
                    target_ids=target_ids,
                    target_ratings=target_ratings,
                    user_max_batch_size=eval_user_max_batch_size,
                    dtype=torch.bfloat16 if main_module_bf16 else None,
                )
                eval_top_k_ids_lst.append(eval_top_k_ids_.cpu())
                eval_top_k_prs_lst.append(eval_top_k_prs_.cpu())
                target_ids_lst.append(target_ids_.cpu())
                eval_ranks_lst.append(eval_ranks_.cpu())               

            eval_top_k_ids = torch.cat(eval_top_k_ids_lst)
            eval_top_k_prs = torch.cat(eval_top_k_prs_lst)
            target_ids = torch.cat(target_ids_lst)
            eval_ranks = torch.cat(eval_ranks_lst)
            
            save_preds = {'eval_top_k_ids':eval_top_k_ids.numpy(), 
            'eval_top_k_prs':eval_top_k_prs.numpy(),
             'target_ids':target_ids.numpy(),
                 'eval_ranks':eval_ranks.numpy()}

#             with open(f'{predictions_dir}/model_eval_ep{epoch}.pkl','wb') as f:
#                 pickle.dump(save_preds, f)
                
            df_recos, df_y = get_recos_and_target(save_preds, dataset_name, split, K=K_rectools, source_folder=source_folder)
            df_recos.to_csv(f'{predictions_dir}/recos.csv', index=False)

            if ranking_head is not None:
                rk_logits_per_user = []
                rk_labels_per_user = []
                rk_past_lengths = []
                for row in iter(eval_data_loader):
                    seq_features, target_ids, target_ratings = (
                        movielens_seq_features_from_row(
                            row, device=device, max_output_length=gr_output_length + 1
                        )
                    )
                    eval_features = maybe_interleave_seq_features(
                        seq_features, interleaved_clicks=interleaved_clicks
                    )
                    _, _, tgt_logits, tgt_labels = (
                        eval_ranking_scores_from_tensors(
                            model=model.module,
                            ranking_head=ranking_head,
                            seq_features=eval_features,
                            click_threshold=click_threshold,
                            target_ids=target_ids,
                            target_ratings=target_ratings,
                            dtype=torch.bfloat16 if main_module_bf16 else None,
                            interleaved_clicks=interleaved_clicks,
                        )
                    )
                    rk_logits_per_user.append(tgt_logits.float().cpu())
                    rk_labels_per_user.append(tgt_labels.cpu())
                    rk_past_lengths.append(seq_features.past_lengths.cpu())

                df_rk = pd.DataFrame({
                    'past_lengths': torch.cat(rk_past_lengths).numpy(),
                    'target_logit': torch.cat(rk_logits_per_user).numpy(),
                    'target_label': torch.cat(rk_labels_per_user).numpy(),
                })
                df_rk.to_csv(f'{predictions_dir}/ranking_target_per_user.csv', index=False)
                logging.info(
                    f'saved per-user ranking targets to '
                    f'{predictions_dir}/ranking_target_per_user.csv ({len(df_rk)} rows)'
                )
            if True:#split is not None:
                ndcg_val = ndcg.calc(reco=df_recos, interactions=df_y)
                hitrate_val = hitrate.calc(reco=df_recos, interactions=df_y)
                logging.info(f'''Rectools metrics {dataset_name}, split = {split},
                NDCG@{K_rectools}: {ndcg_val:.3f}, HitRate@{K_rectools}: {hitrate_val:.3f}''')                
            
        

        assert eval_dict_all is not None
        for k, v in eval_dict_all.items():
            eval_dict_all[k] = torch.cat(v, dim=-1)

        ndcg_10 = _avg(eval_dict_all["ndcg@10"], world_size=world_size)
        ndcg_50 = _avg(eval_dict_all["ndcg@50"], world_size=world_size)
        hr_10 = _avg(eval_dict_all["hr@10"], world_size=world_size)
        hr_50 = _avg(eval_dict_all["hr@50"], world_size=world_size)
        mrr = _avg(eval_dict_all["mrr"], world_size=world_size)

        add_to_summary_writer(
            writer,
            batch_id=epoch,
            metrics=eval_dict_all,
            prefix="eval_epoch",
            world_size=world_size,
        )
        if full_eval_every_n > 1 and is_full_eval(epoch):
            add_to_summary_writer(
                writer,
                batch_id=epoch,
                metrics=eval_dict_all,
                prefix="eval_epoch_full",
                world_size=world_size,
            )
        if rank == 0 and epoch > 0 and (epoch % save_ckpt_every_n) == 0:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": opt.state_dict(),
                },
                f"./ckpts/{model_desc}_ep{epoch}",
            )

        epoch_auc_str = ""
        if ranking_head is not None and len(hist_logits_lst) > 0:
            hist_l = torch.cat(hist_logits_lst).numpy()
            hist_y = torch.cat(hist_labels_lst).numpy()
            tgt_l = torch.cat(tgt_logits_lst).numpy()
            tgt_y = torch.cat(tgt_labels_lst).numpy()

            hist_auc, hist_ll = _safe_binary_metrics(hist_l, hist_y)
            tgt_auc, tgt_ll = _safe_binary_metrics(tgt_l, tgt_y)
            if rank == 0 and writer is not None:
                if hist_auc is not None:
                    writer.add_scalar("eval_epoch/ranking_auc", hist_auc, epoch)
                    writer.add_scalar("eval_epoch/ranking_logloss", hist_ll, epoch)
                if tgt_auc is not None:
                    writer.add_scalar("eval_epoch/ranking_auc_target", tgt_auc, epoch)
                    writer.add_scalar("eval_epoch/ranking_logloss_target", tgt_ll, epoch)
            parts = []
            if hist_auc is not None:
                parts.append(f"AUC(hist) {hist_auc:.4f}")
                parts.append(f"LL(hist) {hist_ll:.4f}")
            if tgt_auc is not None:
                parts.append(f"AUC(tgt) {tgt_auc:.4f}")
                parts.append(f"LL(tgt) {tgt_ll:.4f}")
            if parts:
                epoch_auc_str = ", " + ", ".join(parts)

        epoch_val_str = ""
        if val_dict_all is not None:
            val_dict_cat = {k: torch.cat(v, dim=-1) for k, v in val_dict_all.items()}
            add_to_summary_writer(
                writer,
                batch_id=epoch,
                metrics=val_dict_cat,
                prefix="eval_val",
                world_size=world_size,
            )
            ndcg10_v = _avg(val_dict_cat["ndcg@10"], world_size=world_size)
            mrr_v    = _avg(val_dict_cat["mrr"],     world_size=world_size)
            epoch_val_str = f" | val NDCG@10 {ndcg10_v:.4f} MRR {mrr_v:.4f}"

            if ranking_head is not None and len(val_hist_logits_lst) > 0:
                vh_l = torch.cat(val_hist_logits_lst).numpy()
                vh_y = torch.cat(val_hist_labels_lst).numpy()
                vt_l = torch.cat(val_tgt_logits_lst).numpy()
                vt_y = torch.cat(val_tgt_labels_lst).numpy()
                vh_auc, vh_ll = _safe_binary_metrics(vh_l, vh_y)
                vt_auc, vt_ll = _safe_binary_metrics(vt_l, vt_y)
                if rank == 0 and writer is not None:
                    if vh_auc is not None:
                        writer.add_scalar("eval_val/ranking_auc", vh_auc, epoch)
                        writer.add_scalar("eval_val/ranking_logloss", vh_ll, epoch)
                    if vt_auc is not None:
                        writer.add_scalar("eval_val/ranking_auc_target", vt_auc, epoch)
                        writer.add_scalar("eval_val/ranking_logloss_target", vt_ll, epoch)
                if vt_auc is not None:
                    epoch_val_str += f" AUC(t) {vt_auc:.4f}"

        logging.info(
            f"rank {rank}: eval @ epoch {epoch} in {time.time() - eval_start_time:.2f}s: "
            f"NDCG@10 {ndcg_10:.4f}, NDCG@50 {ndcg_50:.4f}, HR@10 {hr_10:.4f}, HR@50 {hr_50:.4f}, MRR {mrr:.4f}"
            + epoch_auc_str
            + epoch_val_str
        )
        average_train_elapse = train_elapse / (epoch + 1)
        average_eval_elapse = eval_elapse / (epoch + 1)
        logging.info(f'train speed: {average_train_elapse: .4f}s/epoch, eval speed: {average_eval_elapse: .4f}s/epoch')
        last_training_time = time.time()

    average_eval_elapse = eval_elapse / num_epochs
    average_train_elapse = train_elapse / num_epochs
    logging.info(f'average eval time: {average_eval_elapse: .4f}s/epoch')
    logging.info(f'average train time: {average_train_elapse: .4f}s/epoch')
    
    logging.info(f'model desc: {model_desc}')
    
    if rank == 0:
        if writer is not None:
            writer.flush()
            writer.close()

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
            },
            f"./ckpts/{model_desc}_ep{epoch}",
        )

    cleanup()
