"""
EASE-CD: Evidence-Adaptive Semantic Enhancement for Cognitive Diagnosis.

The model combines semantic ID cards, adaptive evidence retrieval,
reinforcement learning, graph reasoning, and LLM-assisted diagnosis.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import json
import hashlib
import threading
import atexit
import time
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from .basemodel import BaseModel
from .common_utils import PosLinear
import ast
from zhipuai import ZhipuAI

init = nn.init.xavier_uniform_
import re


class EASE(BaseModel):
    def __init__(self, cfg, datatmp):
        super().__init__(cfg, datatmp)

    def _cfg_get(self, key, default=None):
        for cfg_obj in (getattr(self, "model_cfg", None), getattr(self, "traintmp_cfg", None), getattr(self, "frame_cfg", None)):
            try:
                if cfg_obj is not None and key in cfg_obj:
                    return cfg_obj[key]
            except Exception:
                pass
        return default

    def _log_info(self, msg):
        logger = getattr(self, "logger", None)
        if logger is not None:
            logger.info(msg)
        else:
            print(msg)

    def _log_warning(self, msg):
        logger = getattr(self, "logger", None)
        if logger is not None:
            logger.warning(msg)
        else:
            print(msg)

    def _log_error(self, msg):
        logger = getattr(self, "logger", None)
        if logger is not None:
            logger.error(msg)
        else:
            print(msg)

    def _log_debug(self, msg):
        logger = getattr(self, "logger", None)
        if logger is not None:
            logger.debug(msg)
        else:
            print(msg)

    def _data_path(self, file_name):
        data_dir = self._cfg_get("data_folder_path", None)
        if data_dir is None:
            data_dir = "."
        return os.path.join(str(data_dir), file_name)


    def _minmax_normalize_score(self, score):
        """
        Normalize a similarity score matrix/vector to [0, 1].

        Why this is needed:
        - Semantic similarity and diagnosis similarity may have different value ranges.
        - Edge Importance Inference keeps important edges by weighting edge masks with
          feature similarity; here we use a stable engineering version and combine
          multiple similarities after normalization.
        """
        score_min = score.min(dim=-1, keepdim=True).values
        score_max = score.max(dim=-1, keepdim=True).values
        return (score - score_min) / (score_max - score_min).clamp_min(1e-8)

    def _chunked_topk_edge_importance(
        self,
        anchor_diag,
        candidate_diag,
        anchor_sem=None,
        candidate_sem=None,
        topk=16,
        semantic_weight=0.6,
        diagnostic_weight=0.4,
        temperature=0.2,
        global_offset=0,
        exclude_self=True,
        chunk_size=512,
    ):
        """
        Compute top-k candidate nodes by Semantic-Diagnostic Edge Importance.

        This is a lightweight implementation inspired by Edge Importance Inference:
        - It does not introduce the full Beta-Bernoulli variational inference yet.
        - It first estimates the importance of candidate edges by node similarity.
        - Then it initializes neighbor logits with the edge-importance score.
        - Later training can either use soft aggregation or REINFORCE sampling
          through the existing aggregate_adaptive_graph_neighbors() function.

        Args:
            anchor_diag:
                Concept-level diagnostic representation of anchor nodes.
                Shape: [num_anchor, n_cpt]
            candidate_diag:
                Concept-level diagnostic representation of candidate nodes.
                Shape: [num_candidate, n_cpt]
            anchor_sem / candidate_sem:
                Optional LLM ID-card semantic embeddings.
                If provided, semantic similarity is included.
            topk:
                Number of candidate evidence nodes kept for each anchor.
            semantic_weight:
                Weight for LLM semantic similarity.
            diagnostic_weight:
                Weight for concept/diagnosis similarity.
            temperature:
                Softmax temperature for converting edge importance to logits.
                Smaller values make the distribution sharper.
            global_offset:
                Offset added to returned candidate ids.
                Students use 0; exercises use self.n_user.
            exclude_self:
                Whether to remove the diagonal candidate.
                Should be True for same-type retrieval.
            chunk_size:
                Chunked retrieval avoids constructing a huge full similarity matrix.

        Returns:
            idx_tensor:
                Global candidate node ids. Shape: [num_anchor, topk]
            logits_tensor:
                Initial edge logits from edge importance. Shape: [num_anchor, topk]
            mask_tensor:
                Valid candidate mask. Shape: [num_anchor, topk]
        """
        device = anchor_diag.device
        num_anchor = anchor_diag.size(0)
        num_candidate = candidate_diag.size(0)

        topk = max(1, int(topk))
        real_topk = min(topk, max(1, num_candidate - 1 if exclude_self else num_candidate))
        chunk_size = max(1, int(chunk_size))
        temperature = max(float(temperature), 1e-4)

        # Normalize diagnostic representations for cosine similarity.
        anchor_diag = F.normalize(anchor_diag, p=2, dim=-1)
        candidate_diag = F.normalize(candidate_diag, p=2, dim=-1)

        use_semantic = anchor_sem is not None and candidate_sem is not None
        if use_semantic:
            anchor_sem = F.normalize(anchor_sem.to(device), p=2, dim=-1)
            candidate_sem = F.normalize(candidate_sem.to(device), p=2, dim=-1)

        idx_tensor = torch.zeros(num_anchor, topk, dtype=torch.long)
        logits_tensor = torch.zeros(num_anchor, topk, dtype=torch.float32)
        mask_tensor = torch.zeros(num_anchor, topk, dtype=torch.bool)

        for start in range(0, num_anchor, chunk_size):
            end = min(start + chunk_size, num_anchor)

            # Diagnosis-aware similarity: whether two nodes are close in the
            # concept-level diagnosis space.
            diag_sim = torch.matmul(anchor_diag[start:end], candidate_diag.t())
            diag_sim = self._minmax_normalize_score(diag_sim)

            if use_semantic:
                # Semantic similarity from LLM ID cards.
                sem_sim = torch.matmul(anchor_sem[start:end], candidate_sem.t())
                sem_sim = self._minmax_normalize_score(sem_sim)

                # Semantic-Diagnostic Edge Importance.
                # This is the candidate-edge score used to initialize edge logits.
                score = semantic_weight * sem_sim + diagnostic_weight * diag_sim
            else:
                score = diag_sim

            if exclude_self and num_anchor == num_candidate:
                row_ids = torch.arange(start, end, device=device)
                score[torch.arange(end - start, device=device), row_ids] = -1e9

            values, indices = torch.topk(score, k=real_topk, dim=1)

            # Convert edge-importance scores to edge logits.
            probs = torch.softmax(values / temperature, dim=1)
            logits = torch.log(probs.clamp_min(1e-8))

            # Pack and pad to fixed topk.
            batch_size = end - start
            idx_cpu = (indices + int(global_offset)).long().cpu()
            logits_cpu = logits.float().cpu()
            valid_mask = torch.ones(batch_size, real_topk, dtype=torch.bool)

            idx_tensor[start:end, :real_topk] = idx_cpu
            logits_tensor[start:end, :real_topk] = logits_cpu
            mask_tensor[start:end, :real_topk] = valid_mask

            # If topk is larger than available valid candidates, pad with the
            # first valid candidate. Mask remains False for padded positions.
            if real_topk < topk:
                pad_id = idx_cpu[:, :1].repeat(1, topk - real_topk)
                idx_tensor[start:end, real_topk:] = pad_id

        return idx_tensor, logits_tensor, mask_tensor

    @torch.no_grad()
    def build_edge_importance_global_adaptive_graph_neighbors(self):
        """
        Build adaptive neighbors using Semantic-Diagnostic Edge Importance.

        This is the recommended first experiment before adding RL:

        1) Build concept-level diagnostic representations:
           - student: mastery over concepts
           - exercise: difficulty over concepts

        2) Combine them with LLM ID-card semantic embeddings:
           - student-student candidates use student ID-card similarity
           - exercise-exercise candidates use exercise ID-card similarity

        3) Compute edge importance:
              I(i, j) = alpha * semantic_similarity(i, j)
                      + beta  * diagnostic_similarity(i, j)

        4) Keep top-k high-importance candidate edges.
           The selected candidates are stored in the same buffers used by
           aggregate_adaptive_graph_neighbors(), so the downstream code
           does not need to be changed.

        Why same-type retrieval first:
        - It is more stable than mixing students and exercises in the first trial.
        - Student neighbors supplement student representation.
        - Exercise neighbors supplement exercise representation.
        - After this version works, cross-type global candidate edges can be added.
        """
        topk = max(1, int(self.adaptive_neighbor_topk))
        semantic_weight = float(getattr(self, "edge_importance_semantic_weight", 0.6))
        diagnostic_weight = float(getattr(self, "edge_importance_diagnostic_weight", 0.4))
        temperature = float(getattr(self, "edge_importance_temperature", 0.2))
        chunk_size = int(getattr(self, "edge_importance_chunk_size", 512))

        device = self.stu_emb.device

        # ---------------------------------------------------------
        # 1. Build concept-level diagnosis representations.
        # ---------------------------------------------------------
        stu_emb_tmp = self.stu_emb.detach()
        exer_emb_tmp = self.exer_emb.detach()
        cpt_emb_tmp = self.cpt_emb.detach()

        batch, dim = stu_emb_tmp.size()
        stu_emb_expand = stu_emb_tmp.view(batch, 1, dim).repeat(1, self.n_cpt, 1)
        stu_cpt_emb = cpt_emb_tmp.repeat(batch, 1).view(batch, self.n_cpt, -1)
        stu_state = (stu_emb_expand * stu_cpt_emb).sum(dim=-1)

        batch, dim = exer_emb_tmp.size()
        exer_emb_expand = exer_emb_tmp.view(batch, 1, dim).repeat(1, self.n_cpt, 1)
        exer_cpt_emb = cpt_emb_tmp.repeat(batch, 1).view(batch, self.n_cpt, -1)
        exer_diff = (exer_emb_expand * exer_cpt_emb).sum(dim=-1)

        # ---------------------------------------------------------
        # 2. Optional LLM semantic embeddings.
        # ---------------------------------------------------------
        stu_sem = self.stu_idcard_buffer.detach().to(device)
        exer_sem = self.exer_idcard_buffer.detach().to(device)

        # ---------------------------------------------------------
        # 3. Student-anchor candidates: student -> similar students.
        # ---------------------------------------------------------
        stu_idx, stu_logits, stu_mask = self._chunked_topk_edge_importance(
            anchor_diag=stu_state,
            candidate_diag=stu_state,
            anchor_sem=stu_sem,
            candidate_sem=stu_sem,
            topk=topk,
            semantic_weight=semantic_weight,
            diagnostic_weight=diagnostic_weight,
            temperature=temperature,
            global_offset=0,
            exclude_self=True,
            chunk_size=chunk_size,
        )

        # ---------------------------------------------------------
        # 4. Exercise-anchor candidates: exercise -> similar exercises.
        #    Exercise ids are shifted by self.n_user in the global graph.
        # ---------------------------------------------------------
        exer_idx, exer_logits, exer_mask = self._chunked_topk_edge_importance(
            anchor_diag=exer_diff,
            candidate_diag=exer_diff,
            anchor_sem=exer_sem,
            candidate_sem=exer_sem,
            topk=topk,
            semantic_weight=semantic_weight,
            diagnostic_weight=diagnostic_weight,
            temperature=temperature,
            global_offset=self.n_user,
            exclude_self=True,
            chunk_size=chunk_size,
        )

        self.register_buffer("adaptive_stu_neighbor_idx", stu_idx)
        self.register_buffer("adaptive_stu_neighbor_mask", stu_mask)
        self.register_buffer("adaptive_exer_neighbor_idx", exer_idx)
        self.register_buffer("adaptive_exer_neighbor_mask", exer_mask)

        # Keep them as parameters so your existing soft / reinforce aggregation
        # path can still optimize them during training if needed.
        self.adaptive_stu_neighbor_logits = nn.Parameter(stu_logits)
        self.adaptive_exer_neighbor_logits = nn.Parameter(exer_logits)

        self._log_info(
            "[Edge Importance Neighbor] built. "
            f"topk={topk}, semantic_weight={semantic_weight}, "
            f"diagnostic_weight={diagnostic_weight}, temperature={temperature}, "
            f"chunk_size={chunk_size}."
        )

    @torch.no_grad()
    def build_full_graph_adaptive_neighbors(self):
        """
        Build a full-graph candidate adjacency for adaptive neighbor selection.

        Unlike the old local builder, this does not search 1-hop/2-hop/4-hop
        neighborhoods in se_norm_graph. Unlike the old edge-importance builder,
        this does not separate student-student and exercise-exercise retrieval.

        All students and exercises are placed into one global node set:
            global node id [0, n_user)                  -> student
            global node id [n_user, n_user + n_exer)   -> exercise

        For every target student and every target exercise, we retrieve top-k
        related nodes from this full node set. The resulting buffers keep the
        same shape as before, so REINFORCE / Evidence Summary can reuse the
        downstream code.
        """
        topk = max(1, int(self.adaptive_neighbor_topk))
        semantic_weight = float(getattr(self, "edge_importance_semantic_weight", 0.6))
        diagnostic_weight = float(getattr(self, "edge_importance_diagnostic_weight", 0.4))
        temperature = max(float(getattr(self, "edge_importance_temperature", 0.2)), 1e-4)
        chunk_size = max(1, int(getattr(self, "edge_importance_chunk_size", 512)))

        device = self.stu_emb.device

        stu_emb_tmp = self.stu_emb.detach()
        exer_emb_tmp = self.exer_emb.detach()
        cpt_emb_tmp = self.cpt_emb.detach()

        batch, dim = stu_emb_tmp.size()
        stu_emb_expand = stu_emb_tmp.view(batch, 1, dim).repeat(1, self.n_cpt, 1)
        stu_cpt_emb = cpt_emb_tmp.repeat(batch, 1).view(batch, self.n_cpt, -1)
        stu_state = (stu_emb_expand * stu_cpt_emb).sum(dim=-1)

        batch, dim = exer_emb_tmp.size()
        exer_emb_expand = exer_emb_tmp.view(batch, 1, dim).repeat(1, self.n_cpt, 1)
        exer_cpt_emb = cpt_emb_tmp.repeat(batch, 1).view(batch, self.n_cpt, -1)
        exer_diff = (exer_emb_expand * exer_cpt_emb).sum(dim=-1)

        all_diag = torch.cat([stu_state, exer_diff], dim=0)

        all_sem = torch.cat([
            self.stu_idcard_buffer.detach().to(device),
            self.exer_idcard_buffer.detach().to(device)
        ], dim=0)

        all_diag_norm = F.normalize(all_diag, p=2, dim=-1)
        all_sem_norm = F.normalize(all_sem, p=2, dim=-1) if all_sem is not None else None
        total_nodes = self.n_user + self.n_exer
        real_topk = min(topk, max(1, total_nodes - 1))

        def retrieve(anchor_start, anchor_end):
            num_anchor = anchor_end - anchor_start
            idx_tensor = torch.zeros(num_anchor, topk, dtype=torch.long)
            logits_tensor = torch.zeros(num_anchor, topk, dtype=torch.float32)
            mask_tensor = torch.zeros(num_anchor, topk, dtype=torch.bool)

            for local_start in range(0, num_anchor, chunk_size):
                local_end = min(local_start + chunk_size, num_anchor)
                global_start = anchor_start + local_start
                global_end = anchor_start + local_end

                diag_sim = torch.matmul(all_diag_norm[global_start:global_end], all_diag_norm.t())
                diag_sim = self._minmax_normalize_score(diag_sim)

                if all_sem_norm is not None:
                    sem_sim = torch.matmul(all_sem_norm[global_start:global_end], all_sem_norm.t())
                    sem_sim = self._minmax_normalize_score(sem_sim)
                    score = semantic_weight * sem_sim + diagnostic_weight * diag_sim
                else:
                    score = diag_sim

                row_ids = torch.arange(global_start, global_end, device=device)
                score[torch.arange(global_end - global_start, device=device), row_ids] = -1e9

                values, indices = torch.topk(score, k=real_topk, dim=1)
                probs = torch.softmax(values / temperature, dim=1)
                logits = torch.log(probs.clamp_min(1e-8))

                batch_size = local_end - local_start
                idx_cpu = indices.long().cpu()
                logits_cpu = logits.float().cpu()
                valid_mask = torch.ones(batch_size, real_topk, dtype=torch.bool)

                idx_tensor[local_start:local_end, :real_topk] = idx_cpu
                logits_tensor[local_start:local_end, :real_topk] = logits_cpu
                mask_tensor[local_start:local_end, :real_topk] = valid_mask

                if real_topk < topk:
                    pad_id = idx_cpu[:, :1].repeat(1, topk - real_topk)
                    idx_tensor[local_start:local_end, real_topk:] = pad_id

            return idx_tensor, logits_tensor, mask_tensor

        stu_idx, stu_logits, stu_mask = retrieve(0, self.n_user)
        exer_idx, exer_logits, exer_mask = retrieve(self.n_user, self.n_user + self.n_exer)

        self.register_buffer("adaptive_stu_neighbor_idx", stu_idx)
        self.register_buffer("adaptive_stu_neighbor_mask", stu_mask)
        self.register_buffer("adaptive_exer_neighbor_idx", exer_idx)
        self.register_buffer("adaptive_exer_neighbor_mask", exer_mask)
        self.adaptive_stu_neighbor_logits = nn.Parameter(stu_logits)
        self.adaptive_exer_neighbor_logits = nn.Parameter(exer_logits)

        self._log_info(
            "[Full Graph Neighbor] built. "
            f"total_nodes={total_nodes}, topk={topk}, real_topk={real_topk}, "
            f"semantic={all_sem_norm is not None}, semantic_weight={semantic_weight}, "
            f"diagnostic_weight={diagnostic_weight}, temperature={temperature}, "
            f"chunk_size={chunk_size}."
        )

    def _setup_full_model(self):
        """Enable every component used by the complete EASE-CD model."""
        self.adaptive_neighbor_mode = "reinforce"
        self.adaptive_neighbor_max_hops = int(self._cfg_get("adaptive_neighbor_max_hops", 4))
        self.summary_neighbor_max_hops = int(self._cfg_get("summary_neighbor_max_hops", 4))
        self.adaptive_neighbor_topk = int(self._cfg_get("…15759 tokens truncated…
                # Convert observed label into signed evidence.
                signed = 1.0 if float(label) >= 0.5 else -1.0
                evidence_weight[b, k] = signed

        # Keep only candidates with real pair-level evidence.
        valid = evidence_weight.abs() > 0
        valid_count = valid.sum(dim=1, keepdim=True)

        # Combine global edge-importance probability and pair-level evidence.
        # The sign is kept, so incorrect evidence can pull the representation in
        # the opposite direction instead of being treated as positive support.
        signed_weight = prob * evidence_weight

        # Normalize by absolute mass to avoid exploding scale when labels are mixed.
        denom = signed_weight.abs().sum(dim=1, keepdim=True).clamp_min(1e-8)
        normalized_weight = signed_weight / denom

        neighbor_emb = all_node_emb[idx]
        evidence_emb = (neighbor_emb * normalized_weight.unsqueeze(-1)).sum(dim=1)

        # Fallback: if no candidate has pair-level evidence, return zero vector.
        # This is safer than falling back to static global similarity, because the
        # previous experiment shows static similarity introduces noise.
        no_evidence = valid_count.squeeze(1) < int(getattr(self, "edge_evidence_min_count", 1))
        if no_evidence.any():
            evidence_emb[no_evidence] = 0.0

        # A small scale prevents the new evidence branch from overwhelming the
        # original GNN/CD representation in early experiments.
        return float(getattr(self, "edge_evidence_scale", 0.2)) * evidence_emb

    def aggregate_adaptive_graph_neighbors(self, node_ids, neighbor_idx, neighbor_logits, neighbor_mask, device):
        if not hasattr(self, "_current_all_graph_node_emb"):
            raise RuntimeError("Adaptive graph neighbor requires _current_all_graph_node_emb.")
        all_node_emb = self._current_all_graph_node_emb.to(device)
        idx = neighbor_idx[node_ids].to(device)
        logits = neighbor_logits[node_ids].to(device)
        mask = neighbor_mask[node_ids].to(device)
        logits = logits.masked_fill(~mask, -1e9)
        prob = torch.softmax(logits, dim=1)
        neighbor_emb = all_node_emb[idx]

        if self.training and self.adaptive_neighbor_mode == "reinforce":
            sample_k = min(max(1, int(self.adaptive_neighbor_sample_k)), prob.size(1))
            sampled_pos = torch.multinomial(prob, num_samples=sample_k, replacement=False)
            sampled_prob = torch.gather(prob, 1, sampled_pos)
            sampled_idx = torch.gather(idx, 1, sampled_pos)
            sampled_emb = all_node_emb[sampled_idx]

            sampled_weight = sampled_prob.detach()
            sampled_weight = sampled_weight / sampled_weight.sum(dim=1, keepdim=True).clamp_min(1e-8)
            log_prob = torch.log(sampled_prob.clamp_min(1e-8)).sum(dim=1)
            if not hasattr(self, "_adaptive_neighbor_log_probs"):
                self._adaptive_neighbor_log_probs = []
            self._adaptive_neighbor_log_probs.append(log_prob)

            return (sampled_emb * sampled_weight.unsqueeze(-1)).sum(dim=1)

        return (neighbor_emb * prob.unsqueeze(-1)).sum(dim=1)

    def cal_adaptive_neighbor_policy_loss(self, y_pd, label):
        if not (
                hasattr(self, "_adaptive_neighbor_log_probs")
                and self._adaptive_neighbor_log_probs
        ):
            return y_pd.new_tensor(0.0), y_pd.new_tensor(0.0)

        log_prob = torch.stack(self._adaptive_neighbor_log_probs, dim=0).sum(dim=0)
        pred = y_pd.detach().view(-1)
        target = label.detach().float().view(-1)
        abs_error = torch.abs(pred - target)

        if self.adaptive_neighbor_reward_mode == "binary":
            reward = torch.where(
                abs_error <= self.adaptive_neighbor_reward_threshold,
                torch.ones_like(abs_error),
                -torch.ones_like(abs_error),
            )
        else:
            reward = (1.0 - abs_error).clamp(0.0, 1.0)

        baseline = reward.mean().detach()
        advantage = reward - baseline
        policy_loss = -(advantage * log_prob).mean()
        return policy_loss, reward.mean()

    def cal_adaptive_neighbor_entropy(self, stu_id, exer_id):
        stu_logits = self.adaptive_stu_neighbor_logits[stu_id]
        stu_mask = self.adaptive_stu_neighbor_mask[stu_id].to(stu_logits.device)
        stu_logits = stu_logits.masked_fill(~stu_mask, -1e9)
        stu_prob = torch.softmax(stu_logits, dim=1)
        stu_entropy = -(stu_prob * torch.log(stu_prob.clamp_min(1e-8))).sum(dim=1).mean()

        exer_logits = self.adaptive_exer_neighbor_logits[exer_id]
        exer_mask = self.adaptive_exer_neighbor_mask[exer_id].to(exer_logits.device)
        exer_logits = exer_logits.masked_fill(~exer_mask, -1e9)
        exer_prob = torch.softmax(exer_logits, dim=1)
        exer_entropy = -(exer_prob * torch.log(exer_prob.clamp_min(1e-8))).sum(dim=1).mean()
        return 0.5 * (stu_entropy + exer_entropy)


    def graph_emb_compute(self, se_ct_adj, se_ict_adj, x_emb, y_emb, reduction='sum', dropout=False):
        all_embed = torch.cat((x_emb, y_emb), dim=0)
        emb_lists = [all_embed]
        agg_emb_ct, agg_emb_ict = all_embed, all_embed
        emb_ct_lists, emb_ict_list = [], []
        for _ in range(self.model_cfg['n_gnn_layer']):
            if not dropout:
                '''Fusion results form Semantic-correct GNN and Semantic-wrong GNN'''
                agg_emb_ct = torch.sparse.mm(se_ct_adj, emb_lists[-1])
                agg_emb_ict = torch.sparse.mm(se_ict_adj, emb_lists[-1])

                agg_emb = agg_emb_ct + agg_emb_ict
                emb_lists.append(agg_emb)
            else:
                '''Semantic-correct GNN and Semantic-wrong GNN'''
                agg_emb_ct = torch.sparse.mm(se_ct_adj, agg_emb_ct)
                agg_emb_ict = torch.sparse.mm(se_ict_adj, agg_emb_ict)

                emb_ct_lists.append(agg_emb_ct)
                emb_ict_list.append(agg_emb_ict)
        if reduction == "mean":
            if not dropout:
                light_out = torch.mean(torch.stack(emb_lists, dim=1), dim=1)
                stu_abit_all, exer_diff_all = [light_out[:self.n_user, :]], [light_out[self.n_user:, :]]
            else:
                light_out_ct = torch.mean(torch.stack(emb_ct_lists, dim=1), dim=1)
                light_out_ict = torch.mean(torch.stack(emb_ict_list, dim=1), dim=1)
                stu_abit_all = [light_out_ct[:self.n_user, :], light_out_ict[:self.n_user, :]]
                exer_diff_all = [light_out_ct[self.n_user:, :], light_out_ict[self.n_user:, :]]
        elif reduction == "final":
            light_out = emb_lists[-1]
            stu_abit_all = [light_out[:self.n_user, :]]
            exer_diff_all = [light_out[self.n_user:, :]]
        elif reduction == "sum":
            if not dropout:
                light_out = torch.sum(torch.stack(emb_lists, dim=1), dim=1)
                stu_abit_all, exer_diff_all = [light_out[:self.n_user, :]], [light_out[self.n_user:, :]]
            else:
                light_out_ct = torch.sum(torch.stack(emb_ct_lists, dim=1), dim=1)
                light_out_ict = torch.sum(torch.stack(emb_ict_list, dim=1), dim=1)
                stu_abit_all = [light_out_ct[:self.n_user, :], light_out_ict[:self.n_user, :]]
                exer_diff_all = [light_out_ct[self.n_user:, :], light_out_ict[self.n_user:, :]]
        elif reduction == "concact":
            if not dropout:
                light_out = torch.cat(emb_lists, dim=-1)
                stu_abit_all, exer_diff_all = [light_out[:self.n_user, :]], [light_out[self.n_user:, :]]
            else:
                light_out_ct = torch.cat(emb_ct_lists, dim=-1)
                light_out_ict = torch.cat(emb_ict_list, dim=-1)
                stu_abit_all = [light_out_ct[:self.n_user, :], light_out_ict[:self.n_user, :]]
                exer_diff_all = [light_out_ct[self.n_user:, :], light_out_ict[self.n_user:, :]]

        return stu_abit_all, exer_diff_all

    def graph_representations(self, dropout=False, Q_mat=None, vgae_kl=False):
        def _get_stu_exer_to_cpt(stu_emb, exer_emb, cpt_emb):
            # Student ability
            batch, dim = stu_emb.size()
            stu_emb = stu_emb.view(batch, 1, dim).repeat(1, self.n_cpt, 1)
            stu_cpt_emb = cpt_emb.repeat(batch, 1).view(batch, self.n_cpt, -1)
            stu_state = (stu_emb * stu_cpt_emb).sum(dim=-1, keepdim=False)
            # Exercise difficulty
            batch, dim = exer_emb.size()
            exer_emb = exer_emb.view(batch, 1, dim).repeat(1, self.n_cpt, 1)
            exer_cpt_emb = cpt_emb.repeat(batch, 1).view(batch, self.n_cpt, -1)
            exer_diff = (exer_emb * exer_cpt_emb).sum(dim=-1, keepdim=False)
            return stu_state, exer_diff

        stu_emb_tmp, exer_emb_tmp, cpt_emb_tmp = self.stu_emb, self.exer_emb, self.cpt_emb  # initial emb
        stu_state, exer_diff = _get_stu_exer_to_cpt(stu_emb_tmp, exer_emb_tmp,
                                                    cpt_emb_tmp)  # Initialization of knowledge integration
        # Whether update GNN Graph Structure
        if dropout:
            if self.model_cfg['dp_type'] == 'vgae':
                se_ct_adj, se_ict_adj = self.se_ct_norm_graph, self.se_ict_norm_graph
                stu_abit_all, exer_diff_all = self.graph_emb_compute(se_ct_adj, se_ict_adj, stu_state, exer_diff,
                                                                     reduction='mean', dropout=True)

                if vgae_kl:
                    '''Graph Reconstructive-Contrastive Learning'''
                    se_ct_adj_new, se_ict_adj_new = self.vgae_genetare(stu_abit_all, exer_diff_all, Q_mat=Q_mat)
                    stu_abit_mix, exer_diff_mix = self.graph_emb_compute(se_ct_adj_new, se_ict_adj_new, stu_state,
                                                                         exer_diff, reduction='sum', dropout=False)
                    return stu_abit_all, exer_diff_all, stu_abit_mix, exer_diff_mix
                else:
                    '''Contrastive Learning View'''
                    with torch.no_grad():
                        se_ct_adj_new, se_ict_adj_new = self.vgae_genetare(stu_abit_all, exer_diff_all, Q_mat=Q_mat)
                    stu_abit_all_new, exer_diff_all_new = self.graph_emb_compute(se_ct_adj_new, se_ict_adj_new,
                                                                                 stu_state, exer_diff, reduction='sum',
                                                                                 dropout=dropout)
                    return stu_abit_all_new, exer_diff_all_new
        else:
            se_ct_adj, se_ict_adj = self.se_ct_norm_graph, self.se_ict_norm_graph
            stu_abit_all, exer_diff_all = self.graph_emb_compute(se_ct_adj, se_ict_adj, stu_state, exer_diff)
            return stu_abit_all[0], exer_diff_all[0]

    def vgae_encoder(self, stu_abit_all, exer_diff_all):
        ct_node_emb = torch.concat([stu_abit_all[0], exer_diff_all[0]], axis=0)
        ict_node_emb = torch.concat([stu_abit_all[1], exer_diff_all[1]], axis=0)

        ct_mean, ct_std = ct_node_emb, self.ct_encoder_std(ct_node_emb)
        ict_mean, ict_std = ict_node_emb, self.ict_encoder_std(ict_node_emb)

        ct_guassian_noise = torch.randn(ct_mean.shape).cuda()
        ict_guassian_noise = torch.randn(ict_mean.shape).cuda()

        ct_ret = ct_guassian_noise * torch.exp(ct_std) + ct_mean
        ict_ret = ict_guassian_noise * torch.exp(ict_std) + ict_mean

        return [ct_ret, ct_mean, ct_std], [ict_ret, ict_mean, ict_std]

    def vgae_genetare(self, stu_abit_all, exer_diff_all, Q_mat=None):
        def graph_norm(se_graph):
            ind = se_graph._indices()
            row, col = ind[0, :], ind[1, :]
            rowsum = torch.sparse.sum(se_graph, dim=-1).to_dense()
            d_inv_sqrt = torch.reshape(torch.pow(rowsum, -0.5), [-1])
            d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
            row_inv_sqrt = d_inv_sqrt[row]
            col_inv_sqrt = d_inv_sqrt[col]
            values = torch.mul(se_graph._values(), row_inv_sqrt)
            values = torch.mul(values, col_inv_sqrt)
            return torch.sparse.FloatTensor(se_graph._indices(), values, se_graph.shape)

        ct_info, ict_info = self.vgae_encoder(stu_abit_all, exer_diff_all)
        ct_res_input = torch.cat((ct_info[0][self.ct_ind_upper[0]] - ct_info[0][self.ct_ind_upper[1]],
                                  ct_info[0][self.ct_ind_lower[1]] - ct_info[0][self.ct_ind_lower[0]]), dim=0)
        ct_edge_pred = torch.sigmoid(self.ct_decoder(ct_res_input))
        ict_res_input = torch.cat((ict_info[0][self.ict_ind_upper[1]] - ct_info[0][self.ict_ind_upper[0]],
                                   ct_info[0][self.ict_ind_lower[0]] - ct_info[0][self.ict_ind_lower[1]]), dim=0)
        ict_edge_pred = torch.sigmoid(self.ict_decoder(ict_res_input))

        val_ct_new = torch.squeeze(ct_edge_pred)
        val_ict_new = torch.squeeze(ict_edge_pred)

        se_ct_graph = torch.sparse.FloatTensor(self.ct_ind, val_ct_new, self.se_ct_norm_graph.shape)
        se_ict_graph = torch.sparse.FloatTensor(self.ict_ind, val_ict_new, self.se_ict_norm_graph.shape)
        se_ct_norm_graph = graph_norm(se_ct_graph)
        se_ict_norm_graph = graph_norm(se_ict_graph)
        return se_ct_norm_graph, se_ict_norm_graph

    def forward(self, batch_s_emb, batch_e_emb, batch_e_disc, e_Qmat):
        batch_s_emb, batch_e_emb = torch.sigmoid(self.prednet_stu(batch_s_emb)), torch.sigmoid(
            self.prednet_exer(batch_e_emb))

        batch_e_disc = torch.sigmoid(batch_e_disc)
        o = e_Qmat * (batch_s_emb - batch_e_emb) * batch_e_disc
        input_x = self.drop_1(torch.tanh(self.prednet_1(o)))
        input_x = self.drop_2(torch.tanh(self.prednet_2(input_x)))
        output = self.prednet_final(input_x).sigmoid()
        return output

    # def forward_test(self, stu_id, exer_id, Q_mat, **kwargs):
    #     stu_abit, exer_diff = self.graph_representations()
    #     # batch_s_emb, batch_e_emb = torch.sigmoid(self.prednet_stu(stu_abit[stu_id])), torch.sigmoid(self.prednet_exer(exer_diff[exer_id]))
    #     ###
    #     batch_stu_emb, batch_exer_emb = self.concat_idcard_after_gnn(
    #         stu_abit[stu_id],
    #         exer_diff[exer_id],
    #         stu_id,
    #         exer_id
    #     )
    #
    #     batch_s_emb = torch.sigmoid(self.prednet_stu(batch_stu_emb))
    #     batch_e_emb = torch.sigmoid(self.prednet_exer(batch_exer_emb))
    #     ###
    #     batch_e_disc = torch.sigmoid(self.exer_disc[exer_id])
    #     e_Qmat = Q_mat[exer_id]
    #     o = e_Qmat * (batch_s_emb - batch_e_emb) * batch_e_disc
    #     input_x = self.drop_1(torch.tanh(self.prednet_1(o)))
    #     input_x = self.drop_2(torch.tanh(self.prednet_2(input_x)))
    #     output = self.prednet_final(input_x).sigmoid()
    #     return output

    def forward_test(self, stu_id, exer_id, Q_mat, **kwargs):
        stu_abit, exer_diff = self.graph_representations()
        self._current_stu_abit_all = stu_abit
        self._current_exer_diff_all = exer_diff
        self._current_all_graph_node_emb = torch.cat([stu_abit, exer_diff], dim=0)

        batch_stu_emb, batch_exer_emb = self.concat_idcard_after_gnn(
            stu_abit[stu_id],
            exer_diff[exer_id],
            stu_id,
            exer_id
        )

        batch_s_emb = torch.sigmoid(self.prednet_stu(batch_stu_emb))
        batch_e_emb = torch.sigmoid(self.prednet_exer(batch_exer_emb))

        batch_e_disc = torch.sigmoid(self.exer_disc[exer_id])
        e_Qmat = Q_mat[exer_id]

        o = e_Qmat * (batch_s_emb - batch_e_emb) * batch_e_disc
        input_x = self.drop_1(torch.tanh(self.prednet_1(o)))
        input_x = self.drop_2(torch.tanh(self.prednet_2(input_x)))
        traditional_output = self.prednet_final(input_x).sigmoid()

        return self.apply_llm_diagnosis(stu_id, exer_id, traditional_output)

    @torch.no_grad()
    def predict(self, stu_id, exer_id, Q_mat, **kwargs):
        return {
            'y_pd': self.forward_test(stu_id, exer_id, Q_mat).flatten(),
        }

    def regularize(self, model):
        reg_loss = 0
        for W in model.parameters():
            reg_loss += W.norm(2).square()
        return reg_loss

    def cal_auc_rank_loss(self, y_pd, label):
        weight = float(getattr(self, "auc_rank_weight", 0.0))
        if weight <= 0:
            return y_pd.new_tensor(0.0)

        score = y_pd.view(-1)
        label = label.view(-1)
        pos_score = score[label >= 0.5]
        neg_score = score[label < 0.5]
        if pos_score.numel() == 0 or neg_score.numel() == 0:
            return y_pd.new_tensor(0.0)

        margin = float(getattr(self, "auc_rank_margin", 0.0))
        pair_diff = pos_score.view(-1, 1) - neg_score.view(1, -1)
        return F.softplus(margin - pair_diff).mean()

    def cal_loss(self, **kwargs):
        stu_id = kwargs['stu_id']
        exer_id = kwargs['exer_id']
        Q_mat = kwargs['Q_mat']

        stu_abit, exer_diff = self.graph_representations()
        self._current_stu_abit_all = stu_abit
        self._current_exer_diff_all = exer_diff
        self._current_all_graph_node_emb = torch.cat([stu_abit, exer_diff], dim=0)
        self._adaptive_neighbor_log_probs = []
        bce_loss, reg_loss = torch.tensor(0), torch.tensor(0)

        # y_pd = self(stu_abit[stu_id], exer_diff[exer_id], self.exer_disc[exer_id], Q_mat[exer_id])
        ###
        batch_stu_emb, batch_exer_emb = self.concat_idcard_after_gnn(
            stu_abit[stu_id],
            exer_diff[exer_id],
            stu_id,
            exer_id
        )

        traditional_y_pd = self.forward(
            batch_stu_emb,
            batch_exer_emb,
            self.exer_disc[exer_id],
            Q_mat[exer_id]
        )
        y_pd = self.apply_llm_diagnosis(stu_id, exer_id, traditional_y_pd)
        ###
        bce_loss = F.binary_cross_entropy(
            input=y_pd.flatten(), target=kwargs['label']
        )
        auc_rank_loss = self.cal_auc_rank_loss(y_pd=y_pd.flatten(), label=kwargs['label'])
        weighted_auc_rank_loss = self.auc_rank_weight * auc_rank_loss
        adaptive_entropy = self.cal_adaptive_neighbor_entropy(stu_id, exer_id)
        adaptive_entropy_loss = self.adaptive_neighbor_entropy_weight * adaptive_entropy
        adaptive_policy_loss, adaptive_reward = self.cal_adaptive_neighbor_policy_loss(
            y_pd=y_pd.flatten(),
            label=kwargs['label']
        )
        adaptive_policy_loss = self.adaptive_neighbor_rl_weight * adaptive_policy_loss

        if reg_loss.item() == 0:
            loss = bce_loss + weighted_auc_rank_loss + adaptive_entropy_loss + adaptive_policy_loss
            loss_dict = {'bce_loss': bce_loss}
        else:
            loss = bce_loss + reg_loss + weighted_auc_rank_loss + adaptive_entropy_loss + adaptive_policy_loss
            loss_dict = {'bce_loss': bce_loss, 'reg_loss': reg_loss}

        if float(getattr(self, "auc_rank_weight", 0.0)) > 0:
            loss_dict.update({
                'auc_rank_loss': auc_rank_loss,
                'weighted_auc_rank_loss': weighted_auc_rank_loss
            })

        loss_dict.update({
            'adaptive_neighbor_entropy': adaptive_entropy,
            'adaptive_neighbor_entropy_loss': adaptive_entropy_loss,
            'adaptive_neighbor_policy_loss': adaptive_policy_loss,
            'adaptive_neighbor_reward': adaptive_reward
        })

        return loss, loss_dict

