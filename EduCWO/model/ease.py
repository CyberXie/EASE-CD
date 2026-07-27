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

# ================================================================
# 消融实验只改这里：每组都以完整模型为基准，只单独移除一个组件。
# 1 = full（完整模型）
# 2 = wo_id_card（移除整个 Identity Card 分支）
# 3 = wo_llm_diagnosis（只移除直接 LLM 诊断融合）
# 4 = wo_semantic_embedding（只移除语义 embedding 拼接）
# 5 = wo_retrieval（只移除自适应证据检索）
# 6 = llm_only / w/o Structural Reasoning（移除传统 GNN，只用大模型诊断）
# ================================================================
ABLATION_STAGE = 1
ABLATION_STAGE_NAMES = {
    1: "full",
    2: "wo_id_card",
    3: "wo_llm_diagnosis",
    4: "wo_semantic_embedding",
    5: "wo_retrieval",
    6: "llm_only",
}
ABLATION_CODE_VERSION = "leave_one_out_v6_hyperparameter"

# ================================================================
# 超参数实验只改这里两个数字（ABLATION_STAGE 保持为 1）
# 测 GNN 层数：只改 GNN_LAYER_NUM，TOPK_NUM 保持 32
# 测检索 topk：只改 TOPK_NUM，GNN_LAYER_NUM 保持 2
# ================================================================
GNN_LAYER_NUM = 2
TOPK_NUM = 24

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
        stu_sem = None
        exer_sem = None

        if getattr(self, "use_stu_idcard", False) and hasattr(self, "stu_idcard_buffer"):
            stu_sem = self.stu_idcard_buffer.detach().to(device)

        if getattr(self, "use_exer_idcard", False) and hasattr(self, "exer_idcard_buffer"):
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

        all_sem = None
        if (
            getattr(self, "use_stu_idcard", False)
            and getattr(self, "use_exer_idcard", False)
            and hasattr(self, "stu_idcard_buffer")
            and hasattr(self, "exer_idcard_buffer")
            and self.stu_idcard_buffer.size(1) == self.exer_idcard_buffer.size(1)
        ):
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

    def _setup_ablation_experiment(self):
        """
        Paper-facing leave-one-component-out ablations.

        Every experiment starts from the same complete model. A stage removes
        exactly the named component; it is not a cumulative add-on ladder.
        """
        try:
            raw_experiment = ABLATION_STAGE_NAMES[int(ABLATION_STAGE)]
        except (TypeError, ValueError, KeyError):
            raise ValueError(
                f"Invalid ABLATION_STAGE={ABLATION_STAGE!r}. "
                "Please set ABLATION_STAGE to an integer from 1 to 6."
            )
        self.ablation_experiment = raw_experiment
        self.ablation_experiment_raw = raw_experiment

        # Complete-model defaults. The six stages below only turn components
        # off; all unrelated training and inference logic remains unchanged.
        # The ablation number is the single source of truth. Do not let an old
        # YAML/JSON switch silently turn ID cards off in both stage 1 and stage 2.
        configured_idcard = True
        self.use_stu_idcard = configured_idcard
        self.use_stu_neighbor_idcard = False
        self.use_exer_idcard = configured_idcard
        self.use_idcard_embedding_concat = configured_idcard
        self.use_idcard_features = self.use_idcard_embedding_concat

        self.use_prob_neighbor_pretrain = False
        self.use_adaptive_graph_neighbor = True
        self.adaptive_neighbor_build_strategy = "global"
        self.adaptive_neighbor_mode = "reinforce"
        self.adaptive_neighbor_max_hops = int(self._cfg_get("adaptive_neighbor_max_hops", 4))
        self.summary_neighbor_max_hops = int(self._cfg_get("summary_neighbor_max_hops", 4))
        self.adaptive_neighbor_topk = int(self._cfg_get("adaptive_neighbor_topk", 32))
        self.adaptive_neighbor_sample_k = int(self._cfg_get("adaptive_neighbor_sample_k", 16))
        # Keep the complete-model modules genuinely active. Otherwise an old
        # config value of 0 would make full and its ablation mathematically equal.
        self.default_adaptive_neighbor_rl_weight = 0.1
        self.adaptive_neighbor_rl_weight = self.default_adaptive_neighbor_rl_weight
        self.adaptive_neighbor_reward_mode = str(self._cfg_get("adaptive_neighbor_reward_mode", "soft"))
        self.adaptive_neighbor_reward_threshold = float(self._cfg_get("adaptive_neighbor_reward_threshold", 0.3))
        self.adaptive_neighbor_twohop_decay = float(self._cfg_get("adaptive_neighbor_twohop_decay", 0.5))
        self.default_adaptive_neighbor_entropy_weight = float(self._cfg_get("adaptive_neighbor_entropy_weight", 1e-4))
        self.adaptive_neighbor_entropy_weight = self.default_adaptive_neighbor_entropy_weight

        self.edge_importance_semantic_weight = 0.6
        self.edge_importance_diagnostic_weight = 0.4
        self.edge_importance_temperature = float(self._cfg_get("edge_importance_temperature", 0.2))
        self.edge_importance_chunk_size = int(self._cfg_get("edge_importance_chunk_size", 512))
        self.use_evidence_aware_edge_importance = False
        self.edge_evidence_scale = float(self._cfg_get("edge_evidence_scale", 0.2))
        self.edge_evidence_min_count = int(self._cfg_get("edge_evidence_min_count", 1))
        self.use_evidence_summary_edge_importance = True
        self.edge_summary_dim = 4
        self.edge_summary_scale = float(self._cfg_get("edge_summary_scale", 1.0))
        self.auc_rank_weight = float(self._cfg_get("auc_rank_weight", 0.005))
        self.auc_rank_margin = float(self._cfg_get("auc_rank_margin", 0.0))
        self.evidence_summary_order = "summary_then_reinforce"

        self.use_adaptive_graph_neighbor_in_llm = bool(
            self._cfg_get("use_adaptive_graph_neighbor_in_llm", True)
        )
        self.adaptive_graph_neighbor_llm_topk = 5
        self.adaptive_neighbor_inter_path = self._cfg_get(
            "adaptive_neighbor_inter_path",
            self._data_path(f"{self.cfg.dataset}-train.inter.csv")
        )
        self.adaptive_neighbor_inter_label = {}

        self.use_llm_diagnosis = True
        self.llm_diagnosis_mode = "hybrid"
        self.use_structural_reasoning = True
        self.ablation_paper_label = self.ablation_experiment
        self.traditional_weight = 0.7
        self.llm_weight = 0.3
        self._ablation_llm_check_logged = False

        # Independent ablations: remove one component from the defaults above.
        if self.ablation_experiment == "wo_id_card":
            self.use_stu_idcard = False
            self.use_exer_idcard = False
            self.use_idcard_embedding_concat = False
            self.use_idcard_features = False
        elif self.ablation_experiment == "wo_llm_diagnosis":
            self.use_llm_diagnosis = False
            self.use_adaptive_graph_neighbor_in_llm = False
        elif self.ablation_experiment == "wo_semantic_embedding":
            # Keep ID-card buffers for retrieval similarity and LLM prompts;
            # only remove their concatenation into the graph predictor.
            self.use_idcard_embedding_concat = False
            self.use_idcard_features = False
        elif self.ablation_experiment == "wo_retrieval":
            self.use_adaptive_graph_neighbor = False
            self.use_adaptive_graph_neighbor_in_llm = False
            self.adaptive_neighbor_rl_weight = 0.0
            self.adaptive_neighbor_entropy_weight = 0.0
            self.use_evidence_summary_edge_importance = False
        elif self.ablation_experiment == "llm_only":
            # w/o Structural Reasoning: no GNN/structural prediction, no
            # graph-neighbor retrieval, and no reinforcement-learning branch.
            # The LLM still receives the student/exercise textual reports.
            self.ablation_paper_label = "wo_structural_reasoning"
            self.use_structural_reasoning = False
            self.use_stu_idcard = False
            self.use_exer_idcard = False
            self.use_idcard_embedding_concat = False
            self.use_idcard_features = False
            self.use_adaptive_graph_neighbor = False
            self.use_adaptive_graph_neighbor_in_llm = False
            self.adaptive_neighbor_rl_weight = 0.0
            self.adaptive_neighbor_entropy_weight = 0.0
            self.use_evidence_summary_edge_importance = False
            self.use_llm_diagnosis = True
            self.llm_diagnosis_mode = "llm_only"
            self.traditional_weight = 0.0
            self.llm_weight = 1.0

        self._log_info(
            "[Ablation] "
            f"code_version={ABLATION_CODE_VERSION}, "
            f"source_file={os.path.abspath(__file__)}, "
            f"experiment={self.ablation_experiment}, "
            f"raw_experiment={self.ablation_experiment_raw}, "
            f"paper_label={self.ablation_paper_label}, "
            f"stage={ABLATION_STAGE}, "
            f"structural_reasoning={self.use_structural_reasoning}, "
            f"adaptive={self.use_adaptive_graph_neighbor}, "
            f"builder={self.adaptive_neighbor_build_strategy}, "
            f"mode={self.adaptive_neighbor_mode}, "
            f"topk={self.adaptive_neighbor_topk}, "
            f"sample_k={self.adaptive_neighbor_sample_k}, "
            f"rl_weight={self.adaptive_neighbor_rl_weight}, "
            f"rl_default={self.default_adaptive_neighbor_rl_weight}, "
            f"reward={self.adaptive_neighbor_reward_mode}, "
            f"reward_threshold={self.adaptive_neighbor_reward_threshold}, "
            f"max_hops={self.adaptive_neighbor_max_hops}, "
            f"summary_max_hops={self.summary_neighbor_max_hops}, "
            f"entropy_weight={self.adaptive_neighbor_entropy_weight}, "
            f"llm={self.use_llm_diagnosis}, "
            f"llm_mode={self.llm_diagnosis_mode}, "
            f"llm_neighbor={self.use_adaptive_graph_neighbor_in_llm}, "
            f"idcard_features={self.use_idcard_features}, "
            f"idcard_concat={self.use_idcard_embedding_concat}, "
            f"stu_idcard={self.use_stu_idcard}, "
            f"stu_neighbor_idcard={self.use_stu_neighbor_idcard}, "
            f"exer_idcard={self.use_exer_idcard}, "
            f"edge_sem_w={self.edge_importance_semantic_weight}, "
            f"edge_diag_w={self.edge_importance_diagnostic_weight}, "
            f"evidence_aware={self.use_evidence_aware_edge_importance}, "
            f"evidence_summary={self.use_evidence_summary_edge_importance}, "
            f"summary_order={self.evidence_summary_order}, "
            f"evidence_scale={self.edge_evidence_scale}, "
            f"summary_scale={self.edge_summary_scale}, "
            f"auc_rank_weight={self.auc_rank_weight}, "
            f"auc_rank_margin={self.auc_rank_margin}"
        )

    def _setup_hyperparameter_experiment(self):
        if int(ABLATION_STAGE) != 1:
            self.hyperparameter_experiment = "off"
            return

        gnn_layers = int(GNN_LAYER_NUM)
        retrieval_topk = int(TOPK_NUM)
        if gnn_layers < 1:
            raise ValueError("GNN_LAYER_NUM must be at least 1.")
        if retrieval_topk < 16:
            raise ValueError("TOPK_NUM must be at least 16 because sample_k is fixed at 16.")

        self.model_cfg['n_gnn_layer'] = gnn_layers
        self.adaptive_neighbor_topk = retrieval_topk
        self.adaptive_neighbor_sample_k = 16
        if gnn_layers == 2 and retrieval_topk == 32:
            self.hyperparameter_experiment = "off"
        else:
            self.hyperparameter_experiment = (
                f"gnn_layers_{gnn_layers}_topk_{retrieval_topk}"
            )
        self._log_info(
            "[Hyperparameter] "
            f"GNN_LAYER_NUM={gnn_layers}, "
            f"TOPK_NUM={retrieval_topk}, sample_k=16"
        )


    def _init_llm_stats(self):
        self.llm_cache_hit_count = 0
        self.llm_online_call_count = 0
        self.llm_fallback_count = 0
        self.llm_error_count = 0
        self.llm_last_report_total = 0
        self.llm_lock = threading.RLock()
        self.llm_client_cursor = 0
        self.llm_pending_cache_writes = 0
        self.llm_dirty_cache = False
        self.llm_thread_local = threading.local()

    def _report_llm_stats(self, force=False):
        with self.llm_lock:
            total = (
                    self.llm_cache_hit_count
                    + self.llm_online_call_count
                    + self.llm_fallback_count
                    + self.llm_error_count
            )
        if not force and total - self.llm_last_report_total < 100:
            return

        with self.llm_lock:
            self.llm_last_report_total = total
            online_call_count = self.llm_online_call_count
            cache_hit_count = self.llm_cache_hit_count
            fallback_count = self.llm_fallback_count
            error_count = self.llm_error_count
        self._log_info(
            "[LLM Stats] "
            f"total={total}, "
            f"online={online_call_count}, "
            f"cache_hit={cache_hit_count}, "
            f"fallback_no_client={fallback_count}, "
            f"error={error_count}"
        )

    def _next_llm_client(self):
        with self.llm_lock:
            if not getattr(self, "zhipu_api_keys", None):
                return None
            key_idx = self.llm_client_cursor % len(self.zhipu_api_keys)
            api_key = self.zhipu_api_keys[key_idx]
            self.llm_client_cursor += 1

        # Do not share one SDK client object across worker threads. Some HTTP
        # clients serialize requests internally; keeping clients thread-local
        # makes the ThreadPoolExecutor actually issue concurrent requests.
        if not hasattr(self.llm_thread_local, "clients"):
            self.llm_thread_local.clients = {}
        if key_idx not in self.llm_thread_local.clients:
            self.llm_thread_local.clients[key_idx] = ZhipuAI(api_key=api_key)
        client = self.llm_thread_local.clients[key_idx]
        return client

    def _inc_llm_stat(self, name, value=1):
        with self.llm_lock:
            setattr(self, name, getattr(self, name) + value)

    def build_cfg(self):
        self.n_user = self.datatmp_cfg['dt_info']['stu_count']
        self.n_exer = self.datatmp_cfg['dt_info']['exer_count']
        self.n_cpt = self.datatmp_cfg['dt_info']['cpt_count']

    def add_extra_data(self, **kwargs):
        super().add_extra_data()

    def build_model(self):
        self.stu_emb = nn.Parameter(init(torch.empty(self.n_user, self.model_cfg['emb_dim'])))
        self.exer_emb = nn.Parameter(init(torch.empty(self.n_exer, self.model_cfg['emb_dim'])))
        self.cpt_emb = nn.Parameter(init(torch.empty(self.n_cpt, self.model_cfg['emb_dim'])))
        self.exer_disc = nn.Parameter(init(torch.empty(self.n_exer, 1)))
        # Cognitve Diagnosis Layer

        self._setup_ablation_experiment()
        self._setup_hyperparameter_experiment()
        self._init_llm_stats()

        # Similar-student ID-card retrieval is intentionally disabled in this
        # file, so no student-neighbor top-k table is built.
        self.stu_neighbor_topk = 0

        # Zhipu API.
        # Use ZHIPUAI_API_KEYS for multi-key parallel calls, separated by
        # comma/semicolon/space. ZHIPUAI_API_KEY is still supported for one key.
        raw_api_keys = str(
            self._cfg_get("zhipu_api_keys", None)
            or os.getenv("ZHIPUAI_API_KEYS", "")
            or os.getenv("ZHIPUAI_API_KEY", "")
        )
        api_keys = [k.strip() for k in re.split(r"[,;\s]+", raw_api_keys) if k.strip()]
        self.zhipu_api_keys = api_keys if self.use_llm_diagnosis else []
        self.zhipu_clients = [ZhipuAI(api_key=key) for key in api_keys] if self.use_llm_diagnosis else []
        self.zhipu_client = self.zhipu_clients[0] if self.zhipu_clients else None
        # self.llm_max_workers = int(self._cfg_get("llm_max_workers", min(16, max(1, len(self.zhipu_clients)))))
        # self.llm_max_workers = max(1, min(self.llm_max_workers, max(1, len(self.zhipu_clients))))
        self.llm_max_workers = 8
        self.llm_save_every = int(self._cfg_get("llm_save_every", 5000))
        self.llm_cache_key_mode = str(self._cfg_get("llm_cache_key_mode", "prompt_hash"))

        if self.use_llm_diagnosis and self.zhipu_clients:
            self._log_info(
                "[LLM] enabled: "
                f"{len(self.zhipu_clients)} API key(s), "
                f"max_workers={self.llm_max_workers}, "
                f"cache_key_mode={self.llm_cache_key_mode}, "
                f"save_every={self.llm_save_every}, "
                "online calls will be used for cache misses."
            )
        else:
            self.zhipu_client = None
            if self.use_llm_diagnosis:
                raise RuntimeError(
                    "LLM diagnosis is enabled, but no API key is set. "
                    "Please export ZHIPUAI_API_KEYS or ZHIPUAI_API_KEY before running llm_cd or later stages, "
                    "or switch ablation_experiment to a non-LLM setting."
                )

        stu_pred_input_dim = self.n_cpt
        exer_pred_input_dim = self.n_cpt

        # ---------- Student semantic ID card ----------
        if self.use_stu_idcard:
            self.stu_idcard_path = self._cfg_get(
                "stu_idcard_path",
                self._data_path(f"{self.cfg.dataset}-stu-idcard.csv")
            )
            self.stu_idcard = self.load_idcard(
                file_path=self.stu_idcard_path,
                id_col='stu_id',
                emb_col='stu_idcard',
                num_nodes=self.n_user
            )

            self.stu_idcard_dim = self.stu_idcard.shape[1]
            self.register_buffer('stu_idcard_buffer', self.stu_idcard)

            if self.use_idcard_embedding_concat:
                self.stu_idcard_proj = nn.Linear(self.stu_idcard_dim, self.n_cpt)
                stu_pred_input_dim += self.n_cpt

            # Similar-student semantic ID cards are not used in this ablation.
            # Student-side semantic enhancement comes only from the target
            # student's own ID-card.

        # ---------- Exercise semantic ID card ----------
        if self.use_exer_idcard:
            self.exer_idcard_path = self._cfg_get(
                "exer_idcard_path",
                self._data_path(f"{self.cfg.dataset}-exer-idcard.csv")
            )
            self.exer_idcard = self.load_idcard(
                file_path=self.exer_idcard_path,
                id_col='exer_id',
                emb_col='exer_idcard',
                num_nodes=self.n_exer
            )

            self.exer_idcard_dim = self.exer_idcard.shape[1]
            self.register_buffer('exer_idcard_buffer', self.exer_idcard)

            if self.use_idcard_embedding_concat:
                self.exer_idcard_proj = nn.Linear(self.exer_idcard_dim, self.n_cpt)
                exer_pred_input_dim += self.n_cpt

        if self.use_prob_neighbor_pretrain:
            self.prob_neighbor_path = self._cfg_get(
                "prob_neighbor_path",
                self._data_path(f"{self.cfg.dataset}-prob-neighbor-pretrain-direct.json")
            )
            self.use_prob_neighbor_in_llm = bool(self._cfg_get("use_prob_neighbor_in_llm", True))
            self.prob_neighbor_llm_topk = int(self._cfg_get("prob_neighbor_llm_topk", 5))
            self.prob_neighbor_inter_path = self._cfg_get(
                "prob_neighbor_inter_path",
                self._data_path(f"{self.cfg.dataset}-train.inter.csv")
            )
            loaded_prob_neighbor = self.load_prob_neighbor_pretrain(self.prob_neighbor_path)
            if loaded_prob_neighbor:
                self.prob_neighbor_inter_label = self.load_inter_label_map(self.prob_neighbor_inter_path)
                stu_pred_input_dim += self.n_cpt
                exer_pred_input_dim += self.n_cpt
            else:
                self.use_prob_neighbor_pretrain = False

        if self.use_adaptive_graph_neighbor:
            # For normal adaptive neighbors, the branch input is an n_cpt-dimensional
            # neighbor embedding. For the evidence-summary version, the branch input
            # is a compact statistical vector, then projected to n_cpt.
            if getattr(self, "use_evidence_summary_edge_importance", False):
                self.adaptive_stu_neighbor_proj = nn.Linear(self.edge_summary_dim, self.n_cpt)
                self.adaptive_exer_neighbor_proj = nn.Linear(self.edge_summary_dim, self.n_cpt)
            else:
                self.adaptive_stu_neighbor_proj = nn.Linear(self.n_cpt, self.n_cpt)
                self.adaptive_exer_neighbor_proj = nn.Linear(self.n_cpt, self.n_cpt)
            stu_pred_input_dim += self.n_cpt
            exer_pred_input_dim += self.n_cpt

        self._log_info(
            "[Ablation Check] "
            f"stage={ABLATION_STAGE}, experiment={self.ablation_experiment}, "
            f"stu_input_dim={stu_pred_input_dim}, "
            f"exer_input_dim={exer_pred_input_dim}, "
            f"idcard_loaded={self.use_stu_idcard and self.use_exer_idcard}, "
            f"idcard_concat={self.use_idcard_embedding_concat}"
        )

        self.prednet_stu = PosLinear(stu_pred_input_dim, self.n_cpt)
        self.prednet_exer = PosLinear(exer_pred_input_dim, self.n_cpt)
        # ===================================================

        # ==============================================================

        self.stu_report_list = self.load_idcard_report(
            file_path=self.stu_idcard_path,
            id_col="stu_id",
            report_col="stu_report",
            num_nodes=self.n_user
        )

        self.exer_report_list = self.load_idcard_report(
            file_path=self.exer_idcard_path,
            id_col="exer_id",
            report_col="exer_report",
            num_nodes=self.n_exer
        )

        self.llm_diag_cache = {}
        configured_llm_cache_path = self._cfg_get(
            "llm_cache_path",
            self._data_path("llm_diag_cache.json")
        )
        if self.llm_diagnosis_mode == "llm_only":
            cache_root, cache_ext = os.path.splitext(configured_llm_cache_path)
            self.llm_cache_path = f"{cache_root}.llm_only{cache_ext or '.json'}"
        else:
            self.llm_cache_path = configured_llm_cache_path
        self.load_llm_diag_cache()
        atexit.register(self.flush_llm_diag_cache)
        # ==============================================================

        if not self.use_structural_reasoning:
            self._log_info(
                "[Structural Reasoning Check] "
                "enabled=False, skip_gnn_build=True, prediction=llm_only"
            )
            return

        '''Verifying the correctness of the diagnosis results'''
        self.prednet_1 = PosLinear(self.n_cpt, self.model_cfg['dnn_units'][0])
        self.drop_1 = nn.Dropout(p=self.model_cfg['dropout_rate'])
        self.prednet_2 = PosLinear(self.model_cfg['dnn_units'][0], self.model_cfg['dnn_units'][1])
        self.drop_2 = nn.Dropout(p=self.model_cfg['dropout_rate'])
        self.prednet_final = PosLinear(self.model_cfg['dnn_units'][1], 1)
        # Semantic GNN Layer
        se_norm_graph_info = self.dtp.get_se_SparseGraph(add_virtual_node_num=1, add_loop=True)
        self.se_norm_graph= se_norm_graph_info['se_norm_graph'].to(self.device)
        self.se_ct_norm_graph = se_norm_graph_info['se_correct_norm_graph'].to(self.device)
        self.se_ict_norm_graph = se_norm_graph_info['se_incorrect_norm_graph'].to(self.device)
        if self.use_adaptive_graph_neighbor:
            # Build adaptive candidates.
            # global: full-graph candidates from all students + all exercises.
            # edge_importance: global same-type candidates initialized by
            #                  Semantic-Diagnostic Edge Importance.
            # local: original 1-hop/2-hop candidates from se_norm_graph.
            if getattr(self, "adaptive_neighbor_build_strategy", "global") == "global":
                self.build_full_graph_adaptive_neighbors()
            elif getattr(self, "adaptive_neighbor_build_strategy", "global") == "edge_importance":
                self.build_edge_importance_global_adaptive_graph_neighbors()
            else:
                self.build_adaptive_graph_neighbors()

            if (
                    self.use_adaptive_graph_neighbor_in_llm
                    or getattr(self, "use_evidence_aware_edge_importance", False)
                    or getattr(self, "use_evidence_summary_edge_importance", False)
            ):
                self.adaptive_neighbor_inter_label = self.load_inter_label_map(self.adaptive_neighbor_inter_path)
        # Semantic-specific Graph Reconstruction
        def get_upper_lower(se_norm_graph):
            ind_row, ind_col = se_norm_graph._indices()
            values = se_norm_graph._values()
            mask_upper = (ind_row <= ind_col)
            ind_upper = torch.stack((ind_row[mask_upper], ind_col[mask_upper]), dim=0)
            valuer_upper = values[mask_upper]
            mask_lower = (ind_row > ind_col)
            ind_lower = torch.stack((ind_row[mask_lower], ind_col[mask_lower]), dim=0)
            valuer_lower = values[mask_lower]
            ct_ind = torch.cat((ind_upper, ind_lower), dim=1)
            ct_value = torch.cat((valuer_upper, valuer_lower), dim=0)
            return ind_upper, ind_lower, ct_ind, ct_value

        self.ct_ind_upper, self.ct_ind_lower, self.ct_ind, self.ct_value = get_upper_lower(self.se_ct_norm_graph)
        self.ict_ind_upper, self.ict_ind_lower, self.ict_ind, self.ict_value = get_upper_lower(self.se_ict_norm_graph)
        '''Graph Encoder'''
        self.ct_encoder_std = nn.Sequential(nn.Linear(self.n_cpt, self.n_cpt), nn.Linear(self.n_cpt, self.n_cpt),
                                            nn.Softplus())
        self.ict_encoder_std = nn.Sequential(nn.Linear(self.n_cpt, self.n_cpt), nn.Linear(self.n_cpt, self.n_cpt),
                                             nn.Softplus())
        '''Graph Decoder'''
        self.ct_decoder = nn.Sequential(nn.Linear(self.n_cpt, self.n_cpt), nn.Linear(self.n_cpt, 1))
        self.ict_decoder = nn.Sequential(nn.Linear(self.n_cpt, self.n_cpt), nn.Linear(self.n_cpt, 1))
        # Semantic-specific Contrastive Learning
        self.tau = self.model_cfg['cl_tau']

    def parse_embedding(self, x):
        if isinstance(x, list):
            return x

        x = str(x).strip()

        try:
            return json.loads(x)
        except:
            return ast.literal_eval(x)

    def load_idcard(self, file_path, id_col, emb_col, num_nodes):
        df = pd.read_csv(file_path, sep=None, engine='python')

        df = df[[id_col, emb_col]].copy()
        first_emb = self.parse_embedding(df[emb_col].iloc[0])
        emb_dim = len(first_emb)

        idcard_tensor = torch.zeros(num_nodes, emb_dim, dtype=torch.float32)

        for _, row in df.iterrows():
            idx = int(row[id_col])

            if idx < 0 or idx >= num_nodes:
                continue

            emb = self.parse_embedding(row[emb_col])
            idcard_tensor[idx] = torch.tensor(emb, dtype=torch.float32)

        return idcard_tensor

    def load_idcard_report(self, file_path, id_col, report_col, num_nodes):
        df = pd.read_csv(file_path, sep=None, engine='python')
        reports = [""] * num_nodes

        for _, row in df.iterrows():
            idx = int(row[id_col])

            if idx < 0 or idx >= num_nodes:
                continue

            reports[idx] = str(row[report_col])

        return reports

    def load_prob_neighbor_pretrain(self, file_path):
        if not file_path or not os.path.exists(file_path):
            self._log_warning(f"[Prob Neighbor] file not found, disabled: {file_path}")
            return False

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                raw = json.load(f)

            stu_neighbors = raw.get("student_neighbors", {})
            exer_neighbors = raw.get("exercise_neighbors", {})
            stu_topk = int(self._cfg_get("prob_neighbor_stu_topk", 8))
            exer_topk = int(self._cfg_get("prob_neighbor_exer_topk", 8))

            stu_idx, stu_weight = self._pack_prob_neighbors(stu_neighbors, self.n_user, self.n_user, stu_topk)
            exer_idx, exer_weight = self._pack_prob_neighbors(exer_neighbors, self.n_exer, self.n_exer, exer_topk)

            self.register_buffer("prob_stu_neighbor_idx", stu_idx)
            self.register_buffer("prob_stu_neighbor_weight", stu_weight)
            self.register_buffer("prob_exer_neighbor_idx", exer_idx)
            self.register_buffer("prob_exer_neighbor_weight", exer_weight)

            self.prob_stu_neighbor_proj = nn.Linear(self.n_cpt, self.n_cpt)
            self.prob_exer_neighbor_proj = nn.Linear(self.n_cpt, self.n_cpt)

            self._log_info(f"[Prob Neighbor] loaded pretrained probabilities from: {file_path}")
            return True
        except Exception as e:
            self._log_warning(f"[Prob Neighbor] load failed, disabled: {e}")
            return False

    def _pack_prob_neighbors(self, neighbor_dict, num_nodes, max_neighbor_id, topk):
        topk = max(1, int(topk))
        idx_tensor = torch.zeros(num_nodes, topk, dtype=torch.long)
        weight_tensor = torch.zeros(num_nodes, topk, dtype=torch.float32)

        for node_id_str, items in neighbor_dict.items():
            try:
                node_id = int(node_id_str)
            except Exception:
                continue
            if node_id < 0 or node_id >= num_nodes or not isinstance(items, list):
                continue

            valid_items = []
            for item in items[:topk]:
                try:
                    neighbor_id = int(item["neighbor_id"])
                    prob = float(item.get("prob", 0.0))
                except Exception:
                    continue
                if 0 <= neighbor_id < max_neighbor_id and prob > 0:
                    valid_items.append((neighbor_id, prob))

            if not valid_items:
                continue

            ids = [x[0] for x in valid_items]
            probs = torch.tensor([x[1] for x in valid_items], dtype=torch.float32)
            probs = probs / probs.sum().clamp_min(1e-8)
            idx_tensor[node_id, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            weight_tensor[node_id, :len(ids)] = probs

        return idx_tensor, weight_tensor

    def build_adaptive_graph_neighbors(self):
        graph = self.se_norm_graph.coalesce().cpu()
        indices = graph.indices()
        values = graph.values()
        total_nodes = self.n_user + self.n_exer
        requested_topk = int(self.adaptive_neighbor_topk)
        use_all_reachable = requested_topk <= 0
        hop_decay = float(self.adaptive_neighbor_twohop_decay)
        max_hops = max(1, int(getattr(self, "adaptive_neighbor_max_hops", 2)))

        adj = [[] for _ in range(total_nodes)]
        for row, col, value in zip(indices[0].tolist(), indices[1].tolist(), values.tolist()):
            row, col = int(row), int(col)
            if row == col:
                continue
            if 0 <= row < total_nodes and 0 <= col < total_nodes:
                adj[row].append((col, float(value)))

        def collect(anchor):
            scores = {}
            frontier = {anchor: 1.0}
            for hop in range(1, max_hops + 1):
                next_frontier = {}
                decay = hop_decay ** max(0, hop - 1)
                for src, path_score in frontier.items():
                    for nbr, weight in adj[src]:
                        if nbr == anchor:
                            continue
                        new_score = path_score * weight
                        scores[nbr] = scores.get(nbr, 0.0) + decay * new_score
                        next_frontier[nbr] = next_frontier.get(nbr, 0.0) + new_score
                frontier = next_frontier
                if not frontier:
                    break
            if not scores:
                scores[anchor] = 1.0
            ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            if not use_all_reachable:
                ranked = ranked[:max(1, requested_topk)]
            return ranked

        stu_ranked = [collect(s_id) for s_id in range(self.n_user)]
        exer_ranked = [collect(self.n_user + e_id) for e_id in range(self.n_exer)]
        if use_all_reachable:
            topk = max(len(items) for items in stu_ranked + exer_ranked)
        else:
            topk = max(1, requested_topk)

        def pack(ranked, anchor):
            ranked = list(ranked)
            while len(ranked) < topk:
                ranked.append((anchor, 1e-8))
            ids = [node_id for node_id, _ in ranked]
            vals = torch.tensor([max(score, 1e-8) for _, score in ranked], dtype=torch.float32)
            probs = vals / vals.sum().clamp_min(1e-8)
            logits = torch.log(probs.clamp_min(1e-8))
            mask = torch.tensor([score > 1e-7 for _, score in ranked], dtype=torch.bool)
            return ids, logits, mask

        stu_idx = torch.zeros(self.n_user, topk, dtype=torch.long)
        stu_logits = torch.zeros(self.n_user, topk, dtype=torch.float32)
        stu_mask = torch.zeros(self.n_user, topk, dtype=torch.bool)
        for s_id, ranked in enumerate(stu_ranked):
            ids, logits, mask = pack(ranked, s_id)
            stu_idx[s_id] = torch.tensor(ids, dtype=torch.long)
            stu_logits[s_id] = logits
            stu_mask[s_id] = mask

        exer_idx = torch.zeros(self.n_exer, topk, dtype=torch.long)
        exer_logits = torch.zeros(self.n_exer, topk, dtype=torch.float32)
        exer_mask = torch.zeros(self.n_exer, topk, dtype=torch.bool)
        for e_id, ranked in enumerate(exer_ranked):
            ids, logits, mask = pack(ranked, self.n_user + e_id)
            exer_idx[e_id] = torch.tensor(ids, dtype=torch.long)
            exer_logits[e_id] = logits
            exer_mask[e_id] = mask

        self.register_buffer("adaptive_stu_neighbor_idx", stu_idx)
        self.register_buffer("adaptive_stu_neighbor_mask", stu_mask)
        self.register_buffer("adaptive_exer_neighbor_idx", exer_idx)
        self.register_buffer("adaptive_exer_neighbor_mask", exer_mask)
        self.adaptive_stu_neighbor_logits = nn.Parameter(stu_logits)
        self.adaptive_exer_neighbor_logits = nn.Parameter(exer_logits)
        topk_msg = "all_reachable" if use_all_reachable else str(topk)
        self._log_info(f"[Adaptive Graph Neighbor] built from se_norm_graph with topk={topk_msg}, packed_width={topk}, max_hops={max_hops}.")

    def load_inter_label_map(self, file_path):
        label_map = {}
        if not file_path or not os.path.exists(file_path):
            self._log_warning(f"[Prob Neighbor] interaction evidence file not found: {file_path}")
            return label_map

        try:
            df = pd.read_csv(file_path)
            df = df.rename(columns={
                "stu_id:token": "stu_id",
                "exer_id:token": "exer_id",
                "label:float": "label"
            })
            for _, row in df.iterrows():
                try:
                    label_map[(int(row["stu_id"]), int(row["exer_id"]))] = float(row["label"])
                except Exception:
                    continue
            self._log_info(f"[Prob Neighbor] loaded {len(label_map)} interaction labels for LLM evidence.")
        except Exception as e:
            self._log_warning(f"[Prob Neighbor] failed to load interaction evidence: {e}")
        return label_map

    def _format_label_for_llm(self, value):
        if value is None:
            return "unknown"
        return "correct" if float(value) >= 0.5 else "incorrect"

    def _short_text(self, text, max_len=260):
        text = str(text).replace("\n", " ").strip()
        if len(text) <= max_len:
            return text
        return text[:max_len] + "..."

    def build_prob_neighbor_evidence_for_llm(self, stu_id, exer_id):
        if not (
                getattr(self, "use_prob_neighbor_pretrain", False)
                and getattr(self, "use_prob_neighbor_in_llm", False)
        ):
            return ""

        if not hasattr(self, "prob_stu_neighbor_idx") or not hasattr(self, "prob_exer_neighbor_idx"):
            return ""

        topk = max(1, int(getattr(self, "prob_neighbor_llm_topk", 5)))
        evidence_lines = []
        label_map = getattr(self, "prob_neighbor_inter_label", {})

        evidence_lines.append("## Probabilistic neighbor evidence")
        evidence_lines.append(
            "These neighbors come from pretrained student-student and exercise-exercise probabilities, "
            "and can be used as evidence for long-tail interaction completion."
        )

        evidence_lines.append("### Similar student evidence")
        stu_items = []
        stu_idx = self.prob_stu_neighbor_idx[stu_id].detach().cpu().tolist()
        stu_weight = self.prob_stu_neighbor_weight[stu_id].detach().cpu().tolist()
        for n_id, weight in zip(stu_idx, stu_weight):
            if len(stu_items) >= topk:
                break
            if weight <= 0:
                continue
            n_id = int(n_id)
            answer = self._format_label_for_llm(label_map.get((n_id, exer_id)))
            report = self._short_text(self.stu_report_list[n_id] if 0 <= n_id < len(self.stu_report_list) else "")
            stu_items.append(
                f"- student={n_id}, edge_prob={float(weight):.4f}, "
                f"history_on_target_exercise_{exer_id}={answer}, student_summary={report}"
            )
        evidence_lines.extend(stu_items if stu_items else ["- no available similar-student evidence"])

        evidence_lines.append("### Similar exercise evidence")
        exer_items = []
        exer_idx = self.prob_exer_neighbor_idx[exer_id].detach().cpu().tolist()
        exer_weight = self.prob_exer_neighbor_weight[exer_id].detach().cpu().tolist()
        for n_id, weight in zip(exer_idx, exer_weight):
            if len(exer_items) >= topk:
                break
            if weight <= 0:
                continue
            n_id = int(n_id)
            answer = self._format_label_for_llm(label_map.get((stu_id, n_id)))
            report = self._short_text(self.exer_report_list[n_id] if 0 <= n_id < len(self.exer_report_list) else "")
            exer_items.append(
                f"- exercise={n_id}, edge_prob={float(weight):.4f}, "
                f"target_student_{stu_id}_history_on_this_exercise={answer}, exercise_summary={report}"
            )
        evidence_lines.extend(exer_items if exer_items else ["- no available similar-exercise evidence"])

        return "\n".join(evidence_lines)

    def build_adaptive_graph_neighbor_evidence_for_llm(self, stu_id, exer_id):
        if not (
                getattr(self, "use_adaptive_graph_neighbor", False)
                and getattr(self, "use_adaptive_graph_neighbor_in_llm", False)
        ):
            return ""

        if not hasattr(self, "adaptive_stu_neighbor_idx") or not hasattr(self, "adaptive_exer_neighbor_idx"):
            return ""

        topk = max(1, int(getattr(self, "adaptive_graph_neighbor_llm_topk", 5)))
        label_map = getattr(self, "adaptive_neighbor_inter_label", {})
        evidence_lines = []
        evidence_lines.append("## Adaptive heterogeneous graph neighbor ID-card evidence")
        evidence_lines.append(
            "These nodes are selected from the 1-hop/2-hop candidate set of se_norm_graph. "
            "Their edge probabilities are updated by the main diagnosis task. "
            "The student_summary and exercise_summary fields come from ID-card reports."
        )

        def describe_global_node(global_id, edge_weight):
            global_id = int(global_id)
            if global_id < self.n_user:
                answer = self._format_label_for_llm(label_map.get((global_id, exer_id)))
                report = self._short_text(self.stu_report_list[global_id] if 0 <= global_id < len(self.stu_report_list) else "")
                return (
                    f"student={global_id}, edge_weight={edge_weight:.4f}, "
                    f"history_on_target_exercise_{exer_id}={answer}, student_summary={report}"
                )
            local_exer_id = global_id - self.n_user
            answer = self._format_label_for_llm(label_map.get((stu_id, local_exer_id)))
            report = self._short_text(self.exer_report_list[local_exer_id] if 0 <= local_exer_id < len(self.exer_report_list) else "")
            return (
                f"exercise={local_exer_id}, edge_weight={edge_weight:.4f}, "
                f"target_student_{stu_id}_history_on_this_exercise={answer}, exercise_summary={report}"
            )

        evidence_lines.append("### Neighbors retrieved from the target student anchor")
        stu_logits = self.adaptive_stu_neighbor_logits[stu_id].detach().cpu()
        stu_mask = self.adaptive_stu_neighbor_mask[stu_id].detach().cpu()
        stu_idx = self.adaptive_stu_neighbor_idx[stu_id].detach().cpu()
        stu_weight = torch.softmax(stu_logits.masked_fill(~stu_mask, -1e9), dim=0)
        stu_values, stu_pos = torch.topk(stu_weight, k=min(topk, stu_weight.numel()))
        stu_items = []
        for value, pos in zip(stu_values.tolist(), stu_pos.tolist()):
            if value <= 0:
                continue
            stu_items.append("- " + describe_global_node(int(stu_idx[pos]), float(value)))
        evidence_lines.extend(stu_items if stu_items else ["- no available student-anchor neighbor evidence"])

        evidence_lines.append("### Neighbors retrieved from the target exercise anchor")
        exer_logits = self.adaptive_exer_neighbor_logits[exer_id].detach().cpu()
        exer_mask = self.adaptive_exer_neighbor_mask[exer_id].detach().cpu()
        exer_idx = self.adaptive_exer_neighbor_idx[exer_id].detach().cpu()
        exer_weight = torch.softmax(exer_logits.masked_fill(~exer_mask, -1e9), dim=0)
        exer_values, exer_pos = torch.topk(exer_weight, k=min(topk, exer_weight.numel()))
        exer_items = []
        for value, pos in zip(exer_values.tolist(), exer_pos.tolist()):
            if value <= 0:
                continue
            exer_items.append("- " + describe_global_node(int(exer_idx[pos]), float(value)))
        evidence_lines.extend(exer_items if exer_items else ["- no available exercise-anchor neighbor evidence"])

        return "\n".join(evidence_lines)

    def _llm_cache_key(self, stu_id, exer_id):
        return int(stu_id), int(exer_id), "train_llm"

    def _llm_cache_namespace(self):
        if getattr(self, "llm_diagnosis_mode", "") == "llm_only":
            return "llm_only"
        return "train_llm"

    def _llm_cache_key_with_prompt(self, stu_id, exer_id, prompt):
        cache_namespace = self._llm_cache_namespace()
        if str(getattr(self, "llm_cache_key_mode", "pair")) == "pair":
            return int(stu_id), int(exer_id), f"{cache_namespace}_pair"
        prompt_hash = hashlib.md5(prompt.encode("utf-8")).hexdigest()[:16]
        return int(stu_id), int(exer_id), f"{cache_namespace}_{prompt_hash}"

    def _llm_base_cache_key(self, stu_id, exer_id):
        if str(getattr(self, "llm_cache_key_mode", "pair")) == "pair":
            cache_namespace = self._llm_cache_namespace()
            return int(stu_id), int(exer_id), f"{cache_namespace}_pair"
        return None

    def _llm_cache_lookup_keys(self, stu_id, exer_id):
        keys = []
        base_key = self._llm_base_cache_key(stu_id, exer_id)
        if base_key is not None:
            keys.append(base_key)
        if self._llm_cache_namespace() != "train_llm":
            # Never reuse legacy pair caches generated by another experiment.
            return keys
        keys.append((int(stu_id), int(exer_id)))
        return keys

    def _legacy_llm_cache_key(self, stu_id, exer_id):
        if getattr(self, "use_adaptive_graph_neighbor", False) and getattr(self, "use_adaptive_graph_neighbor_in_llm", False):
            return int(stu_id), int(exer_id), "agn_idcard_v1"
        if getattr(self, "use_prob_neighbor_pretrain", False) and getattr(self, "use_prob_neighbor_in_llm", False):
            return int(stu_id), int(exer_id), "pn"
        return int(stu_id), int(exer_id)

    def _llm_cache_key_to_str(self, key):
        if len(key) == 2:
            return f"{int(key[0])}_{int(key[1])}"
        return f"{int(key[0])}_{int(key[1])}_{key[2]}"

    def load_llm_diag_cache(self):
        self.llm_diag_cache = {}

        if not hasattr(self, "llm_cache_path") or not os.path.exists(self.llm_cache_path):
            self._log_info(f"[LLM Cache] cache file not found, starting with an empty cache: {getattr(self, 'llm_cache_path', '')}")
            return

        try:
            with open(self.llm_cache_path, "r", encoding="utf-8") as f:
                raw_cache = json.load(f)

            for key, value in raw_cache.items():
                try:
                    key_parts = key.split("_")
                    stu_id_str, exer_id_str = key_parts[0], key_parts[1]
                    suffix = "_".join(key_parts[2:])
                    prob = float(value.get("prob", 0.5))
                    conf = float(value.get("conf", 0.0))
                    prob = max(0.0, min(1.0, prob))
                    conf = max(0.0, min(1.0, conf))
                    if suffix:
                        self.llm_diag_cache[(int(stu_id_str), int(exer_id_str), suffix)] = (prob, conf)
                    else:
                        self.llm_diag_cache[(int(stu_id_str), int(exer_id_str))] = (prob, conf)
                except Exception:
                    continue

            self._log_info(f"[LLM Cache] loaded {len(self.llm_diag_cache)} cached items from: {self.llm_cache_path}")
        except Exception as e:
            self._log_warning(f"[LLM Cache] load failed: {e}")
            self.llm_diag_cache = {}

    def save_llm_diag_cache(self):
        if not hasattr(self, "llm_cache_path"):
            return False

        try:
            save_dir = os.path.dirname(self.llm_cache_path)
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)

            raw_cache = {}
            for key, value in self.llm_diag_cache.items():
                prob, conf = value
                raw_cache[self._llm_cache_key_to_str(key)] = {
                    "prob": float(prob),
                    "conf": float(conf)
                }

            with open(self.llm_cache_path, "w", encoding="utf-8") as f:
                json.dump(raw_cache, f, ensure_ascii=False, indent=2)

            self._log_info(f"[LLM Cache] saved {len(raw_cache)} cached items to: {self.llm_cache_path}")
            return True
        except Exception as e:
            self._log_warning(f"[LLM Cache] save failed: {e}")
            return False

    def maybe_save_llm_diag_cache(self, force=False):
        if not force and int(getattr(self, "llm_pending_cache_writes", 0)) < int(getattr(self, "llm_save_every", 5000)):
            return
        if self.save_llm_diag_cache():
            with self.llm_lock:
                self.llm_pending_cache_writes = 0
                self.llm_dirty_cache = False

    def flush_llm_diag_cache(self):
        if getattr(self, "llm_dirty_cache", False):
            self.maybe_save_llm_diag_cache(force=True)

    def _build_llm_prompt_and_key(self, stu_id, exer_id):
        stu_id_int = int(stu_id.item()) if torch.is_tensor(stu_id) else int(stu_id)
        exer_id_int = int(exer_id.item()) if torch.is_tensor(exer_id) else int(exer_id)

        stu_report = self.stu_report_list[stu_id_int]
        exer_report = self.exer_report_list[exer_id_int]
        neighbor_evidence_parts = [
            self.build_prob_neighbor_evidence_for_llm(stu_id_int, exer_id_int),
            self.build_adaptive_graph_neighbor_evidence_for_llm(stu_id_int, exer_id_int)
        ]
        neighbor_evidence = "\n\n".join([part for part in neighbor_evidence_parts if part])

        prompt = f"""
You are an educational cognitive diagnosis expert.

Task:
Estimate whether the target student will answer the target exercise correctly.
Use the student profile, exercise profile, and neighbor evidence below.
Do not repeat the input profiles. Do not output examples. Do not output markdown.

Target student id: {stu_id_int}
Target exercise id: {exer_id_int}

Student profile:
{stu_report}

Exercise profile:
{exer_report}

Neighbor evidence:
{neighbor_evidence if neighbor_evidence else "No neighbor evidence is available."}

Decision rules:
- correct_probability must be a real number between 0.0 and 1.0.
- Use fine-grained probabilities instead of only fixed buckets such as 0.05, 0.15, or 0.75.
- Avoid exactly 0.50 unless the evidence is truly balanced or insufficient.
- confidence must be between 0 and 1.
- Choose a low probability if the evidence suggests the student is unlikely to answer correctly.
- Choose a high probability if the evidence suggests the student is likely to answer correctly.
- If neighbor evidence conflicts with profiles, lower confidence.

Output exactly one JSON object with these three keys:
{{
  "correct_probability": 0.75,
  "confidence": 0.8,
  "reason": "short evidence-based explanation"
}}
"""

        cache_key = self._llm_cache_key_with_prompt(stu_id_int, exer_id_int, prompt)
        return stu_id_int, exer_id_int, prompt, cache_key

    def _parse_llm_diagnosis_response(self, content, stu_id_int, exer_id_int):
        if content is None:
            self._inc_llm_stat("llm_error_count")
            self._log_warning(f"[LLM Empty] stu_id={stu_id_int}, exer_id={exer_id_int}")
            return 0.5, 0.0

        content = content.strip()

        content = content.replace("```json", "").replace("```", "").strip()
        json_candidates = re.findall(r'\{[^{}]*\}', content, re.DOTALL)
        result = None
        for candidate in reversed(json_candidates):
            try:
                parsed = json.loads(candidate)
            except Exception:
                continue
            if "correct_probability" in parsed:
                result = parsed
                break

        if result is None:
            self._inc_llm_stat("llm_error_count")
            self._log_warning(
                "[LLM Parse Error] "
                f"stu_id={stu_id_int}, exer_id={exer_id_int}, "
                f"response_len={len(content)}, no correct_probability JSON found."
            )
            return 0.5, 0.0

        prob = float(result.get("correct_probability", 0.5))
        conf = float(result.get("confidence", 0.5))
        prob = max(0.0, min(1.0, prob))
        conf = max(0.0, min(1.0, conf))
        return prob, conf

    def _online_llm_diagnosis(self, stu_id_int, exer_id_int, prompt, cache_key, save_cache=True):
        client = self._next_llm_client()
        if client is None:
            self._inc_llm_stat("llm_fallback_count")
            self._report_llm_stats()
            raise RuntimeError("LLM diagnosis requested but zhipu_client is not initialized.")

        try:
            self._inc_llm_stat("llm_online_call_count")
            self._report_llm_stats()
            response = client.chat.completions.create(
                model="glm-4-flash",
                messages=[
                    {
                        "role": "system",
                        "content": "You are an educational cognitive diagnosis expert. Output pure JSON only, without markdown."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.1
            )

            content = response.choices[0].message.content
            prob, conf = self._parse_llm_diagnosis_response(content, stu_id_int, exer_id_int)
            with self.llm_lock:
                self.llm_diag_cache[cache_key] = (prob, conf)
                self.llm_pending_cache_writes += 1
                self.llm_dirty_cache = True
            if save_cache:
                self.maybe_save_llm_diag_cache(force=False)
            return prob, conf

        except Exception as e:
            self._inc_llm_stat("llm_error_count")
            self._log_error(f"[LLM Error] stu_id={stu_id_int}, exer_id={exer_id_int}, error={e}")
            return 0.5, 0.0

    def call_llm_diagnosis(self, stu_id, exer_id):
        if not getattr(self, "use_llm_diagnosis", False):
            return 0.5, 0.0

        stu_id_int = int(stu_id.item()) if torch.is_tensor(stu_id) else int(stu_id)
        exer_id_int = int(exer_id.item()) if torch.is_tensor(exer_id) else int(exer_id)
        for lookup_key in self._llm_cache_lookup_keys(stu_id_int, exer_id_int):
            with self.llm_lock:
                cached = self.llm_diag_cache.get(lookup_key)
            if cached is not None:
                self._inc_llm_stat("llm_cache_hit_count")
                self._report_llm_stats()
                return cached

        stu_id_int, exer_id_int, prompt, cache_key = self._build_llm_prompt_and_key(stu_id_int, exer_id_int)
        with self.llm_lock:
            cached = self.llm_diag_cache.get(cache_key)
        if cached is not None:
            self._inc_llm_stat("llm_cache_hit_count")
            self._report_llm_stats()
            return cached

        return self._online_llm_diagnosis(stu_id_int, exer_id_int, prompt, cache_key, save_cache=True)

    def call_llm_diagnosis_batch(self, stu_id_list, exer_id_list):
        """
        Batch LLM diagnosis with cache-first lookup and multi-key parallel API
        calls for cache misses.
        """
        results = [None] * len(stu_id_list)
        misses = []

        for i, (s_id, e_id) in enumerate(zip(stu_id_list, exer_id_list)):
            stu_id_int = int(s_id.item()) if torch.is_tensor(s_id) else int(s_id)
            exer_id_int = int(e_id.item()) if torch.is_tensor(e_id) else int(e_id)
            hit = False
            for lookup_key in self._llm_cache_lookup_keys(stu_id_int, exer_id_int):
                with self.llm_lock:
                    cached = self.llm_diag_cache.get(lookup_key)
                if cached is not None:
                    self._inc_llm_stat("llm_cache_hit_count")
                    results[i] = cached
                    hit = True
                    break
            if hit:
                continue

            stu_id_int, exer_id_int, prompt, cache_key = self._build_llm_prompt_and_key(stu_id_int, exer_id_int)
            with self.llm_lock:
                cached = self.llm_diag_cache.get(cache_key)
            if cached is not None:
                self._inc_llm_stat("llm_cache_hit_count")
                results[i] = cached
            else:
                misses.append((i, stu_id_int, exer_id_int, prompt, cache_key))

        if misses:
            workers = max(1, min(int(getattr(self, "llm_max_workers", 1)), len(misses)))
            batch_start_time = time.time()
            if workers == 1:
                for i, stu_id_int, exer_id_int, prompt, cache_key in misses:
                    results[i] = self._online_llm_diagnosis(
                        stu_id_int, exer_id_int, prompt, cache_key, save_cache=False
                    )
            else:
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    future_to_index = {
                        executor.submit(
                            self._online_llm_diagnosis,
                            stu_id_int,
                            exer_id_int,
                            prompt,
                            cache_key,
                            False
                        ): i
                        for i, stu_id_int, exer_id_int, prompt, cache_key in misses
                    }
                    for future in as_completed(future_to_index):
                        i = future_to_index[future]
                        try:
                            results[i] = future.result()
                        except Exception as e:
                            self._inc_llm_stat("llm_error_count")
                            self._log_error(f"[LLM Batch Error] index={i}, error={e}")
                            results[i] = (0.5, 0.0)
            elapsed = max(time.time() - batch_start_time, 1e-8)
            self._log_info(
                "[LLM Batch] "
                f"misses={len(misses)}, workers={workers}, "
                f"seconds={elapsed:.2f}, qps={len(misses) / elapsed:.2f}"
            )
            self.maybe_save_llm_diag_cache(force=False)

        self._report_llm_stats(force=False)
        return results

    def apply_llm_diagnosis(self, stu_id, exer_id, traditional_output):
        """
        Fuse EASE prediction with LLM cognitive diagnosis during both training
        and prediction.

        LLM output is non-differentiable, so gradients do not update the LLM.
        However, the fused probability is used for BCE / ranking / REINFORCE
        reward, and gradients still flow through the EASE branch via
        ``traditional_output``.
        """
        if not self.use_llm_diagnosis or self.llm_diagnosis_mode == "traditional":
            if not getattr(self, "_ablation_llm_check_logged", False):
                self._log_info(
                    "[LLM Fusion Check] "
                    f"stage={ABLATION_STAGE}, enabled=False, "
                    "prediction=traditional_only"
                )
                self._ablation_llm_check_logged = True
            return traditional_output

        stu_id_list = stu_id.detach().cpu().view(-1)
        exer_id_list = exer_id.detach().cpu().view(-1)
        llm_results = self.call_llm_diagnosis_batch(stu_id_list, exer_id_list)
        llm_probs = [prob for prob, _ in llm_results]
        llm_confs = [conf for _, conf in llm_results]

        llm_probs = torch.tensor(
            llm_probs,
            dtype=traditional_output.dtype,
            device=traditional_output.device
        ).view_as(traditional_output)
        llm_confs = torch.tensor(
            llm_confs,
            dtype=traditional_output.dtype,
            device=traditional_output.device
        ).view_as(traditional_output)

        if self.llm_diagnosis_mode == "llm_only":
            if not getattr(self, "_ablation_llm_check_logged", False):
                self._log_info(
                    "[LLM Fusion Check] "
                    f"stage={ABLATION_STAGE}, enabled=True, "
                    "mode=llm_only, structural_prediction_used=False"
                )
                self._ablation_llm_check_logged = True
            return llm_probs

        if self.llm_diagnosis_mode == "hybrid":
            llm_sharpness = torch.abs(llm_probs - 0.5) * 2.0
            alpha = self.llm_weight * llm_confs * llm_sharpness
            fused_output = (1 - alpha) * traditional_output + alpha * llm_probs

            if not getattr(self, "_ablation_llm_check_logged", False):
                alpha_mean = float(alpha.detach().mean().item())
                alpha_max = float(alpha.detach().max().item())
                delta_mean = float(
                    (fused_output.detach() - traditional_output.detach()).abs().mean().item()
                )
                self._log_info(
                    "[LLM Fusion Check] "
                    f"stage={ABLATION_STAGE}, enabled=True, "
                    f"llm_weight={self.llm_weight:.4f}, "
                    f"alpha_mean={alpha_mean:.8f}, alpha_max={alpha_max:.8f}, "
                    f"prediction_delta_mean={delta_mean:.8f}"
                )
                if alpha_max <= 1e-8 or delta_mean <= 1e-8:
                    self._log_warning(
                        "[LLM Fusion Check] LLM produced no effective prediction change "
                        "in this batch. Check API errors and cached confidence/probability "
                        "values; otherwise full and wo_llm_diagnosis can be identical."
                    )
                self._ablation_llm_check_logged = True

            return fused_output

        return traditional_output

    # def concat_idcard_after_gnn(self, stu_gnn_emb, exer_gnn_emb, stu_id, exer_id):
    #     stu_input = stu_gnn_emb
    #     exer_input = exer_gnn_emb
    #
    #     if self.use_stu_idcard:
    #         stu_card = self.stu_idcard_buffer[stu_id].to(stu_gnn_emb.device)
    #         stu_card = self.stu_idcard_proj(stu_card)
    #         stu_input = torch.cat([stu_gnn_emb, stu_card], dim=-1)
    #
    #     if self.use_exer_idcard:
    #         exer_card = self.exer_idcard_buffer[exer_id].to(exer_gnn_emb.device)
    #         exer_card = self.exer_idcard_proj(exer_card)
    #         exer_input = torch.cat([exer_gnn_emb, exer_card], dim=-1)
    #
    #     return stu_input, exer_input

    def concat_idcard_after_gnn(self, stu_gnn_emb, exer_gnn_emb, stu_id, exer_id):
        stu_parts = [stu_gnn_emb]
        exer_parts = [exer_gnn_emb]

        # =========================
        # Current-student semantic ID card.
        # =========================
        if self.use_stu_idcard and self.use_idcard_embedding_concat:
            stu_card = self.stu_idcard_buffer[stu_id].to(stu_gnn_emb.device)
            stu_card = self.stu_idcard_proj(stu_card)
            stu_parts.append(stu_card)

        # Similar-student ID-card augmentation is removed in this ablation.

        # =========================
        # Pretrained probabilistic student neighbors.
        # =========================
        if self.use_prob_neighbor_pretrain:
            prob_stu_neighbor = self.aggregate_prob_neighbors(
                all_emb=stu_gnn_emb.new_zeros(self.n_user, stu_gnn_emb.size(-1)),
                batch_emb_source=None,
                node_ids=stu_id,
                neighbor_idx=self.prob_stu_neighbor_idx,
                neighbor_weight=self.prob_stu_neighbor_weight,
                full_emb_override=getattr(self, "_current_stu_abit_all", None),
            )
            prob_stu_neighbor = self.prob_stu_neighbor_proj(prob_stu_neighbor)
            stu_parts.append(prob_stu_neighbor)

        # =========================
        # In-model adaptive heterogeneous graph neighbors.
        # =========================
        if self.use_adaptive_graph_neighbor:
            if getattr(self, "use_evidence_summary_edge_importance", False):
                # Pair-conditioned evidence summary:
                # return compact statistics instead of a noisy neighbor embedding.
                adaptive_stu_neighbor = self.aggregate_evidence_summary_features(
                    anchor_ids=stu_id,
                    context_ids=exer_id,
                    side="student",
                    neighbor_idx=self.adaptive_stu_neighbor_idx,
                    neighbor_logits=self.adaptive_stu_neighbor_logits,
                    neighbor_mask=self.adaptive_stu_neighbor_mask,
                    device=stu_gnn_emb.device,
                )
            elif getattr(self, "use_evidence_aware_edge_importance", False):
                # Pair-conditioned student evidence:
                # when predicting (stu_id, exer_id), only similar students who
                # have answered the target exercise are considered useful.
                adaptive_stu_neighbor = self.aggregate_evidence_aware_adaptive_neighbors(
                    anchor_ids=stu_id,
                    context_ids=exer_id,
                    side="student",
                    neighbor_idx=self.adaptive_stu_neighbor_idx,
                    neighbor_logits=self.adaptive_stu_neighbor_logits,
                    neighbor_mask=self.adaptive_stu_neighbor_mask,
                    device=stu_gnn_emb.device,
                )
            else:
                adaptive_stu_neighbor = self.aggregate_adaptive_graph_neighbors(
                    node_ids=stu_id,
                    neighbor_idx=self.adaptive_stu_neighbor_idx,
                    neighbor_logits=self.adaptive_stu_neighbor_logits,
                    neighbor_mask=self.adaptive_stu_neighbor_mask,
                    device=stu_gnn_emb.device,
                )
            adaptive_stu_neighbor = self.adaptive_stu_neighbor_proj(adaptive_stu_neighbor)
            stu_parts.append(adaptive_stu_neighbor)

        # =========================
        # Exercise semantic ID card.
        # =========================
        if self.use_exer_idcard and self.use_idcard_embedding_concat:
            exer_card = self.exer_idcard_buffer[exer_id].to(exer_gnn_emb.device)
            exer_card = self.exer_idcard_proj(exer_card)
            exer_parts.append(exer_card)

        # =========================
        # Pretrained probabilistic exercise neighbors.
        # =========================
        if self.use_prob_neighbor_pretrain:
            prob_exer_neighbor = self.aggregate_prob_neighbors(
                all_emb=exer_gnn_emb.new_zeros(self.n_exer, exer_gnn_emb.size(-1)),
                batch_emb_source=None,
                node_ids=exer_id,
                neighbor_idx=self.prob_exer_neighbor_idx,
                neighbor_weight=self.prob_exer_neighbor_weight,
                full_emb_override=getattr(self, "_current_exer_diff_all", None),
            )
            prob_exer_neighbor = self.prob_exer_neighbor_proj(prob_exer_neighbor)
            exer_parts.append(prob_exer_neighbor)

        if self.use_adaptive_graph_neighbor:
            if getattr(self, "use_evidence_summary_edge_importance", False):
                # Pair-conditioned evidence summary for similar exercises.
                adaptive_exer_neighbor = self.aggregate_evidence_summary_features(
                    anchor_ids=exer_id,
                    context_ids=stu_id,
                    side="exercise",
                    neighbor_idx=self.adaptive_exer_neighbor_idx,
                    neighbor_logits=self.adaptive_exer_neighbor_logits,
                    neighbor_mask=self.adaptive_exer_neighbor_mask,
                    device=exer_gnn_emb.device,
                )
            elif getattr(self, "use_evidence_aware_edge_importance", False):
                # Pair-conditioned exercise evidence:
                # when predicting (stu_id, exer_id), only similar exercises
                # that the target student has answered are considered useful.
                adaptive_exer_neighbor = self.aggregate_evidence_aware_adaptive_neighbors(
                    anchor_ids=exer_id,
                    context_ids=stu_id,
                    side="exercise",
                    neighbor_idx=self.adaptive_exer_neighbor_idx,
                    neighbor_logits=self.adaptive_exer_neighbor_logits,
                    neighbor_mask=self.adaptive_exer_neighbor_mask,
                    device=exer_gnn_emb.device,
                )
            else:
                adaptive_exer_neighbor = self.aggregate_adaptive_graph_neighbors(
                    node_ids=exer_id,
                    neighbor_idx=self.adaptive_exer_neighbor_idx,
                    neighbor_logits=self.adaptive_exer_neighbor_logits,
                    neighbor_mask=self.adaptive_exer_neighbor_mask,
                    device=exer_gnn_emb.device,
                )
            adaptive_exer_neighbor = self.adaptive_exer_neighbor_proj(adaptive_exer_neighbor)
            exer_parts.append(adaptive_exer_neighbor)

        stu_input = torch.cat(stu_parts, dim=-1)
        exer_input = torch.cat(exer_parts, dim=-1)

        return stu_input, exer_input

    def aggregate_prob_neighbors(self, all_emb, batch_emb_source, node_ids, neighbor_idx, neighbor_weight, full_emb_override=None):
        full_emb = full_emb_override if full_emb_override is not None else all_emb
        full_emb = full_emb.to(all_emb.device)
        idx = neighbor_idx[node_ids].to(all_emb.device)
        weight = neighbor_weight[node_ids].to(all_emb.device)
        neighbor_emb = full_emb[idx]
        denom = weight.sum(dim=1, keepdim=True).clamp_min(1e-8)
        return (neighbor_emb * (weight / denom).unsqueeze(-1)).sum(dim=1)

    def aggregate_evidence_summary_features(
        self,
        anchor_ids,
        context_ids,
        side,
        neighbor_idx,
        neighbor_logits,
        neighbor_mask,
        device,
    ):
        """
        Pair-conditioned evidence summary for cognitive diagnosis.

        This is more conservative than aggregate_evidence_aware_adaptive_neighbors():
        - The previous evidence-aware version still aggregates high-dimensional
          neighbor embeddings, which may introduce noise.
        - This version only extracts four stable statistics from historical
          interaction labels of the retrieved candidates.

        side="student":
            Predicting (student s, exercise e).
            Candidates are similar students s'. We check whether each s' has
            answered target exercise e in the training interactions.

        side="exercise":
            Predicting (student s, exercise e).
            Candidates are similar exercises e'. We check whether target student
            s has answered each e' in the training interactions.

        Returned feature per sample has 4 dimensions:
            [correct_rate, wrong_rate, evidence_coverage, signed_score]
        where:
            correct_rate      = weighted correct evidence / total evidence
            wrong_rate        = weighted wrong evidence / total evidence
            evidence_coverage = number of evidence candidates / topk
            signed_score      = correct_rate - wrong_rate

        These compact statistics are then projected to n_cpt by
        adaptive_stu_neighbor_proj / adaptive_exer_neighbor_proj.
        """
        label_map = getattr(self, "adaptive_neighbor_inter_label", {})

        anchor_ids = anchor_ids.detach().view(-1).long()
        context_ids = context_ids.detach().view(-1).long()

        idx = neighbor_idx[anchor_ids].to(device)          # [B, K]
        logits = neighbor_logits[anchor_ids].to(device)   # [B, K]
        mask = neighbor_mask[anchor_ids].to(device)       # [B, K]
        logits = logits.masked_fill(~mask, -1e9)
        prob = torch.softmax(logits, dim=1)               # [B, K]

        batch_size, topk = idx.size()
        summary = torch.zeros(batch_size, self.edge_summary_dim, dtype=prob.dtype, device=device)
        evidence_valid = torch.zeros(batch_size, topk, dtype=torch.bool, device=device)
        evidence_label = torch.zeros(batch_size, topk, dtype=prob.dtype, device=device)

        total_valid_count = 0

        for b in range(batch_size):
            if side == "student":
                target_stu = int(anchor_ids[b].item())
                target_exer = int(context_ids[b].item())
            elif side == "exercise":
                target_stu = int(context_ids[b].item())
                target_exer = int(anchor_ids[b].item())
            else:
                raise ValueError(f"Unknown evidence side: {side}")

            context = int(context_ids[b].item())
            correct_mass = 0.0
            wrong_mass = 0.0
            valid_count = 0

            for k in range(topk):
                global_nid = int(idx[b, k].item())
                weight = float(prob[b, k].detach().item())

                if global_nid < self.n_user:
                    # Candidate is a student node. Evidence exists if this
                    # candidate student has answered the target exercise.
                    cand_stu = global_nid
                    label = label_map.get((cand_stu, target_exer), None)
                else:
                    # Candidate is an exercise node. Evidence exists if the
                    # target student has answered this candidate exercise.
                    cand_exer = global_nid - self.n_user
                    label = label_map.get((target_stu, cand_exer), None)

                if label is None:
                    continue

                evidence_valid[b, k] = True
                evidence_label[b, k] = 1.0 if float(label) >= 0.5 else -1.0
                valid_count += 1
                if float(label) >= 0.5:
                    correct_mass += weight
                else:
                    wrong_mass += weight

            if self.training and self.adaptive_neighbor_mode == "reinforce":
                continue

            total_mass = correct_mass + wrong_mass
            if valid_count >= int(getattr(self, "edge_evidence_min_count", 1)) and total_mass > 1e-8:
                correct_rate = correct_mass / total_mass
                wrong_rate = wrong_mass / total_mass
                coverage = valid_count / max(1, topk)
                signed_score = correct_rate - wrong_rate

                summary[b, 0] = correct_rate
                summary[b, 1] = wrong_rate
                summary[b, 2] = coverage
                summary[b, 3] = signed_score
                total_valid_count += valid_count

        if (
            self.training
            and self.adaptive_neighbor_mode == "reinforce"
            and getattr(self, "evidence_summary_order", "summary_then_reinforce") == "reinforce_then_summary"
        ):
            log_prob = torch.zeros(batch_size, dtype=prob.dtype, device=device)
            sample_k_cfg = max(1, int(getattr(self, "adaptive_neighbor_sample_k", 4)))
            min_count = int(getattr(self, "edge_evidence_min_count", 1))

            for b in range(batch_size):
                candidate_pos = torch.nonzero(mask[b], as_tuple=False).view(-1)
                candidate_count = int(candidate_pos.numel())
                if candidate_count <= 0:
                    continue

                candidate_logits = logits[b, candidate_pos]
                candidate_prob = torch.softmax(candidate_logits, dim=0)
                sample_k = min(sample_k_cfg, candidate_count)
                sampled_local_pos = torch.multinomial(candidate_prob, num_samples=sample_k, replacement=False)
                sampled_pos = candidate_pos[sampled_local_pos]
                sampled_prob = candidate_prob[sampled_local_pos]

                log_prob[b] = torch.log(sampled_prob.clamp_min(1e-8)).sum()

                sampled_valid = evidence_valid[b, sampled_pos]
                valid_count = int(sampled_valid.sum().item())
                if valid_count < min_count:
                    continue

                evidence_prob = sampled_prob[sampled_valid]
                evidence_label_sampled = evidence_label[b, sampled_pos][sampled_valid]
                evidence_prob = evidence_prob / evidence_prob.sum().clamp_min(1e-8)

                correct_mass = evidence_prob[evidence_label_sampled > 0].sum()
                wrong_mass = evidence_prob[evidence_label_sampled < 0].sum()
                total_mass = correct_mass + wrong_mass
                if total_mass <= 1e-8:
                    continue

                correct_rate = correct_mass / total_mass
                wrong_rate = wrong_mass / total_mass
                coverage = float(valid_count) / max(1, sample_k)
                signed_score = correct_rate - wrong_rate

                summary[b, 0] = correct_rate.detach()
                summary[b, 1] = wrong_rate.detach()
                summary[b, 2] = coverage
                summary[b, 3] = signed_score.detach()
                total_valid_count += valid_count

            if not hasattr(self, "_adaptive_neighbor_log_probs"):
                self._adaptive_neighbor_log_probs = []
            self._adaptive_neighbor_log_probs.append(log_prob)

        elif self.training and self.adaptive_neighbor_mode == "reinforce":
            log_prob = torch.zeros(batch_size, dtype=prob.dtype, device=device)
            sample_k_cfg = max(1, int(getattr(self, "adaptive_neighbor_sample_k", 4)))
            min_count = int(getattr(self, "edge_evidence_min_count", 1))

            for b in range(batch_size):
                valid_pos = torch.nonzero(evidence_valid[b], as_tuple=False).view(-1)
                valid_count = int(valid_pos.numel())
                if valid_count < min_count:
                    continue

                valid_logits = logits[b, valid_pos]
                valid_prob = torch.softmax(valid_logits, dim=0)
                sample_k = min(sample_k_cfg, valid_count)
                sampled_local_pos = torch.multinomial(valid_prob, num_samples=sample_k, replacement=False)
                sampled_pos = valid_pos[sampled_local_pos]
                sampled_prob = valid_prob[sampled_local_pos]
                sampled_label = evidence_label[b, sampled_pos]

                log_prob[b] = torch.log(sampled_prob.clamp_min(1e-8)).sum()

                correct_mass = sampled_prob[sampled_label > 0].sum()
                wrong_mass = sampled_prob[sampled_label < 0].sum()
                total_mass = correct_mass + wrong_mass
                if total_mass <= 1e-8:
                    continue

                correct_rate = correct_mass / total_mass
                wrong_rate = wrong_mass / total_mass
                coverage = float(sample_k) / max(1, topk)
                signed_score = correct_rate - wrong_rate

                summary[b, 0] = correct_rate.detach()
                summary[b, 1] = wrong_rate.detach()
                summary[b, 2] = coverage
                summary[b, 3] = signed_score.detach()
                total_valid_count += valid_count

            if not hasattr(self, "_adaptive_neighbor_log_probs"):
                self._adaptive_neighbor_log_probs = []
            self._adaptive_neighbor_log_probs.append(log_prob)

        # One-time debug print to verify that summary evidence is really used.
        if not hasattr(self, "_debug_printed_evidence_summary"):
            avg_valid = total_valid_count / max(1, batch_size)
            self._log_info(
                "[DEBUG Evidence Summary] "
                f"side={side}, batch={batch_size}, topk={topk}, "
                f"avg_valid_candidates={avg_valid:.3f}, "
                f"mode={self.adaptive_neighbor_mode}, "
                f"summary_scale={getattr(self, 'edge_summary_scale', 1.0)}"
            )
            self._debug_printed_evidence_summary = True

        return float(getattr(self, "edge_summary_scale", 1.0)) * summary

    def aggregate_evidence_aware_adaptive_neighbors(
        self,
        anchor_ids,
        context_ids,
        side,
        neighbor_idx,
        neighbor_logits,
        neighbor_mask,
        device,
    ):
        """
        Pair-conditioned evidence-aware aggregation for Edge Importance.

        Why this is needed:
        The static Edge Importance version only retrieves globally similar nodes.
        However, cognitive diagnosis predicts a pair (student s, exercise e).
        A similar student is useful only if this student has answered the target
        exercise e. A similar exercise is useful only if the target student s has
        answered that exercise. Otherwise, the retrieved node is only generally
        similar but provides weak or even noisy evidence for the current pair.

        side="student":
            anchor_ids  = target students s
            context_ids = target exercises e
            candidates = similar students s'
            keep candidate s' only when (s', e) exists in the interaction map.

        side="exercise":
            anchor_ids  = target exercises e
            context_ids = target students s
            candidates = similar exercises e'
            keep candidate e' only when (s, e') exists in the interaction map.

        The historical label is converted to signed evidence:
            correct   -> +1
            incorrect -> -1
        Then the neighbor embedding is weighted by both edge probability and
        signed evidence. This gives the diagnosis model direct evidence about
        whether similar students/exercises support a correct or incorrect answer.
        """
        if not hasattr(self, "_current_all_graph_node_emb"):
            raise RuntimeError("Evidence-aware adaptive neighbor requires _current_all_graph_node_emb.")

        all_node_emb = self._current_all_graph_node_emb.to(device)
        label_map = getattr(self, "adaptive_neighbor_inter_label", {})

        # Make sure the inputs are one-dimensional batch tensors.
        anchor_ids = anchor_ids.detach().view(-1).long()
        context_ids = context_ids.detach().view(-1).long()

        idx = neighbor_idx[anchor_ids].to(device)          # [B, K]
        logits = neighbor_logits[anchor_ids].to(device)   # [B, K]
        mask = neighbor_mask[anchor_ids].to(device)       # [B, K]
        logits = logits.masked_fill(~mask, -1e9)
        prob = torch.softmax(logits, dim=1)               # [B, K]

        batch_size, topk = idx.size()
        evidence_weight = torch.zeros(batch_size, topk, dtype=prob.dtype, device=device)

        # A small Python loop is acceptable for the first verification version.
        # If this version works, it can later be optimized into sparse tensors.
        for b in range(batch_size):
            anchor = int(anchor_ids[b].item())
            context = int(context_ids[b].item())
            if side == "student":
                target_stu = anchor
                target_exer = context
            elif side == "exercise":
                target_stu = context
                target_exer = anchor
            else:
                raise ValueError(f"Unknown evidence side: {side}")

            for k in range(topk):
                global_nid = int(idx[b, k].item())

                if global_nid < self.n_user:
                    # Candidate student evidence for target exercise.
                    cand_stu = global_nid
                    label = label_map.get((cand_stu, target_exer), None)
                else:
                    # Candidate exercise evidence for target student.
                    cand_exer = global_nid - self.n_user
                    label = label_map.get((target_stu, cand_exer), None)

                if label is None:
                    continue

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
            use_policy_update = float(getattr(self, "adaptive_neighbor_rl_weight", 0.0)) > 0.0

            if use_policy_update:
                sampled_pos = torch.multinomial(prob, num_samples=sample_k, replacement=False)
            else:
                # Random-neighbor ablation: sample uniformly from valid candidates
                # and do not let BCE update edge logits through sampled weights.
                uniform_prob = mask.float()
                uniform_prob = uniform_prob / uniform_prob.sum(dim=1, keepdim=True).clamp_min(1e-8)
                sampled_pos = torch.multinomial(uniform_prob, num_samples=sample_k, replacement=False)

            sampled_prob = torch.gather(prob, 1, sampled_pos)
            sampled_idx = torch.gather(idx, 1, sampled_pos)
            sampled_emb = all_node_emb[sampled_idx]

            if use_policy_update:
                sampled_weight = sampled_prob.detach()
                sampled_weight = sampled_weight / sampled_weight.sum(dim=1, keepdim=True).clamp_min(1e-8)
                log_prob = torch.log(sampled_prob.clamp_min(1e-8)).sum(dim=1)
                if not hasattr(self, "_adaptive_neighbor_log_probs"):
                    self._adaptive_neighbor_log_probs = []
                self._adaptive_neighbor_log_probs.append(log_prob)
            else:
                sampled_weight = sampled_emb.new_full((sampled_emb.size(0), sampled_emb.size(1)), 1.0 / sample_k)

            return (sampled_emb * sampled_weight.unsqueeze(-1)).sum(dim=1)

        return (neighbor_emb * prob.unsqueeze(-1)).sum(dim=1)

    def cal_adaptive_neighbor_policy_loss(self, y_pd, label):
        if not (
                self.use_adaptive_graph_neighbor
                and self.adaptive_neighbor_mode == "reinforce"
                and hasattr(self, "_adaptive_neighbor_log_probs")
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
        if not self.use_adaptive_graph_neighbor:
            return self.stu_emb.new_tensor(0.0)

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
        if not getattr(self, "use_structural_reasoning", True):
            # Pure LLM diagnosis: use only tensor shape/device information here.
            # No GNN representation or traditional prediction is computed.
            llm_output_placeholder = self.stu_emb.new_zeros(
                (stu_id.detach().view(-1).numel(), 1)
            )
            return self.apply_llm_diagnosis(
                stu_id,
                exer_id,
                llm_output_placeholder
            )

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

        if not getattr(self, "use_structural_reasoning", True):
            # Normally EASEInterTrainTmp recognizes ablation_experiment ==
            # "llm_only" and evaluates once without training. This zero-gradient
            # anchor is a safe fallback for training templates that still call
            # cal_loss(), because LLM probabilities are non-differentiable.
            y_pd = self.forward_test(stu_id, exer_id, Q_mat)
            bce_loss = F.binary_cross_entropy(
                input=y_pd.flatten(),
                target=kwargs['label']
            )
            zero_gradient_anchor = self.stu_emb.sum() * 0.0
            return bce_loss.detach() + zero_gradient_anchor, {
                'bce_loss': bce_loss.detach()
            }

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

        if self.use_adaptive_graph_neighbor:
            loss_dict.update({
                'adaptive_neighbor_entropy': adaptive_entropy,
                'adaptive_neighbor_entropy_loss': adaptive_entropy_loss,
                'adaptive_neighbor_policy_loss': adaptive_policy_loss,
                'adaptive_neighbor_reward': adaptive_reward
            })

        return loss, loss_dict
