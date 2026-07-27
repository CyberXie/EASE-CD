import torch
import shutil
import numpy as np
import pandas as pd
from tqdm import tqdm
from collections import defaultdict

from .base_traintmp import BaseTrainTmp
from utils import UnifyConfig, set_same_seeds, tensor2npy
from utils.callback import ModelCheckPoint, History, BaseLogger, CallbackList


class EASEInterTrainTmp(BaseTrainTmp):
    def __init__(self, cfg: UnifyConfig):
        super().__init__(cfg)

    def _reorder_epoch_logs(self, logs):
        metric_priority = ("auc", "rmse", "acc")
        ordered_logs = {}

        for key, value in logs.items():
            if "loss" in key:
                ordered_logs[key] = value

        for key in metric_priority:
            if key in logs:
                ordered_logs[key] = logs[key]

        for key, value in logs.items():
            if key not in ordered_logs:
                ordered_logs[key] = value

        return ordered_logs

    def _is_llm_only_experiment(self):
        return getattr(self.model, "ablation_experiment", None) == "llm_only"

    def _save_result_json(self, metrics):
        if not self.traintmp_cfg.dot_get("save_result_json", True):
            self.logger.info("[Result] JSON saving disabled; metrics were printed to the console.")
            return
        History.dump_json(metrics, f"{self.frame_cfg.temp_folder_path}/result.json")

    def _student_interaction_groups(self, y_pd, y_gt, stu_id):
        """Evaluate test responses by each student's number of training interactions."""
        if not self.traintmp_cfg.dot_get("group_by_student_interactions", False):
            return {}

        bins = self.traintmp_cfg.dot_get(
            "student_interaction_bins", [[0, 5], [5, 10], [10, 15], [15, 20]]
        )
        train_stu_id = tensor2npy(
            self.train_loader.dataset.dict_data["stu_id"]
        ).astype(np.int64)
        test_stu_id = tensor2npy(stu_id).astype(np.int64)
        train_counts = np.bincount(
            train_stu_id, minlength=self.datatmp.datatmp_cfg["dt_info"]["stu_count"]
        )
        y_pd_np = tensor2npy(y_pd)
        y_gt_np = tensor2npy(y_gt)

        grouped_result = {}
        for lower, upper in bins:
            key = f"interaction_{lower}_{upper}"
            sample_mask = (
                (train_counts[test_stu_id] >= lower)
                & (train_counts[test_stu_id] < upper)
            )
            group_stu_ids = np.unique(test_stu_id[sample_mask])
            result = {
                "sample_count": int(sample_mask.sum()),
                "student_count": int(group_stu_ids.size),
            }

            if sample_mask.any():
                for evaltmp in self.evaltmps:
                    # Grouped response prediction only applies to binary metrics.
                    if evaltmp.__class__.__name__ != "BinaryClassificationEvalTmp":
                        continue
                    ignored = set(self.traintmp_cfg["ignore_cd_metrics"])
                    for metric_name in self.evaltmp_cfg["use_metrics"]:
                        if metric_name in ignored:
                            continue
                        try:
                            metric_fn = evaltmp._get_metrics(metric_name)
                            result[metric_name] = float(
                                metric_fn(y_gt_np[sample_mask], y_pd_np[sample_mask])
                            )
                        except ValueError:
                            # AUC is undefined when a group contains only one class.
                            result[metric_name] = float("nan")
                        except NotImplementedError:
                            continue
            grouped_result[key] = result

        return grouped_result
    
    def _check_params(self):
        super()._check_params()
    
    def build_loaders(self):
        super().build_loaders()

    def start(self):
        super().start()
        
        # Callbacks
        es_metrics = self.traintmp_cfg["early_stop_metrics"]
        num_stop_rounds = self.traintmp_cfg['num_stop_rounds']
        modelCheckPoint = ModelCheckPoint(
            es_metrics, save_folder_path=f"{self.frame_cfg.temp_folder_path}/pths/"
        )
        history_cb = History(folder_path=f"{self.frame_cfg.temp_folder_path}/history/", plot_curve=True)
        callbacks = [
            modelCheckPoint,
            history_cb,
            BaseLogger(self.logger, group_by_contains=['loss'])
        ]
        self.callback_list = CallbackList(callbacks=callbacks, model=self.model, logger=self.logger)

        for evaltmp in self.evaltmps: 
            evaltmp.set_callback_list(self.callback_list)
            evaltmp.set_dataloaders(train_loader=self.train_loader,   
                                    val_loader=self.val_loader, 
                                    test_loader=self.test_loader
                                )

        # Start Training 
        set_same_seeds(self.traintmp_cfg['seed'])
        if self._is_llm_only_experiment():
            eval_loader = self.val_loader if self.val_loader is not None else self.test_loader
            self.run_llm_only_once(eval_loader)
            if self.traintmp_cfg['unsave_best_epoch_pth']:
                shutil.rmtree(f"{self.frame_cfg.temp_folder_path}/pths/", ignore_errors=True)
            return

        if self.val_loader is not None:
            self.fit(train_loader=self.train_loader, val_loader=self.val_loader)
        else:
            self.fit(train_loader=self.train_loader, val_loader=self.test_loader)
        
        if self.val_loader is not None:
            metric_name = self.traintmp_cfg['best_epoch_metric']
            metric = [m for m in modelCheckPoint.metric_list if m.name == metric_name][0]
            fpth =  f"{self.frame_cfg.temp_folder_path}/pths/best-epoch-{metric.best_epoch:03d}-for-{metric.name}.pth"
            self.model.load_state_dict(torch.load(fpth))
            metrics = self.inference(self.test_loader)
            for key, metricws in metrics.items():
                if key == 'total':
                    self.logger.info({f"{metric}": metricws[metric] for metric in metricws})
                else:
                    self.logger.info({f"{key}_{metric}": metricws[metric] for metric in metricws})
            self._save_result_json(metrics)
        
        if self.traintmp_cfg['unsave_best_epoch_pth']: 
            shutil.rmtree(f"{self.frame_cfg.temp_folder_path}/pths/")

    def run_llm_only_once(self, eval_loader):
        self.logger.info("LLM-only experiment detected: skip training and evaluate once.")
        self.callback_list.on_train_begin()
        self.callback_list.on_epoch_begin(1)

        logs = {}
        metrics = self.inference(eval_loader)
        for key, metricws in metrics.items():
            if key == 'total':
                logs.update({f"{metric}": metricws[metric] for metric in metricws})
            else:
                logs.update({f"{key}_{metric}": metricws[metric] for metric in metricws})

        logs = self._reorder_epoch_logs(logs)
        self.callback_list.on_epoch_end(1, logs=logs)
        self.callback_list.on_train_end()

        self._save_result_json(metrics)

    def get_optim(self, model):

        optimizer = self.traintmp_cfg['optim']
        lr = self.traintmp_cfg['lr']
        weight_decay = self.traintmp_cfg['weight_decay']
        eps = self.traintmp_cfg['eps']
        if optimizer == "adam":
           self.optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay, eps=eps)
        else:
            raise ValueError("unsupported optimizer")

    def fit(self, train_loader, val_loader):
        self.model.train()
        self.get_optim(self.model)
        self.callback_list.on_train_begin()
        
        for epoch in range(self.traintmp_cfg['epoch_num']):
            self.callback_list.on_epoch_begin(epoch + 1)
            logs = defaultdict(lambda: np.full((len(train_loader),), np.nan, dtype=np.float32))

            for batch_id, batch_dict in enumerate(
                tqdm(train_loader, ncols=self.frame_cfg['TQDM_NCOLS'], desc="[EPOCH={:03d}]".format(epoch + 1))
            ):
                self.optimizer.zero_grad()
                batch_dict = self.batch_dict2device(epoch, batch_id, batch_dict)

                loss_main, loss_main_dict = self.model.cal_loss(**batch_dict)
                loss_main.backward()
                self.optimizer.step()
                loss_dict = {**loss_main_dict}

                self.optimizer.zero_grad()

                for k in loss_dict: 
                    logs[k][batch_id] = loss_dict[k].item() if loss_dict[k] is not None else np.nan
            for name in logs: logs[name] = float(np.nanmean(logs[name]))

            if val_loader is not None:
                val_metrics = self.inference(val_loader)
                for key, metricws in val_metrics.items():
                    if key == 'total':
                        logs.update({f"{metric}": metricws[metric] for metric in metricws})
                    else:
                        logs.update({f"{key}_{metric}": metricws[metric] for metric in metricws})

            logs = self._reorder_epoch_logs(logs)
            self.callback_list.on_epoch_end(epoch + 1, logs=logs)
            if self.model.share_callback_dict.get('stop_training', False):
                break
            
        self.callback_list.on_train_end()

        if hasattr(self.model, "export_dpo_updated_idcards"):
            self.model.export_dpo_updated_idcards()
    
    @torch.no_grad()
    def evaluate(self, loader):
        self.model.eval()
        pd_list = list(range(len(loader)))
        gt_list = list(range(len(loader)))
        for idx, batch_dict in enumerate(tqdm(loader, ncols=self.frame_cfg['TQDM_NCOLS'], desc="[PREDICT]")):
            batch_dict = self.batch_dict2device(batch_dict)
            eval_dict = self.model.predict(**batch_dict)
            pd_list[idx] = eval_dict['y_pd']
            gt_list[idx] = batch_dict['label']
        y_pd = torch.hstack(pd_list)
        y_gt = torch.hstack(gt_list)

        eval_data_dict = {
            'y_pd': y_pd,
            'y_gt': y_gt,
        }
        if hasattr(self.model, 'get_stu_status'):
            eval_data_dict.update({
                'stu_stats': tensor2npy(self.model.get_stu_status()),
            })
        if hasattr(loader.dataset, 'Q_mat'):
            eval_data_dict.update({
                'Q_mat': tensor2npy(loader.dataset.Q_mat)
            })

        eval_result = {}
        eval_result['total'] = {}
        for evaltmp in self.evaltmps: 
            eval_result['total'].update(
                evaltmp.eval(
                ignore_cd_metrics=self.traintmp_cfg['ignore_cd_metrics'],
                ignore_bc_metrics=self.traintmp_cfg['ignore_bc_metrics'],
                **eval_data_dict
                )
            )
        return eval_result

    @torch.no_grad()
    def inference(self, loader):
        self.model.eval()
        pd_list = list(range(len(loader)))
        gt_list = list(range(len(loader)))
        stu_list = list(range(len(loader)))
        for idx, batch_dict in enumerate(tqdm(loader, ncols=self.frame_cfg['TQDM_NCOLS'], desc="[PREDICT]")):
            batch_dict = self.batch_dict2device(0, 0, batch_dict)
            eval_dict = self.model.predict(**batch_dict)
            pd_list[idx] = eval_dict['y_pd']
            gt_list[idx] = batch_dict['label']
            stu_list[idx] = batch_dict['stu_id']
        y_pd = torch.hstack(pd_list)
        y_gt = torch.hstack(gt_list)
        stu_id = torch.hstack(stu_list)
        eval_data_dict = {
            'y_pd': y_pd,
            'y_gt': y_gt,
        }

        eval_result = {}
        eval_result['total'] = {}
        
        for evaltmp in self.evaltmps: 
            eval_result['total'].update(
                evaltmp.eval(
                ignore_cd_metrics=self.traintmp_cfg['ignore_cd_metrics'], 
                ignore_bc_metrics=self.traintmp_cfg['ignore_bc_metrics'],
                **eval_data_dict
                )
            )

        eval_result.update(self._student_interaction_groups(y_pd, y_gt, stu_id))
        return eval_result
