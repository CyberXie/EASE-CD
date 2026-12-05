import torch
import time
import shutil
import json
from pathlib import Path
import numpy as np
from tqdm import tqdm
from collections import defaultdict

from .base_traintmp import BaseTrainTmp
from .prediction_diagnostics import select_validation_threshold, summarize_predictions
from .case_study import export_cases
from utils.resource_meter import get_meter
from utils import UnifyConfig, set_same_seeds, tensor2npy
from utils.callback import ModelCheckPoint, History, BaseLogger, CallbackList,EarlyStopping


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

    def _save_result_json(self, metrics):
        if not self.traintmp_cfg.dot_get("save_result_json", True):
            self.logger.info("[Result] JSON saving disabled; metrics were printed to the console.")
            return
        History.dump_json(metrics, f"{self.frame_cfg.temp_folder_path}/result.json")

    def _check_params(self):
        super()._check_params()

    def build_loaders(self):
        super().build_loaders()

    def start(self):
        super().start()


        es_metrics = self.traintmp_cfg["early_stop_metrics"]
        num_stop_rounds = self.traintmp_cfg['num_stop_rounds']
        modelCheckPoint = ModelCheckPoint(
            es_metrics, save_folder_path=f"{self.frame_cfg.temp_folder_path}/pths/"
        )
        earlystopping = EarlyStopping(es_metrics, num_stop_rounds=num_stop_rounds, start_round=1)
        history_cb = History(folder_path=f"{self.frame_cfg.temp_folder_path}/history/", plot_curve=True)
        callbacks = [
            modelCheckPoint,
            history_cb,
            earlystopping,
            BaseLogger(self.logger, group_by_contains=['loss'])
        ]
        self.callback_list = CallbackList(callbacks=callbacks, model=self.model, logger=self.logger)

        for evaltmp in self.evaltmps:
            evaltmp.set_callback_list(self.callback_list)
            evaltmp.set_dataloaders(train_loader=self.train_loader,
                                    val_loader=self.val_loader,
                                    test_loader=self.test_loader
                                )


        set_same_seeds(self.traintmp_cfg['seed'])

        if self.val_loader is not None:
            self.logger.info('[Split] Early stopping and model selection use validation; test is evaluated after best checkpoint reload.')
            self.fit(train_loader=self.train_loader, val_loader=self.val_loader)
        else:
            raise ValueError('Independent validation set required. Run scripts/split_validation.py first.')

        if self.val_loader is not None:
            metric_name = self.traintmp_cfg['best_epoch_metric']
            metric = [m for m in modelCheckPoint.metric_list if m.name == metric_name][0]
            fpth =  f"{self.frame_cfg.temp_folder_path}/pths/best-epoch-{metric.best_epoch:03d}-for-{metric.name}.pth"
            self.model.load_state_dict(torch.load(fpth))
            # Re-evaluate the selected checkpoint, not the final epoch, to fit
            # the threshold. Never select or update a threshold on test labels.
            self.inference(self.val_loader, split='validation_best', select_threshold=True, save_predictions=True)
            self.model.case_study_capture = bool(getattr(self.model, 'enable_evidence_retrieval', True))
            try:
                metrics = self.inference(self.test_loader, split='test',
                                         threshold=self.validation_threshold, save_predictions=True)
            finally:
                self.model.case_study_capture = False
            for key, metricws in metrics.items():
                if key == 'total':
                    self.logger.info({f"{metric}": metricws[metric] for metric in metricws})
                else:
                    self.logger.info({f"{key}_{metric}": metricws[metric] for metric in metricws})
            self._save_result_json(metrics)

        if self.traintmp_cfg['unsave_best_epoch_pth']:
            shutil.rmtree(f"{self.frame_cfg.temp_folder_path}/pths/")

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
            meter = get_meter()
            meter.set_context('train', epoch + 1)
            train_timer = meter.begin('epoch_train')
            self.model.train()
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

            train_seconds = meter.end(train_timer)
            validation_seconds = 0.0
            if val_loader is not None:
                meter.set_context('validation', epoch + 1)
                validation_timer = meter.begin('epoch_validation')
                val_metrics = self.inference(val_loader)
                validation_seconds = meter.end(validation_timer)
                for key, metricws in val_metrics.items():
                    if key == 'total':
                        logs.update({f"{metric}": metricws[metric] for metric in metricws})
                    else:
                        logs.update({f"{key}_{metric}": metricws[metric] for metric in metricws})

            logs = self._reorder_epoch_logs(logs)
            self.callback_list.on_epoch_end(epoch + 1, logs=logs)
            meter.record_epoch(epoch + 1, train_seconds, validation_seconds, logs)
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
    def inference(self, loader, split='validation', threshold=None,
                  select_threshold=False, save_predictions=False):
        if select_threshold and loader is not self.val_loader:
            raise ValueError('Threshold may only be fitted on the validation loader')
        meter = get_meter()
        if split != 'validation': meter.set_context(split)
        prediction_timer = meter.begin('inference_' + split)
        self.model.eval()
        pd_list = list(range(len(loader)))
        gt_list = list(range(len(loader)))
        case_records = []
        test_predict_seconds = 0.0
        test_samples = 0
        test_batch_sizes = set()
        stat_names = ('llm_online_call_count', 'llm_cache_hit_count', 'llm_error_count', 'llm_fallback_count')
        stats_before = {name: getattr(self.model, name, 0) for name in stat_names}
        for idx, batch_dict in enumerate(tqdm(loader, ncols=self.frame_cfg['TQDM_NCOLS'], desc="[PREDICT]")):
            batch_dict = self.batch_dict2device(0, 0, batch_dict)
            if split == 'test':
                if torch.device(self.model.device).type == 'cuda':
                    torch.cuda.synchronize(self.model.device)
                predict_started = time.perf_counter()
            eval_dict = self.model.predict(**batch_dict)
            if split == 'test':
                if torch.device(self.model.device).type == 'cuda':
                    torch.cuda.synchronize(self.model.device)
                test_predict_seconds += time.perf_counter() - predict_started
                batch_samples = batch_dict['label'].numel()
                test_samples += batch_samples
                test_batch_sizes.add(batch_samples)
            if split == 'test':
                labels_by_pair = {(int(s), int(e)): int(y) for s, e, y in zip(
                    batch_dict['stu_id'].detach().cpu().tolist(),
                    batch_dict['exer_id'].detach().cpu().tolist(),
                    batch_dict['label'].detach().cpu().tolist())}
                for record in getattr(self.model, 'case_study_batch_records', []):
                    record['label'] = labels_by_pair[(record['student_id'], record['exercise_id'])]
                    case_records.append(record)
            pd_list[idx] = eval_dict['y_pd']
            gt_list[idx] = batch_dict['label']
        if split == 'test':
            timing = dict(samples=test_samples, batches=len(loader), batch_sizes=sorted(test_batch_sizes),
                          prediction_seconds=test_predict_seconds,
                          mean_ms_per_sample=1000 * test_predict_seconds / max(1, test_samples),
                          online_calls=getattr(self.model, 'llm_online_call_count', 0) - stats_before['llm_online_call_count'],
                          cache_hits=getattr(self.model, 'llm_cache_hit_count', 0) - stats_before['llm_cache_hit_count'],
                          errors=getattr(self.model, 'llm_error_count', 0) - stats_before['llm_error_count'],
                          fallbacks=getattr(self.model, 'llm_fallback_count', 0) - stats_before['llm_fallback_count'],
                          scope='GPU-synchronized model.predict; includes retrieval and online diagnosis/cache access; excludes checkpoint loading, data transfer, metrics and case export',
                          interpretation='batch-amortized time per sample; single-request latency only when batch_size=1; no warmup excluded')
            self.logger.info('[Test Timing] ' + json.dumps(timing, ensure_ascii=False))
            Path(self.frame_cfg.temp_folder_path, 'test_timing.json').write_text(
                json.dumps(timing, ensure_ascii=False, indent=2), encoding='utf-8')
        y_pd = torch.hstack(pd_list)
        y_gt = torch.hstack(gt_list)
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

        labels = tensor2npy(y_gt).reshape(-1)
        probabilities = tensor2npy(y_pd).reshape(-1)
        default_summary = summarize_predictions(labels, probabilities)
        self.logger.info(f'[Prediction Diagnostics][{split}][threshold=0.5] ' + json.dumps(default_summary))
        if select_threshold:
            threshold = self.validation_threshold = select_validation_threshold(labels, probabilities)
            Path(self.frame_cfg.temp_folder_path, 'validation_threshold.json').write_text(
                json.dumps(dict(threshold=threshold, source='best_checkpoint_validation',
                                objective='accuracy', validation_count=len(labels)), indent=2), encoding='utf-8')
        if threshold is not None:
            calibrated = summarize_predictions(labels, probabilities, threshold)
            eval_result['total']['acc_calibrated'] = calibrated['acc']
            eval_result['total']['decision_threshold'] = float(threshold)
            self.logger.info(f'[Prediction Diagnostics][{split}][validation_threshold] ' + json.dumps(calibrated))
        if save_predictions:
            np.savetxt(Path(self.frame_cfg.temp_folder_path, f'{split}_predictions.csv'),
                       np.column_stack((labels, probabilities)), delimiter=',',
                       header='label,probability', comments='', fmt=['%d', '%.17g'])
        if split == 'test':
            export_cases(self.frame_cfg.data_folder_path, self.cfg.dataset, case_records,
                         Path(self.frame_cfg.temp_folder_path, 'case_study'),
                         threshold if threshold is not None else 0.5)

        meter.end(prediction_timer)
        return eval_result
