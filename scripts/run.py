import os
import sys
import re
sys.path.append(os.path.dirname(os.path.abspath(__file__)) + "/../")
os.chdir(os.path.dirname(os.path.abspath(__file__)))

if os.getenv('CD_DEBUG_CUDA') == '1':
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    os.environ['TORCH_USE_CUDA_DSA'] = '1'
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

from typing import Dict, Any
import importlib
import traceback
import logging
import atexit
import argparse
import shutil
import hashlib
from pathlib import Path
from utils.resource_meter import ResourceMeter, set_meter

from utils import UnifyConfig
from confs import get_global_cfg, init_all
import wandb
import yaml
import torch

def update_config_with_sweep_parameters(config):
    for key in wandb.config.keys():
        if key in config['traintmp_cfg_dict']:
            config['traintmp_cfg_dict'][key] = wandb.config[key]
        elif key in config['datatmp_cfg_dict']:
            config['datatmp_cfg_dict'][key] = wandb.config[key]
        elif key in config['model_cfg_dict']:
            config['model_cfg_dict'][key] = wandb.config[key]
        elif key in config['evaltmp_cfg_dict']:
            config['evaltmp_cfg_dict'][key] = wandb.config[key]

def main(
    dataset: str = None,
    traintmp_cfg_dict: Dict[str, Any] = {},
    datatmp_cfg_dict:  Dict[str, Any] = {},
    model_cfg_dict: Dict[str, Any] = {},
    evaltmp_cfg_dict:  Dict[str, Any] = {},
    frame_cfg_dict:  Dict[str, Any] = {},

):
    cfg: UnifyConfig = get_global_cfg(
        dataset, traintmp_cfg_dict,datatmp_cfg_dict, model_cfg_dict, evaltmp_cfg_dict, frame_cfg_dict
    )
    init_all(cfg)
    try:
        cfg.logger.info("====" * 15)
        cfg.logger.info(f"[ID]: {cfg.frame_cfg.ID}")
        cfg.logger.info(f"[DATASET]: {cfg.dataset}")
        cfg.logger.info(f"[ARGV]: {sys.argv}")
        cfg.logger.info(f"[ALL_CFG]: \n{cfg.dump_fmt()}")
        cfg.dump_file(f"{cfg.frame_cfg.temp_folder_path}/cfg.json")
        cfg.logger.info("====" * 15)

        meter = ResourceMeter(cfg.frame_cfg.temp_folder_path, dict(model='EASE-CD', dataset=dataset,
            seed=cfg.traintmp_cfg['seed'], batch_size=cfg.traintmp_cfg['batch_size'],
            eval_batch_size=cfg.traintmp_cfg['eval_batch_size'], patience=cfg.traintmp_cfg['num_stop_rounds'],
            max_epochs=cfg.traintmp_cfg['epoch_num'], anomaly_detection=torch.is_anomaly_enabled(),
            cuda_launch_blocking=os.getenv('CUDA_LAUNCH_BLOCKING'),
            benchmark_label=os.getenv('CD_BENCHMARK_LABEL','unspecified'), cache_tag=os.getenv('CD_LLM_CACHE_TAG',''),
            data_sha256={p:hashlib.sha256(Path(cfg.frame_cfg.data_folder_path,f'{dataset}-{p}.inter.csv').read_bytes()).hexdigest() for p in ('train','val','test')}))
        set_meter(meter)
        data_timer = meter.begin('data_and_class_construction')
        traintmp_cls = importlib.import_module('EduCWO.traintmp').__getattribute__(cfg.traintmp_cfg['cls'])
        traintmp = traintmp_cls(cfg)
        meter.end(data_timer)
        traintmp.start()

        # Flush while the log directory and handlers still exist. The atexit
        # callback otherwise runs after this directory has moved to archive.
        flush_cache = getattr(traintmp.model, 'flush_llm_diag_cache', None)
        if callable(flush_cache):
            flush_cache()
            if getattr(traintmp.model, 'llm_dirty_cache', False):
                raise RuntimeError('LLM cache was not saved; leaving the run directory in place for diagnosis')
            atexit.unregister(flush_cache)

        meter.add_metadata(active_model_class=traintmp.model.__class__.__module__,
                           ablation_mode=getattr(traintmp.model, 'ablation_mode', 'full'),
                           llm_online_calls=getattr(traintmp.model,'llm_online_call_count',0),
                           llm_cache_hits=getattr(traintmp.model,'llm_cache_hit_count',0),
                           llm_errors=getattr(traintmp.model,'llm_error_count',0))
        meter.write()
        cfg.logger.info(f"Task: {cfg.frame_cfg.ID} Completed!")
        logging.shutdown()
        shutil.move(cfg.frame_cfg.temp_folder_path,
                    cfg.frame_cfg.archive_folder_path)

    except Exception as e:
        if 'meter' in locals(): meter.write(status='failed')
        cfg.logger.error(traceback.format_exc())
        raise e

if __name__ == "__main__":

    torch.autograd.set_detect_anomaly(os.getenv('CD_DEBUG_CUDA') == '1')
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='../confs/exMatCons/assist-0910/ease.yaml',
                        help='YAML path, resolved relative to the scripts directory')
    args = parser.parse_args()
    with open(args.config, 'r') as stream:
        config = yaml.safe_load(stream)


    main(
        dataset = config['dataset'],
        traintmp_cfg_dict = config['traintmp_cfg_dict'],
        datatmp_cfg_dict = config['datatmp_cfg_dict'],
        model_cfg_dict = config['model_cfg_dict'],
        evaltmp_cfg_dict = config['evaltmp_cfg_dict']
    )
