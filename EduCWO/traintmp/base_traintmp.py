import torch
import logging
import importlib
from utils.resource_meter import get_meter
from torch.utils.data import DataLoader

from utils import UnifyConfig
from utils.commonUtil import set_same_seeds

class BaseTrainTmp(object):
    def __init__(self, cfg: UnifyConfig):
        self.cfg: UnifyConfig = cfg
        self.datatmp_cfg: UnifyConfig = cfg.datatmp_cfg
        self.evaltmp_cfg: UnifyConfig = cfg.evaltmp_cfg
        self.traintmp_cfg: UnifyConfig = cfg.traintmp_cfg
        self.frame_cfg: UnifyConfig = cfg.frame_cfg
        self.model_cfg: UnifyConfig = cfg.model_cfg
        self.logger: logging.Logger = cfg.logger


        self.datatmp_cls = importlib.import_module('EduCWO.datatmp').__getattribute__(self.datatmp_cfg['cls'])
        self.model_cls = importlib.import_module('EduCWO.model').__getattribute__(self.model_cfg['cls'])
        self.evaltmp_clses = [
            importlib.import_module('EduCWO.evaltmp').__getattribute__(tmp) for tmp in self.evaltmp_cfg['clses']
        ]

        set_same_seeds(self.traintmp_cfg['seed'])
        self.datatmp = self.datatmp_cls.from_cfg(self.cfg)
        self.model = self.model_cls.from_cfg(self.cfg, self.datatmp)
        self.evaltmps = [cls(self.cfg) for cls in self.evaltmp_clses]
        self._check_params()

    def _check_params(self):
        assert self.traintmp_cfg['best_epoch_metric'] in set(i[0] for i in self.traintmp_cfg['early_stop_metrics'])

    def _get_optim(self):
        optimizer = self.traintmp_cfg['optim']
        lr = self.traintmp_cfg['lr']
        weight_decay = self.traintmp_cfg['weight_decay']
        eps = self.traintmp_cfg['eps']
        if optimizer == "sgd":
            optim = torch.optim.SGD(self.model.parameters(), lr=lr, weight_decay=weight_decay, eps=eps)
        elif optimizer == "adam":
            optim = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay, eps=eps)
        elif optimizer == "adagrad":
            optim = torch.optim.Adagrad(self.model.parameters(), lr=lr, weight_decay=weight_decay, eps=eps)
        elif optimizer == "rmsprop":
            optim = torch.optim.RMSprop(self.model.parameters(), lr=lr, weight_decay=weight_decay, eps=eps)
        else:
            raise ValueError("unsupported optimizer")
        return optim

    def start(self):
        setup_timer = get_meter().begin('model_and_loader_setup')
        self.logger.info(f"TrainTmp {self.__class__.__base__} Started!")
        self.build_loaders()

        extra_data = self.datatmp.get_extra_data()
        if len(extra_data):
            self.model.add_extra_data(**extra_data)
        else:
            self.model.add_extra_data()

        self.model.build_cfg()
        self.model.build_model()

        self.model.to(self.model.device)
        get_meter().end(setup_timer)
        get_meter().add_metadata(parameters=sum(p.numel() for p in self.model.parameters()),
                                 trainable_parameters=sum(p.numel() for p in self.model.parameters() if p.requires_grad))

    def build_loaders(self):
        if hasattr(self.datatmp, 'build_dataloaders'):
            train_loader, val_loader, test_loader = self.datatmp.build_dataloaders()
        else:
            pass
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader

    def batch_dict2device(self, epoch, batch_id, batch_dict):
        dic = {}
        dic['epoch'] = epoch
        dic['batch_id'] = batch_id
        for k, v in batch_dict.items():
            if not isinstance(v, list):
                dic[k] = v.to(self.model.device)
            else:
                dic[k] = v
        return dic
