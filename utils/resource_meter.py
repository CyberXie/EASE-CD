"""Wall-clock phase timing and provider-reported API usage, without credentials."""
import csv
import copy
import json
import math
import os
import platform
import sys
import threading
import time
from pathlib import Path

_ACTIVE = None


class NullMeter:
    enabled = False
    def set_context(self, *args, **kwargs): pass
    def begin(self, *args, **kwargs): return None
    def end(self, *args, **kwargs): return 0.0
    def record_api(self, *args, **kwargs): pass
    def record_epoch(self, *args, **kwargs): pass
    def add_metadata(self, *args, **kwargs): pass


def get_meter():
    return _ACTIVE or NullMeter()


def set_meter(meter):
    global _ACTIVE
    _ACTIVE = meter


def synchronize():
    torch = sys.modules.get('torch')
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()


class ResourceMeter:
    enabled = True
    def __init__(self, output, metadata=None):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.metadata = dict(metadata or {})
        self.started = time.perf_counter()
        self.lock = threading.RLock()
        self.stage, self.epoch = 'setup', None
        self.spans, self.epochs, self.api = [], [], {}
        torch = sys.modules.get('torch')
        if torch is not None and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def add_metadata(self, **values):
        with self.lock: self.metadata.update(values)

    def set_context(self, stage, epoch=None):
        with self.lock: self.stage, self.epoch = stage, epoch

    def begin(self, name):
        synchronize()
        with self.lock: return (name, time.perf_counter(), self.stage, self.epoch)

    def end(self, handle):
        if handle is None: return 0.0
        synchronize()
        name, started, stage, epoch = handle
        elapsed = time.perf_counter() - started
        with self.lock: self.spans.append(dict(name=name, stage=stage, epoch=epoch, seconds=elapsed))
        return elapsed

    def record_api(self, elapsed, usage=None, success=True, model=None, status_code=None):
        def field(*names):
            for name in names:
                value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
                if value is not None:
                    try:
                        parsed = int(value)
                        return parsed if parsed >= 0 else None
                    except (ValueError, TypeError): return None
            return None
        prompt = field('prompt_tokens', 'input_tokens')
        completion = field('completion_tokens', 'output_tokens')
        total = field('total_tokens')
        if total is None and prompt is not None and completion is not None: total = prompt + completion
        with self.lock:
            key = (self.stage, self.epoch, str(model))
            row = self.api.setdefault(key, dict(stage=self.stage, epoch=self.epoch, model=model,
                requests=0, successful=0, failed=0, requests_with_total_usage=0,
                requests_missing_total_usage=0, reported_prompt_tokens=0,
                reported_completion_tokens=0, reported_total_tokens=0,
                sum_request_latency_seconds=0.0, status_codes={}))
            row['requests'] += 1
            row['successful' if success else 'failed'] += 1
            row['sum_request_latency_seconds'] += elapsed
            row['requests_with_total_usage' if total is not None else 'requests_missing_total_usage'] += 1
            for name, value in [('reported_prompt_tokens',prompt),('reported_completion_tokens',completion),('reported_total_tokens',total)]:
                if value is not None: row[name] += value
            status = str(status_code or ('success' if success else 'unknown_error'))
            row['status_codes'][status] = row['status_codes'].get(status, 0) + 1

    def record_epoch(self, epoch, train_seconds, validation_seconds, metrics):
        def number(value):
            try:
                result = float(value)
                return result if math.isfinite(result) else None
            except (ValueError, TypeError): return None
        with self.lock:
            self.epochs.append(dict(epoch=epoch, train_seconds=train_seconds,
                validation_seconds=validation_seconds,
                train_plus_validation_seconds=train_seconds+validation_seconds,
                validation_auc=number(metrics.get('auc')), validation_acc=number(metrics.get('acc')),
                validation_rmse=number(metrics.get('rmse'))))
        self.write('running')

    def write(self, status='complete', best_epoch=None):
        synchronize()
        with self.lock:
            epochs = list(self.epochs)
            spans = list(self.spans)
            api = copy.deepcopy(list(self.api.values()))
            metadata = copy.deepcopy(self.metadata)
        if best_epoch is None and epochs:
            candidates = [r for r in epochs if r['validation_auc'] is not None]
            if candidates: best_epoch = max(candidates, key=lambda r:r['validation_auc'])['epoch']
        gpu = {}
        torch = sys.modules.get('torch')
        if torch is not None:
            gpu['torch_version'] = str(torch.__version__)
            gpu['cuda_runtime'] = torch.version.cuda
            if torch.cuda.is_available():
                gpu.update(name=torch.cuda.get_device_name(),
                           peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                           peak_reserved_bytes=torch.cuda.max_memory_reserved())
        try:
            import resource
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            rss_bytes = rss if sys.platform == 'darwin' else rss*1024
        except ImportError: rss_bytes = None
        report = dict(status=status, metadata=metadata, python=sys.version.split()[0], platform=platform.platform(),
            gpu=gpu, process_peak_rss_bytes=rss_bytes, run_wall_seconds=time.perf_counter()-self.started,
            epochs_executed=len(epochs), best_validation_epoch=best_epoch,
            epoch_train_seconds=sum(r['train_seconds'] for r in epochs),
            epoch_validation_seconds=sum(r['validation_seconds'] for r in epochs),
            train_validation_seconds_to_best_epoch=sum(r['train_plus_validation_seconds'] for r in epochs if best_epoch is not None and r['epoch'] <= best_epoch),
            epochs=epochs, phases=spans, api=api,
            token_note='Only provider-reported usage from SDK calls issued in this run. Cache hits do not recover historical token cost. Missing usage is not zero tokens. SDK-internal retries may issue additional network requests not separately observed here.',
            timing_note='Request latency sums overlap under concurrency; use run/phase wall time for elapsed cost. API wait is already included in epoch time; do not add it again. GPU memory is client PyTorch memory, not remote LLM memory.')
        temp=self.output/'resource_usage.json.tmp'
        temp.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        temp.replace(self.output/'resource_usage.json')
        if epochs:
            with (self.output/'epoch_resources.csv').open('w',newline='',encoding='utf-8-sig') as f:
                writer=csv.DictWriter(f,fieldnames=list(epochs[0]));writer.writeheader();writer.writerows(epochs)
        return report
