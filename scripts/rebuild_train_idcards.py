"""Rebuild reports/embeddings from current training answers only; keep old cards."""
import argparse
import csv
import hashlib
import json
import math
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')
    temp.replace(path)


def build_reports(folder, dataset):
    train = read(folder / f'{dataset}-train.inter.csv')
    # Held-out files supply ID coverage only, never labels or profile statistics.
    users = {int(r['stu_id:token']) for r in train}
    for split in ('val', 'test'):
        with (folder / f'{dataset}-{split}.inter.csv').open(encoding='utf-8-sig', newline='') as f:
            users.update(int(r['stu_id:token']) for r in csv.DictReader(f))
    q = {int(r['exer_id:token']): [int(k) for k in r['cpt_seq:token_seq'].split(',')]
         for r in read(folder / f'{dataset}-Q.csv')}
    student, exercise = defaultdict(list), defaultdict(list)
    for r in train:
        y = float(r['label:float'])
        if y not in (0, 1):
            raise ValueError('Expected binary training answers')
        student[int(r['stu_id:token'])].append(y)
        exercise[int(r['exer_id:token'])].append(y)
    def stats(values):
        return dict(training_attempts=len(values), training_correct=sum(values),
                    training_accuracy=sum(values)/len(values) if values else None)
    reports = {'stu': {}, 'exer': {}}
    for u in range(max(users) + 1):
        reports['stu'][u] = json.dumps(dict(student_id=u, **stats(student[u])), sort_keys=True)
    for e in range(max(q) + 1):
        reports['exer'][e] = json.dumps(dict(exercise_id=e, anonymous_concept_ids=q.get(e, []),
                                           **stats(exercise[e])), sort_keys=True)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='assist-0910')
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--embedding-model', default='embedding-3')
    parser.add_argument('--dimension', type=int, default=1024)
    parser.add_argument('--prepare-only', action='store_true', help='Write report JSON only, no API calls')
    args = parser.parse_args()
    folder = args.data_dir or ROOT / 'scripts/data/middata' / args.dataset
    sys.path.insert(0, str(ROOT / 'utils'))
    from resource_meter import ResourceMeter
    meter = ResourceMeter(folder / 'idcard_resource_logs' / str(time.time_ns()),
                          dict(stage='idcard_preprocessing', dataset=args.dataset,
                               embedding_model=args.embedding_model, dimension=args.dimension))
    meter.set_context('offline_idcard')
    train_sha = sha(folder / f'{args.dataset}-train.inter.csv')
    reports = build_reports(folder, args.dataset)
    atomic_json(folder / f'{args.dataset}-trainonly-reports.json', reports)
    print('Training-only report counts:', {k: len(v) for k,v in reports.items()}, flush=True)
    if args.prepare_only:
        meter.write()
        return
    sys.path.insert(0, str(ROOT / 'EduCWO/model'))
    from llm_config import load_llm_config
    from zhipuai import ZhipuAI
    keys, workers = load_llm_config(ROOT / 'confs/llm_keys.local.json')
    meter.add_metadata(workers=workers, api_key_count=len(keys))
    if not keys:
        raise ValueError('Fill valid Zhipu keys in confs/llm_keys.local.json')
    if args.dimension < 1:
        raise ValueError('--dimension must be positive')
    manifest = folder / f'{args.dataset}-trainonly-manifest.json'
    manifest.unlink(missing_ok=True)
    cache = folder / 'trainonly_embedding_cache' / train_sha[:16]
    cache.mkdir(parents=True, exist_ok=True)
    local = threading.local()
    cursor, lock = [0], threading.Lock()
    def encode(text):
        token = hashlib.sha256(json.dumps([args.embedding_model, args.dimension, text]).encode()).hexdigest()
        path = cache / (token + '.json')
        if path.exists():
            vector = json.loads(path.read_text())
        else:
            if not hasattr(local, 'client'):
                with lock:
                    key = keys[cursor[0] % len(keys)]
                    cursor[0] += 1
                local.client = ZhipuAI(api_key=key)
            for attempt in range(4):
                request_started = time.perf_counter()
                try:
                    response = local.client.embeddings.create(model=args.embedding_model,
                        input=text, dimensions=args.dimension)
                    vector = response.data[0].embedding
                    meter.record_api(time.perf_counter()-request_started,
                                     usage=getattr(response, 'usage', None), model=args.embedding_model)
                    break
                except Exception as exc:
                    meter.record_api(time.perf_counter()-request_started, success=False,
                                     status_code=getattr(exc, 'status_code', None), model=args.embedding_model)
                    code = getattr(exc, 'status_code', None)
                    if attempt == 3 or (code is not None and code not in (429, 500, 502, 503, 504)):
                        raise RuntimeError(f'Embedding request failed (HTTP {code}); check provider console, rerun to resume') from None
                    time.sleep(2 ** attempt)
            if len(vector) != args.dimension or not all(math.isfinite(float(v)) for v in vector):
                raise ValueError('Invalid embedding response; no fallback vector saved')
            atomic_json(path, vector)
        if len(vector) != args.dimension or not all(math.isfinite(float(v)) for v in vector):
            raise ValueError('Invalid cached embedding')
        return vector
    artifacts = {}
    for side, records in reports.items():
        vectors = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(encode, text): ident for ident, text in records.items()}
            for future in as_completed(futures):
                vectors[futures[future]] = future.result()
                if len(vectors) % 50 == 0 or len(vectors) == len(records):
                    print(f'{side}: {len(vectors)}/{len(records)} embedded/cached', flush=True)
                    meter.write(status='running')
        path = folder / f'{args.dataset}-{side}-idcard-trainonly.csv'
        temp = path.with_suffix('.tmp')
        with temp.open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=[f'{side}_id', f'{side}_idcard', f'{side}_report'])
            writer.writeheader()
            for ident, report in records.items():
                writer.writerow({f'{side}_id': ident, f'{side}_idcard': json.dumps(vectors[ident]), f'{side}_report': report})
        temp.replace(path)
        artifacts[side] = dict(file=path.name, sha256=sha(path))
    atomic_json(manifest, dict(train_sha256=train_sha, embedding_model=args.embedding_model,
                               dimension=args.dimension, artifacts=artifacts, answers_source='train_only'))
    meter.write()
    print('Complete: new training-only cards and manifest saved; original cards untouched.')


if __name__ == '__main__':
    main()
