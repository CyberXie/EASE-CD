"""Split validation records from the existing training CSV; preserve test bytes."""
import argparse
import csv
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split(folder, dataset='assist-0910', ratio=0.1, seed=2024):
    train = folder / f'{dataset}-train.inter.csv'
    val = folder / f'{dataset}-val.inter.csv'
    test = folder / f'{dataset}-test.inter.csv'
    manifest = folder / 'validation_split.json'
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved['ratio'] != ratio or saved['seed'] != seed:
            raise ValueError('Already split with different settings; restore original training backup first')
        for name, path in [('train', train), ('val', val), ('test', test)]:
            if digest(path) != saved['sha256'][name]:
                raise ValueError(f'{name} changed since the split; refusing to resplit')
        print('Existing split verified:', saved['counts'])
        return saved
    if val.exists():
        raise FileExistsError(f'{val} already exists; not overwriting')
    if not 0 < ratio < 1:
        raise ValueError('Validation ratio must be between 0 and 1')
    with train.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    pairs = [(r['stu_id:token'], r['exer_id:token']) for r in rows]
    if len(set(pairs)) != len(pairs):
        raise ValueError('Duplicate student/exercise pairs; grouped splitting is required')
    rng = random.Random(seed)
    users = defaultdict(list)
    for i, r in enumerate(rows):
        users[r['stu_id:token']].append(i)
    # Reserve one training response per student before sampling validation.
    reserved = {rng.choice(indices) for indices in users.values()}
    strata = defaultdict(list)
    counts = Counter(r['label:float'] for r in rows)
    for i, r in enumerate(rows):
        if i not in reserved:
            strata[r['label:float']].append(i)
    held = set()
    for label, count in sorted(counts.items()):
        candidates = strata[label]
        rng.shuffle(candidates)
        n = round(count * ratio)
        if n > len(candidates):
            raise ValueError('Not enough records to preserve each student and stratify labels')
        held.update(candidates[:n])
    train_rows = [r for i, r in enumerate(rows) if i not in held]
    val_rows = [r for i, r in enumerate(rows) if i in held]
    if len({r['label:float'] for r in val_rows}) < 2:
        raise ValueError('Validation set must contain both labels for AUC')
    test_hash = digest(test)
    backup = train.with_suffix('.csv.before_validation.bak')
    if backup.exists():
        raise FileExistsError('Training backup already exists; refusing to overwrite')
    shutil.copy2(train, backup)
    def write(path, records):
        temporary = path.with_suffix(path.suffix + '.tmp')
        with temporary.open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
        temporary.replace(path)
    write(val, val_rows)
    write(train, train_rows)
    assert digest(test) == test_hash
    result = dict(seed=seed, ratio=ratio,
                  counts=dict(original_train=len(rows), train=len(train_rows), val=len(val_rows)),
                  labels={s: dict(Counter(r['label:float'] for r in rs)) for s, rs in [('train', train_rows), ('val', val_rows)]},
                  sha256={s: digest(p) for s, p in [('train', train), ('val', val), ('test', test)]})
    manifest.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result['counts']))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parent / 'data/middata/assist-0910')
    parser.add_argument('--dataset', default='assist-0910')
    parser.add_argument('--ratio', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=2024)
    args = parser.parse_args()
    split(args.data_dir, args.dataset, args.ratio, args.seed)
