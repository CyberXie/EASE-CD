"""Select cases by training support and held-out ID presence, never outcomes."""
import csv
from collections import Counter


def select_sparse_students(train_path, test_path, minimum=1, maximum=3):
    if minimum < 0 or maximum < minimum:
        raise ValueError('Invalid case-study interaction range')
    with open(train_path, encoding='utf-8-sig', newline='') as source:
        counts = Counter(int(r['stu_id:token']) for r in csv.DictReader(source))
    with open(test_path, encoding='utf-8-sig', newline='') as source:
        test_students = {int(r['stu_id:token']) for r in csv.DictReader(source)}
    return {u for u in test_students if minimum <= counts[u] <= maximum}
