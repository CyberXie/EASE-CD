"""Export preselected sparse-student cases, including unsuccessful predictions."""
import csv
import json
from collections import Counter
from pathlib import Path


def export_cases(folder, dataset, records, output, threshold):
    folder, output = Path(folder), Path(output)
    with (folder / f'{dataset}-train.inter.csv').open(encoding='utf-8-sig', newline='') as f:
        train = list(csv.DictReader(f))
    counts = Counter(int(r['stu_id:token']) for r in train)
    for r in records:
        y = r['label']
        r['training_interactions'] = counts[r['student_id']]
        r['threshold'] = threshold
        r['base_squared_error'] = (r['base_probability'] - y) ** 2
        r['fused_squared_error'] = (r['fused_probability'] - y) ** 2
        r['squared_error_reduction'] = r['base_squared_error'] - r['fused_squared_error']
        r['base_correct'] = int(r['base_probability'] >= threshold) == y
        r['fused_correct'] = int(r['fused_probability'] >= threshold) == y
        if not r['base_correct'] and r['fused_correct']:
            r['category'] = 'classification_corrected'
        elif r['base_correct'] and not r['fused_correct']:
            r['category'] = 'classification_harmed'
        elif r['squared_error_reduction'] > 1e-12:
            r['category'] = 'probability_improved'
        elif r['squared_error_reduction'] < -1e-12:
            r['category'] = 'probability_harmed'
        else:
            r['category'] = 'unchanged'
        r['training_history'] = [x for x in train if int(x['stu_id:token']) == r['student_id']]
    output.mkdir(parents=True, exist_ok=True)
    (output / 'case_study.json').write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = ['# Sparse-student case study', '',
             'Students were fixed before observing test outcomes; all their test items are shown.',
             'Base denotes the same trained model before LLM output fusion, not an independently trained ablation.',
             f'The same validation-selected threshold ({threshold:.6f}) is used for both outputs.', '']
    for r in records:
        lines += [f"## Student {r['student_id']} / Exercise {r['exercise_id']}", '',
                  f"Training interactions: {r['training_interactions']}; label: {r['label']}",
                  f"Base probability: {r['base_probability']:.6f}; LLM: {r['llm_probability']:.6f}; confidence: {r['llm_confidence']:.6f}; fusion alpha: {r['alpha']:.6f}",
                  f"Fused probability: {r['fused_probability']:.6f}; squared-error reduction: {r['squared_error_reduction']:.6f}",
                  f"Classification correct: base={r['base_correct']}, fused={r['fused_correct']}", '',
                  '### Actual API request evidence', '', r['trace']['prompt'], '',
                  '### Actual LLM response (an explanation, not independent causal evidence)', '',
                  r['trace']['response'], '']
    if not records:
        lines += ['No selected student had a test record in this run.']
    (output / 'case_study.md').write_text('\n'.join(lines), encoding='utf-8')
    export_rankings(records, output, threshold)


def export_rankings(records, output, threshold):
    """Summarize the entire cohort before ranking illustrative successes/failures."""
    output = Path(output)
    fields = ['student_id', 'exercise_id', 'training_interactions', 'label', 'category',
              'base_probability', 'llm_probability', 'llm_confidence', 'alpha',
              'fused_probability', 'threshold', 'base_correct', 'fused_correct',
              'base_squared_error', 'fused_squared_error', 'squared_error_reduction']
    def write_csv(name, rows, columns):
        with (output/name).open('w', encoding='utf-8-sig', newline='') as source:
            writer = csv.DictWriter(source, fieldnames=columns, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)
    write_csv('all_cases.csv', records, fields)
    corrected = sorted((r for r in records if r['category'] == 'classification_corrected'),
                       key=lambda r: (-r['squared_error_reduction'], r['student_id'], r['exercise_id']))
    improved = sorted((r for r in records if r['squared_error_reduction'] > 1e-12),
                      key=lambda r: (-r['squared_error_reduction'], r['student_id'], r['exercise_id']))
    harmed = sorted((r for r in records if r['squared_error_reduction'] < -1e-12 or r['category'] == 'classification_harmed'),
                    key=lambda r: (r['squared_error_reduction'], r['student_id'], r['exercise_id']))
    write_csv('classification_corrected.csv', corrected, fields)
    write_csv('probability_improved.csv', improved, fields)
    write_csv('harmed_cases.csv', harmed, fields)
    grouped = {}
    for r in records:
        grouped.setdefault(r['student_id'], []).append(r)
    students = []
    for student, rows in grouped.items():
        n = len(rows)
        students.append(dict(student_id=student, training_interactions=rows[0]['training_interactions'],
            test_count=n, base_acc=sum(r['base_correct'] for r in rows)/n,
            fused_acc=sum(r['fused_correct'] for r in rows)/n,
            mean_squared_error_reduction=sum(r['squared_error_reduction'] for r in rows)/n,
            corrected=sum(r['category']=='classification_corrected' for r in rows),
            classification_harmed=sum(r['category']=='classification_harmed' for r in rows)))
    students.sort(key=lambda r: (-r['mean_squared_error_reduction'], r['student_id']))
    write_csv('students_ranked.csv', students, ['student_id', 'training_interactions', 'test_count',
              'base_acc', 'fused_acc', 'mean_squared_error_reduction', 'corrected', 'classification_harmed'])
    n = len(records)
    summary = dict(student_count=len(grouped), test_interaction_count=n, threshold=float(threshold),
        categories=dict(Counter(r['category'] for r in records)),
        base_acc=sum(r['base_correct'] for r in records)/n if n else None,
        fused_acc=sum(r['fused_correct'] for r in records)/n if n else None,
        base_mean_squared_error=sum(r['base_squared_error'] for r in records)/n if n else None,
        fused_mean_squared_error=sum(r['fused_squared_error'] for r in records)/n if n else None,
        students_with_lower_mean_error=sum(s['mean_squared_error_reduction'] > 1e-12 for s in students),
        students_with_higher_mean_error=sum(s['mean_squared_error_reduction'] < -1e-12 for s in students),
        comparison='same trained model before vs after final LLM probability fusion; not independent retrieval ablation')
    (output/'cohort_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    per_student = output/'students'
    per_student.mkdir(exist_ok=True)
    for student, rows in grouped.items():
        (per_student/f'student_{student}.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = ['# Batch case-study overview', '',
             'Cases are selected by training interaction count, not by test outcomes. Ranked examples below are post-hoc illustrative cases, not an unbiased estimate of benefit.',
             'Read cohort_summary.json for whole-cohort results; students_ranked.csv includes every selected student.', '',
             f'Students: {len(grouped)}; test interactions: {n}; fixed validation threshold: {threshold:.6f}', '']
    for title, rows in [('Classification corrections', corrected), ('Largest squared-error improvements', improved), ('Largest adverse effects', harmed)]:
        lines += [f'## {title} (up to 20)', '', '|Student|Exercise|Label|Base p|Fused p|Error reduction|', '|---|---|---|---|---|---|']
        lines += [f"|{r['student_id']}|{r['exercise_id']}|{r['label']}|{r['base_probability']:.5f}|{r['fused_probability']:.5f}|{r['squared_error_reduction']:.5f}|" for r in rows[:20]]
        lines += ['']
    (output/'overview.md').write_text('\n'.join(lines), encoding='utf-8')
