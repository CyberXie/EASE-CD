# Sparse-student case study

Students were fixed before observing test outcomes; all their test items are shown.
Base denotes the same trained model before LLM output fusion, not an independently trained ablation.
The same validation-selected threshold (0.536859) is used for both outputs.

## Student 421 / Exercise 4678

Training interactions: 1; label: 0
Base probability: 0.449553; LLM: 0.200000; confidence: 0.500000; fusion alpha: 0.090000
Fused probability: 0.427094; squared-error reduction: 0.019689
Classification correct: base=True, fused=True

### Actual API request evidence


You are an educational cognitive diagnosis expert.

Task:
Estimate whether the target student will answer the target exercise correctly.
Use the student profile, exercise profile, and neighbor evidence below.
Do not repeat the input profiles. Do not output examples. Do not output markdown.

Target student id: 421
Target exercise id: 4678

Student profile:
{"student_id": 421, "training_accuracy": 0.0, "training_attempts": 1, "training_correct": 0.0}

Exercise profile:
{"anonymous_concept_ids": [73], "exercise_id": 4678, "training_accuracy": null, "training_attempts": 0, "training_correct": 0}

Neighbor evidence:
## Adaptive heterogeneous graph neighbor ID-card evidence
These nodes are selected from the 1-hop/2-hop candidate set of se_norm_graph. Their edge probabilities are updated by the main diagnosis task. The student_summary and exercise_summary fields come from ID-card reports.
### Neighbors retrieved from the target student anchor
- student=1234, edge_weight=0.0360, history_on_target_exercise_4678=unknown, student_summary={"student_id": 1234, "training_accuracy": 0.0, "training_attempts": 1, "training_correct": 0.0}
- student=1210, edge_weight=0.0349, history_on_target_exercise_4678=unknown, student_summary={"student_id": 1210, "training_accuracy": 0.0, "training_attempts": 1, "training_correct": 0.0}
- student=140, edge_weight=0.0337, history_on_target_exercise_4678=unknown, student_summary={"student_id": 140, "training_accuracy": 0.0, "training_attempts": 3, "training_correct": 0.0}
- student=474, edge_weight=0.0331, history_on_target_exercise_4678=unknown, student_summary={"student_id": 474, "training_accuracy": 0.0, "training_attempts": 1, "training_correct": 0.0}
- student=1488, edge_weight=0.0328, history_on_target_exercise_4678=unknown, student_summary={"student_id": 1488, "training_accuracy": 0.0, "training_attempts": 1, "training_correct": 0.0}
### Neighbors retrieved from the target exercise anchor
- exercise=1463, edge_weight=0.0365, target_student_421_history_on_this_exercise=unknown, exercise_summary={"anonymous_concept_ids": [77], "exercise_id": 1463, "training_accuracy": null, "training_attempts": 0, "training_correct": 0}
- exercise=4024, edge_weight=0.0350, target_student_421_history_on_this_exercise=unknown, exercise_summary={"anonymous_concept_ids": [7, 43], "exercise_id": 4024, "training_accuracy": null, "training_attempts": 0, "training_correct": 0}
- exercise=4966, edge_weight=0.0340, target_student_421_history_on_this_exercise=unknown, exercise_summary={"anonymous_concept_ids": [7], "exercise_id": 4966, "training_accuracy": null, "training_attempts": 0, "training_correct": 0}
- exercise=4569, edge_weight=0.0338, target_student_421_history_on_this_exercise=unknown, exercise_summary={"anonymous_concept_ids": [73], "exercise_id": 4569, "training_accuracy": null, "training_attempts": 0, "training_correct": 0}
- exercise=1089, edge_weight=0.0336, target_student_421_history_on_this_exercise=unknown, exercise_summary={"anonymous_concept_ids": [77], "exercise_id": 1089, "training_accuracy": null, "training_attempts": 0, "training_correct": 0}

Decision rules:
- correct_probability must be a real number between 0.0 and 1.0.
- Use fine-grained probabilities instead of only fixed buckets such as 0.05, 0.15, or 0.75.
- Avoid exactly 0.50 unless the evidence is truly balanced or insufficient.
- confidence must be between 0 and 1.
- Choose a low probability if the evidence suggests the student is unlikely to answer correctly.
- Choose a high probability if the evidence suggests the student is likely to answer correctly.
- If neighbor evidence conflicts with profiles, lower confidence.

Output exactly one JSON object with these three keys:
{
  "correct_probability": 0.75,
  "confidence": 0.8,
  "reason": "short evidence-based explanation"
}


### Actual LLM response (an explanation, not independent causal evidence)

```json
{
  "correct_probability": 0.2,
  "confidence": 0.5,
  "reason": "Low training accuracy and no history on the target exercise, with similar neighbors also having low accuracy"
}
```

## Student 421 / Exercise 5082

Training interactions: 1; label: 1
Base probability: 0.459276; LLM: 0.200000; confidence: 0.500000; fusion alpha: 0.090000
Fused probability: 0.435941; squared-error reduction: -0.025780
Classification correct: base=False, fused=False

### Actual API request evidence


You are an educational cognitive diagnosis expert.

Task:
Estimate whether the target student will answer the target exercise correctly.
Use the student profile, exercise profile, and neighbor evidence below.
Do not repeat the input profiles. Do not output examples. Do not output markdown.

Target student id: 421
Target exercise id: 5082

Student profile:
{"student_id": 421, "training_accuracy": 0.0, "training_attempts": 1, "training_correct": 0.0}

Exercise profile:
{"anonymous_concept_ids": [67], "exercise_id": 5082, "training_accuracy": null, "training_attempts": 0, "training_correct": 0}

Neighbor evidence:
## Adaptive heterogeneous graph neighbor ID-card evidence
These nodes are selected from the 1-hop/2-hop candidate set of se_norm_graph. Their edge probabilities are updated by the main diagnosis task. The student_summary and exercise_summary fields come from ID-card reports.
### Neighbors retrieved from the target student anchor
- student=1234, edge_weight=0.0360, history_on_target_exercise_5082=unknown, student_summary={"student_id": 1234, "training_accuracy": 0.0, "training_attempts": 1, "training_correct": 0.0}
- student=1210, edge_weight=0.0349, history_on_target_exercise_5082=unknown, student_summary={"student_id": 1210, "training_accuracy": 0.0, "training_attempts": 1, "training_correct": 0.0}
- student=140, edge_weight=0.0337, history_on_target_exercise_5082=unknown, student_summary={"student_id": 140, "training_accuracy": 0.0, "training_attempts": 3, "training_correct": 0.0}
- student=474, edge_weight=0.0331, history_on_target_exercise_5082=unknown, student_summary={"student_id": 474, "training_accuracy": 0.0, "training_attempts": 1, "training_correct": 0.0}
- student=1488, edge_weight=0.0328, history_on_target_exercise_5082=unknown, student_summary={"student_id": 1488, "training_accuracy": 0.0, "training_attempts": 1, "training_correct": 0.0}
### Neighbors retrieved from the target exercise anchor
- exercise=5556, edge_weight=0.0402, target_student_421_history_on_this_exercise=unknown, exercise_summary={"anonymous_concept_ids": [87], "exercise_id": 5556, "training_accuracy": null, "training_attempts": 0, "training_correct": 0}
- exercise=5809, edge_weight=0.0395, target_student_421_history_on_this_exercise=unknown, exercise_summary={"anonymous_concept_ids": [57], "exercise_id": 5809, "training_accuracy": null, "training_attempts": 0, "training_correct": 0}
- exercise=5876, edge_weight=0.0359, target_student_421_history_on_this_exercise=unknown, exercise_summary={"anonymous_concept_ids": [8], "exercise_id": 5876, "training_accuracy": null, "training_attempts": 0, "training_correct": 0}
- exercise=6282, edge_weight=0.0358, target_student_421_history_on_this_exercise=unknown, exercise_summary={"anonymous_concept_ids": [57, 102], "exercise_id": 6282, "training_accuracy": null, "training_attempts": 0, "training_correct": 0}
- exercise=6003, edge_weight=0.0352, target_student_421_history_on_this_exercise=unknown, exercise_summary={"anonymous_concept_ids": [57], "exercise_id": 6003, "training_accuracy": null, "training_attempts": 0, "training_correct": 0}

Decision rules:
- correct_probability must be a real number between 0.0 and 1.0.
- Use fine-grained probabilities instead of only fixed buckets such as 0.05, 0.15, or 0.75.
- Avoid exactly 0.50 unless the evidence is truly balanced or insufficient.
- confidence must be between 0 and 1.
- Choose a low probability if the evidence suggests the student is unlikely to answer correctly.
- Choose a high probability if the evidence suggests the student is likely to answer correctly.
- If neighbor evidence conflicts with profiles, lower confidence.

Output exactly one JSON object with these three keys:
{
  "correct_probability": 0.75,
  "confidence": 0.8,
  "reason": "short evidence-based explanation"
}


### Actual LLM response (an explanation, not independent causal evidence)

```json
{
  "correct_probability": 0.2,
  "confidence": 0.5,
  "reason": "Low training accuracy and no history on the target exercise, with similar neighbors also having low accuracy"
}
```

## Student 421 / Exercise 4634

Training interactions: 1; label: 0
Base probability: 0.457738; LLM: 0.200000; confidence: 0.500000; fusion alpha: 0.090000
Fused probability: 0.434542; squared-error reduction: 0.020698
Classification correct: base=True, fused=True

### Actual API request evidence


You are an educational cognitive diagnosis expert.

Task:
Estimate whether the target student will answer the target exercise correctly.
Use the student profile, exercise profile, and neighbor evidence below.
Do not repeat the input profiles. Do not output examples. Do not output markdown.

Target student id: 421
Target exercise id: 4634

Student profile:
{"student_id": 421, "training_accuracy": 0.0, "training_attempts": 1, "training_correct": 0.0}

Exercise profile:
{"anonymous_concept_ids": [68], "exercise_id": 4634, "training_accuracy": null, "training_attempts": 0, "training_correct": 0}

Neighbor evidence:
## Adaptive heterogeneous graph neighbor ID-card evidence
These nodes are selected from the 1-hop/2-hop candidate set of se_norm_graph. Their edge probabilities are updated by the main diagnosis task. The student_summary and exercise_summary fields come from ID-card reports.
### Neighbors retrieved from the target student anchor
- student=1234, edge_weight=0.0360, history_on_target_exercise_4634=unknown, student_summary={"student_id": 1234, "training_accuracy": 0.0, "training_attempts": 1, "training_correct": 0.0}
- student=1210, edge_weight=0.0349, history_on_target_exercise_4634=unknown, student_summary={"student_id": 1210, "training_accuracy": 0.0, "training_attempts": 1, "training_correct": 0.0}
- student=140, edge_weight=0.0337, history_on_target_exercise_4634=unknown, student_summary={"student_id": 140, "training_accuracy": 0.0, "training_attempts": 3, "training_correct": 0.0}
- student=474, edge_weight=0.0331, history_on_target_exercise_4634=unknown, student_summary={"student_id": 474, "training_accuracy": 0.0, "training_attempts": 1, "training_correct": 0.0}
- student=1488, edge_weight=0.0328, history_on_target_exercise_4634=unknown, student_summary={"student_id": 1488, "training_accuracy": 0.0, "training_attempts": 1, "training_correct": 0.0}
### Neighbors retrieved from the target exercise anchor
- exercise=4643, edge_weight=0.0373, target_student_421_history_on_this_exercise=unknown, exercise_summary={"anonymous_concept_ids": [104], "exercise_id": 4643, "training_accuracy": null, "training_attempts": 0, "training_correct": 0}
- exercise=4624, edge_weight=0.0353, target_student_421_history_on_this_exercise=unknown, exercise_summary={"anonymous_concept_ids": [48], "exercise_id": 4624, "training_accuracy": null, "training_attempts": 0, "training_correct": 0}
- exercise=667, edge_weight=0.0345, target_student_421_history_on_this_exercise=unknown, exercise_summary={"anonymous_concept_ids": [96], "exercise_id": 667, "training_accuracy": null, "training_attempts": 0, "training_correct": 0}
- exercise=4650, edge_weight=0.0345, target_student_421_history_on_this_exercise=unknown, exercise_summary={"anonymous_concept_ids": [68], "exercise_id": 4650, "training_accuracy": null, "training_attempts": 0, "training_correct": 0}
- exercise=4633, edge_weight=0.0338, target_student_421_history_on_this_exercise=unknown, exercise_summary={"anonymous_concept_ids": [68], "exercise_id": 4633, "training_accuracy": 0.0, "training_attempts": 1, "training_correct": 0.0}

Decision rules:
- correct_probability must be a real number between 0.0 and 1.0.
- Use fine-grained probabilities instead of only fixed buckets such as 0.05, 0.15, or 0.75.
- Avoid exactly 0.50 unless the evidence is truly balanced or insufficient.
- confidence must be between 0 and 1.
- Choose a low probability if the evidence suggests the student is unlikely to answer correctly.
- Choose a high probability if the evidence suggests the student is likely to answer correctly.
- If neighbor evidence conflicts with profiles, lower confidence.

Output exactly one JSON object with these three keys:
{
  "correct_probability": 0.75,
  "confidence": 0.8,
  "reason": "short evidence-based explanation"
}


### Actual LLM response (an explanation, not independent causal evidence)

```json
{
  "correct_probability": 0.2,
  "confidence": 0.5,
  "reason": "Low training accuracy and no history on the target exercise, with similar neighbors also having low accuracy"
}
```
