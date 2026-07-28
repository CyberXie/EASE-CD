# From Sparse Structures to Rich Semantics: Evidence-Adaptive Semantic Enhancement for Long-Tailed Cognitive Diagnosis

[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch 1.12](https://img.shields.io/badge/PyTorch-1.12-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-Not%20specified-lightgrey.svg)](#license)

## Overview

EASE-CD is an evidence-adaptive cognitive diagnosis framework for long-tailed
educational data. It combines graph-based structural reasoning with
large-language-model semantic diagnosis, builds semantic ID cards for students
and exercises, retrieves useful graph evidence, and fuses the LLM prediction
with the structural model prediction.

The framework is designed for sparse educational data, where students may have
only a few observed responses. It also reports performance by the number of
training interactions per student, making cold-start and low-interaction
behavior directly observable.

<p align="center">
  <img src="assets/model.png" alt="EASE-CD framework" width="95%">
</p>

## Key Features

- **Structural reasoning with GNNs:** learns student and exercise
  representations from correct-response, incorrect-response, and
  exercise-concept relations.
- **Semantic ID construction:** combines fixed student/exercise profiles with
  graph-retrieved evidence.
- **LLM direct diagnosis:** uses the official `glm-4-flash` API to estimate the
  probability of a correct response from the two semantic ID cards.
- **Adaptive evidence retrieval:** selects informative neighboring students and
  exercises instead of treating every graph neighbor equally.
- **Reinforcement feedback:** increases the probability of helpful evidence and
  decreases the probability of misleading evidence according to diagnostic
  outcomes.
- **Prediction fusion:** combines the structural prediction and LLM prediction
  using confidence-aware weighting.
- **Sparse-group evaluation:** reports AUC, RMSE, and ACC for students grouped by
  their number of training interactions.

## EASE-CD Framework

EASE-CD contains four coordinated components.

### 1. Structural Reasoning Module

Response logs and the Q-matrix are converted into educational graphs. A GNN
encoder learns student and exercise representations, while semantic embeddings
are fused with the graph representations to produce the structural prediction
`y_B`.

### 2. Semantic Evidence Enhancement Module

For each student-exercise pair, EASE-CD constructs:

- a **Student ID Card** containing the student profile and retrieved graph
  evidence;
- an **Exercise ID Card** containing the exercise profile, concept information,
  and retrieved graph evidence.

The two ID cards are sent to `glm-4-flash`, which returns the LLM diagnosis
`y_A`.

### 3. Adaptive Evidence Feedback

EASE-CD maintains learnable neighbor-selection probabilities. Evidence that
supports an accurate diagnosis receives a positive reward, while misleading
evidence receives a negative reward. Policy and entropy terms optimize the
retrieval behavior while preserving exploration.

### 4. Prediction Fusion and Optimization

The final response probability is obtained by fusing the two diagnostic
branches:

```text
y_hat = lambda * y_A + (1 - lambda) * y_B
```

Training uses binary cross-entropy together with optional AUC-ranking,
adaptive-neighbor policy, and entropy objectives.

## Project Structure

```text
EASE-CD/
├── EduCWO/
│   ├── model/                            # Model implementations
│   │   └── ease.py                       # Main EASE-CD model
│   ├── datatmp/                          # Dataset loading
│   ├── traintmp/                         # Training and grouped evaluation
│   └── evaltmp/                          # Evaluation metrics
│
├── scripts/
│   ├── data/                             # Dataset directory
│   └── run.py                            # Training entry point
│
├── confs/                                # Experiment configurations
├── utils/                                # Helper functions and callbacks
├── requirements.txt
└── README.md                             # Project description and usage guide
```

## Dataset Preparation

Datasets and generated logs are not included in this repository. Place a
processed dataset under:

```text
scripts/data/middata/<dataset>/
├── <dataset>-train.inter.csv
├── <dataset>-test.inter.csv
├── <dataset>-Q.csv
├── <dataset>-stu-idcard.csv
└── <dataset>-exer-idcard.csv
```

Required fields:

| File | Required fields |
| --- | --- |
| Train/test interactions | `stu_id:token`, `exer_id:token`, `label:float` |
| Q-matrix | `exer_id:token`, `cpt_seq:token_seq` |
| Student ID cards | student ID, `stu_idcard`, `stu_report` |
| Exercise ID cards | exercise ID, `exer_idcard`, `exer_report` |

## Installation

```bash
git clone https://github.com/CyberXie/EASE-CD.git
cd EASE-CD

conda create -n ease python=3.8 -y
conda activate ease
pip install -r requirements.txt
```

CUDA and PyTorch versions should be selected according to the server's GPU
driver when the pinned PyTorch build is not suitable.

## LLM Configuration

EASE-CD calls the official ZhipuAI API. Store API keys in environment
variables; do not write keys into source files.

One key:

```bash
export ZHIPUAI_API_KEY="your-key"
```

Multiple keys for parallel calls:

```bash
export ZHIPUAI_API_KEYS="key-1,key-2"
```

Keys may be separated by commas, semicolons, or spaces. LLM responses are
cached during execution to reduce repeated requests.

## Configuration

Edit:

```text
confs/exMatCons/assist-0910/ease.yaml
```

The default configuration includes:

| Setting | Default |
| --- | ---: |
| Epochs | 25 |
| Training batch size | 1024 |
| Evaluation batch size | 512 |
| Embedding dimension | 128 |
| GNN layers | 2 |
| Learning rate | 0.0001 |
| Early-stop metric | AUC |

## Training and Evaluation

Run from the `scripts` directory:

```bash
cd scripts
python run.py
```

The console reports:

- overall AUC, RMSE, and ACC;
- training losses and adaptive-neighbor statistics;
- grouped AUC, RMSE, and ACC based on each student's training interaction
  count.

The default interaction groups are left-closed and right-open:

```text
[0, 5), [5, 10), [10, 15), [15, 20)
```

They can be changed through `student_interaction_bins` in the YAML
configuration. `save_result_json: false` prints results directly without
creating `result.json`.

Training artifacts are written to `scripts/temp/` and moved to
`scripts/archive/` after successful completion. Both directories are ignored
by Git.

## Evaluation Metrics

- **AUC:** area under the ROC curve.
- **RMSE:** root mean square error between predicted probabilities and labels.
- **ACC:** accuracy using a probability threshold of 0.5.

## License

No license has been specified yet. Add a `LICENSE` file before redistributing
or reusing this project outside the repository.
