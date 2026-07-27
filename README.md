# SESR

SESR is a semantic-evidence search and reinforcement framework for cognitive diagnosis.

## Data layout

The repository does not include datasets or generated logs. Put one dataset under:

```text
scripts/data/middata/<dataset>/
├── <dataset>-train.inter.csv
├── <dataset>-test.inter.csv
├── <dataset>-Q.csv
├── <dataset>-stu-idcard.csv
└── <dataset>-exer-idcard.csv
```

Interaction files must contain `stu_id:token`, `exer_id:token`, and
`label:float`. The Q-matrix file must contain `exer_id:token` and
`cpt_seq:token_seq`. ID-card files must provide student/exercise IDs,
embedding columns (`stu_idcard` or `exer_idcard`), and report columns
(`stu_report` or `exer_report`).

## Configuration

Edit:

```text
confs/exMatCons/assist-0910/sesr.yaml
```

Set the dataset name and training hyperparameters. Configure the Zhipu API
through environment variables; API keys are never stored in source code:

```bash
export ZHIPUAI_API_KEY="your-key"
```

Multiple keys may be separated by commas, semicolons, or spaces:

```bash
export ZHIPUAI_API_KEYS="key-1,key-2"
```

## Run

```bash
cd scripts
python run.py
```

Training artifacts are written to `scripts/temp/` and moved to
`scripts/archive/` after successful completion. Both directories are ignored
by version control.
