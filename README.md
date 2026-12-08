# tatrack v2: LSTM vs T-LSTM for trajectory gap filling (RM1 + RM2)

Clean rebuild. Plan and rules: [brief.md](brief.md). Decisions not fixed by the proposal: [DECISIONS.md](DECISIONS.md).

## Layout

```
configs/        all numbers and settings (YAML)
src/tatrack/    data, sim, motion, train, rm1, track, rm2, viz
prototype/      demo FE + BE (Phase G)
notebooks/      thin wrappers around the CLIs
tests/
reports/        generated reports (one folder per phase)
```

## Setup

```bash
pip install -r requirements.txt
python -m pytest
```

Dataset is expected under `dataset/` (UA-DETRAC XML, images, videos); it is not tracked.

## Phase A: data statistics

```bash
PYTHONPATH=src python -m tatrack.data.stats --config configs/data.yaml --out reports/phase_a
```

The split is checked against `splits.json` (hash and lists) and the annotation folders.
The test split is locked; it is read only with `--i-confirm-final-test` during final evaluation.
