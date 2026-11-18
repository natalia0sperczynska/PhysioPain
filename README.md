# PhysioPain

Analysis of the PhysioPain dataset: does declared pain (a McGill-style questionnaire) go together
with physiological signals recorded at the same session (NeuroSky EEG at 1 Hz and Empatica E4 wristband:
accelerometer, BVP, EDA, skin temperature)?

The project is a five-step pipeline. Every step reads the outputs of the previous steps from
`results/` and writes its own there; all thresholds and analysis choices live in `config/*.yaml`
and are fixed before the pain–physiology tests (rationale in `docs/`).

| Step | What it does | Code | Run | Output |
|---|---|---|---|---|
| 1. Audit | checks survey, files and recordings, finds copies, decides exclusions per modality | `audit/` | `python -m audit` | `results/audit/subjects.csv`, `findings.csv` |
| 2. Pain variables | McGill scoring (PRI, NWC, PPI) of the analysis sample | `survey/pain_variables.py`, `survey/survey_analysis.py` | `python -m survey.pain_variables` | `results/pain_variables.csv` |
| 3. Features | preprocessing, 60-s windows, one value per participant and feature | `signals/` | `python -m signals.feature_extraction` | `results/features.csv`, `feature_windows.csv` |
| 4. Covariates | potential confounders coded from the survey and the recordings | `survey/covariates.py` | `python -m survey.covariates` | `results/covariates.csv` |
| 5. Statistics | confirmatory / exploratory / sensitivity tests, ordinal model, CCA, moderation | `analysis/` | `notebooks/Statistical_Analysis.ipynb` | `results/analysis/*.csv` |
| Thesis figures | static PNG figures from the steps above | `thesis/figures.py` | `notebooks/Thesis_Figures.ipynb` | `results/figures/*.png` |

Run the steps in this order from the project root. `python -m audit --help` lists the audit options
(`--language en|tr`, `--out-dir DIR`, `--no-copies` to skip the slow copy search).

## Installation

Python 3.12. The results were computed with the exact library versions in `requirements-lock.txt`
(a `pip freeze` of the working environment). Reproduce it with:

```
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install --no-deps -r requirements-lock.txt
```

`--no-deps` is required: `neurokit2 0.2.13` declares `pandas<3`, but the analysis was run (and
validated by the tests) with `pandas 3.0.2`, so a normal dependency resolution fails. The lock file
already contains every transitive dependency, including the development tools and Sphinx.

`requirements.txt` lists the direct runtime dependencies (pinned, the same as `[project.dependencies]`
in `pyproject.toml`) and `requirements-dev.txt` adds the development tools. Keep all three files in
sync when a version changes, and re-run the full test suite: the golden-master tests show whether the
results moved.

## Data

The raw dataset is not part of the repository. Place it at `PhysioPainDataset/PhysioPain_Dataset`
(or change `BASE_DATASET_DIR` in `utilis/definitions.py`):

```
EEG DATA/RAW EEG DATA (1Hz)/Categorical/<category>/Sxxx.csv   + All/Sxxx.csv
WATCH DATA/RAW WATCH DATA/Categorical/<category>/Sxxx.zip     + All/Sxxx.zip
SURVEY_DATA/survey_answers_<en|tr>.xlsx
```

A participant's category is their folder in `Categorical/`; `All/` is read only for participants
without a category folder.

## Using the code from notebooks or scripts

```python
from utilis import load_survey, load_eeg_raw, load_eeg_raw_group, load_watch_raw, load_watch_raw_group

survey = load_survey("en")
eeg = load_eeg_raw("S012")                           # one participant
headache = load_eeg_raw_group("headache")            # one category, with subject_id and pain_type
eda = load_watch_raw("S012", signal="EDA")           # one E4 sensor at its native rate (fs in eda.attrs)
sensors = load_watch_raw("S012")                     # dict: ACC, BVP, EDA, TEMP

from audit.exclusions import drop_excluded           # after `python -m audit`
eeg_kept = drop_excluded(load_eeg_raw_group("headache"), "eeg")
```

Project layout:

| Folder | Contents |
|---|---|
| `utilis/` | constants, paths and enums (`definitions.py`), config types, dataset and config loaders |
| `audit/`, `signals/`, `survey/`, `analysis/`, `thesis/` | the pipeline steps (see the table above) |
| `config/` | `config_signals.yaml` (quality, checks, exclusions, features), `config_survey.yaml` (columns, scoring, covariates), `config_analysis.yaml` (hypotheses, families, bootstrap) |
| `notebooks/` | `Audit_Results` (step 1), `Survey_Overview`, `Survey_Analysis` (survey, step 2), `Signal_Features`, `EDA_Signals` (step 3), `Covariates` (step 4), `Statistical_Analysis` (step 5), `Thesis_Figures` |
| `results/` | outputs of every step (also the reference snapshots of the golden-master tests) |
| `docs/` | `METHODOLOGY.md` (audit), `SURVEY.md`, `FEATURES.md`, `COVARIATES.md`, `ANALYSIS.md`, Sphinx sources in `docs/sphinx/`, `pipeline_flowchart.drawio` |
| `tests/` | unit, characterization and golden-master tests; `tests/golden/` holds table snapshots |
| `scripts/` | `smoke_check.py` (see below) |

## Tests and checks

```
pytest                              # everything (~3-4 min with the dataset)
pytest -m "not dataset"             # only tests on synthetic data / saved results (~10 s, no dataset needed)
pytest -m "not slow"                # skip the pipeline re-runs
pytest -m dataset tests/test_golden.py   # golden masters only
ruff check . && ruff format --check .
mypy
```

Markers: `dataset` tests read the raw data and are skipped automatically when
`PhysioPainDataset/` is missing; `slow` tests re-run whole pipeline steps. The golden-master tests
(`tests/test_golden.py`) re-run every step and compare the output with the CSV files in `results/`
(non-float columns exactly, floats with `rtol=1e-9`): a failure means the code changed the results.
Do not regenerate `results/` to make them pass unless the change of results is intended.

### Notebook and documentation smoke check

```
python scripts/smoke_check.py --allow-fail Thesis_Figures.ipynb
```

executes every notebook and builds the Sphinx docs on a throwaway copy of the project (in a temp
folder), so the files in `notebooks/` and `results/` are never modified. `Thesis_Figures.ipynb`
currently fails in its last cell because `docs/diagrams/data_flow.png` and `result_logic.png` do not
exist; every figure before it is produced.

## Documentation

The methods are described in `docs/*.md`. Build the Sphinx site (API reference and methods) with

```
python -m sphinx -b html docs/sphinx docs/sphinx/_build/html
```
