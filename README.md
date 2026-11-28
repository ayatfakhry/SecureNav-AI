# SecureNav-AI

Detection of GNSS spoofing, jamming and drift with machine learning, on simulated GNSS measurements: simulators for three attack types and environmental drift, feature extraction, and Random Forest, SVM and MLP classifiers.

## Contents
Layout: `src/` modules, `scripts/run_detection.py`, `tests/`, `results/`.
`gnss_simulator.py`; `spoofing_simulator.py` (meaconing, false position, gradual drag-off); `jamming_simulator.py`; `drift_simulator.py` (multipath, ionosphere, troposphere, clock, urban canyon); `feature_extraction.py`; `model_training.py`; `anomaly_detection.py`; `evaluation.py`; `run_detection.py`, `main.py`; `test_securenav.py`; reports `report_random_forest.txt`, `report_svm.txt`.

## Run
```
pip install -r requirements.txt
python main.py
python -m pytest
```
51 tests pass.

## Limits
Both the attacks and the data are simulated by the same code that the classifiers are tested on, so the very high scores in the reports (Random Forest accuracy 0.9994) show that the simulated classes are separable, not that real attacks would be detected. Not tested on recorded GNSS data.

Licence: MIT.
