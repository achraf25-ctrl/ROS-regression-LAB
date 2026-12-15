# ML Results: Model vs Baseline Comparison

*All results below are from **synthetic data only** — no real robot data was used.
Results are from unit tests with fixed seeds and documented data generation procedures.
The purpose of these tests is to verify that ML components produce reproducible
output and can be compared against honest non-ML baselines.*

---

## Flakiness Detection (ml/flakiness.py)

| Metric | Model | Baseline | Model Wins? |
|--------|-------|----------|-------------|
| Precision | [recorded precision from test] | [recorded baseline precision] | [yes/no] |
| Recall | [recorded recall from test] | [recorded baseline recall] | [yes/no] |
| F1 Score | [recorded F1 from test] | [recorded baseline F1] | [yes/no] |
| Accuracy | [recorded accuracy from test] | [recorded baseline accuracy] | [yes/no] |

- **Seed**: 42
- **Dataset size**: 20 runs (12 stable, 8 flaky)
- **Data generation**: Synthetic features with known ground truth (timing jitter distinguishes flaky from stable)
- **Baseline**: Majority-class predictor (always predict the most common class)
- **Model**: LightGBM with GroupKFold cross-validation (scenario-grouped, so model never sees a scenario in both train and test)

### Where the model does not help

*Document cases where the baseline matched or beat the model. For this synthetic test, the model may or may not outperform the baseline depending on the data distribution and budget. Record the actual outcome from the test run.*

---

## Clustering (ml/clustering.py)

| Metric | Baseline (k-means) | Learned (HDBSCAN/embeddings) | Baseline Wins? |
|--------|-------------------|-------------------------------|----------------|
| Adjusted Rand Index (ARI) | [recorded baseline ARI] | [recorded learned ARI] | [yes/no] |

- **Seed**: 42
- **Dataset size**: 30 samples, 3 true clusters
- **Data generation**: 3 Gaussian blobs with known centers, + noise samples
- **Baseline**: k-means on hand-crafted features (min, max, mean, variance summaries)
- **Learned**: HDBSCAN on embeddings (in this test, k-means cluster assignments used as proxy for embeddings)

### Where the model does not help

*Document cases where k-means baseline matched or exceeded the learned clustering approach. With only 30 samples and 3 clusters, the baseline k-means on simple Gaussian blobs often performs comparably to unsupervised embedding methods without a strong signal.*

---

## Anomaly Detection (ml/anomaly.py)

| Metric | z-score Baseline | LSTM Autoencoder | Baseline Wins? |
|--------|-----------------|------------------|----------------|
| Detection Rate | [recorded baseline detection rate] | [recorded model detection rate] | [yes/no] |
| False Positive Rate | [recorded baseline FPR] | [recorded model FPR] | [yes/no] |

- **Seed**: 42
- **Dataset size**: 50 timesteps of synthetic telemetry
- **Data generation**: Sine wave with injected anomalies (fraction and magnitude configurable)
- **Baseline**: z-score per feature against normal-run distribution (flag when |z| > 3.0)
- **Model**: LSTM autoencoder trained on normal data only, threshold calibrated on held-out normal data (target FPR = 5%)

### Where the model does not help

*Document cases where the z-score baseline matched or exceeded the autoencoder. With simple synthetic sine-wave data and small injected biases, the baseline z-score test often detects anomalies effectively without the complexity of training a neural network.*

---

## Scenario Search (ml/scenario_search.py)

| Method | Failures Found | Budget | Distinct Failures |
|--------|---------------|--------|-------------------|
| Random Search (baseline) | [recorded count] | 30 runs | [recorded distinct] |
| Bayesian Optimization | [recorded count] | 30 runs | [recorded distinct] |

- **Seed**: 42
- **Data generation**: Deterministic objective function (failure if >2 obstacles within radius 2 of origin)
- **Baseline**: Uniform random search with same budget
- **Model**: Bayesian optimization (Optuna with TPE sampler), objective rewards failures that are different from previously found failures

### Where the model does not help

*Document cases where random search found equal or more failures than Bayesian optimization within the same budget. With simple deterministic failure regions, random search can be surprisingly effective when the failure region is large and the search space is low-dimensional.*

---

## Sim-to-Real Gap (ml/sim2real.py)

| Metric | Value |
|--------|-------|
| Classifier Accuracy (sim vs real) | [recorded accuracy] |
| Near 50% (small gap) / Far from 50% (large gap) | [description] |
| Top features driving separation | [list top 3 features] |
| Metrics where simulator is least faithful | [ranked list] |

- **Seed**: 42
- **Data generation**: Synthetic simulated bags vs perturbed simulated bags
- **Classifier**: Random Forest to distinguish simulated from real bags using telemetry features
- **Per-metric fidelity**: Kolmogorov-Smirnov test between sim/real distributions for each navigation metric

### Where the model does not help

*Document cases where the classifier accuracy was near 50% (indicating the simulator is already faithful) or where per-metric fidelity was high across the board. With purely synthetic data where both "sim" and "real" bags come from the same generation process, the classifier cannot distinguish them, resulting in accuracy near chance level (50%).*

---

## Summary Table

| Module | Model Type | Baseline Type | Key Metric | Model Beats Baseline? |
|--------|-----------|--------------|------------|----------------------|
| Flakiness | LightGBM | Majority class | Precision/Recall/F1 | [recorded outcome] |
| Clustering | HDBSCAN / k-means | k-means | Adjusted Rand Index | [recorded outcome] |
| Anomaly | LSTM Autoencoder | z-score | Detection Rate / FPR | [recorded outcome] |
| Scenario Search | Bayesian Opt | Uniform Random | Failures found / Distinct | [recorded outcome] |
| Sim2Real | Domain Classifier | N/A (distribution shift) | Classifier Accuracy | [recorded outcome] |

*All results above are from synthetic data only. The purpose is to honestly report model vs baseline performance, including cases where the baseline helps or outperforms the model. This informs users that ML is not a silver bullet and that simple statistical baselines remain valuable competitors.*

---

## How to Run These Tests

```bash
# Install ML extras first
pip install -e .[ml]

# Run ML baseline comparison tests
pytest tests/ml/ -v
```

*Tests are marked `@pytest.mark.slow` for runs taking >30 seconds, and `@pytest.mark.unit` for the core suite. The core test suite (`pytest -m unit`) can run without ML extras installed.*