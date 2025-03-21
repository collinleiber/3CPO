# 3CPO

Poisson Subspace Clustering: Focusing on the Essentials in Count Data

## Experiments

You can test 3CPO manually by testing on some dataset.
```python
from threecpo import ThreeCPO

X, L = load_some_dataset()
threeCPO = ThreeCPO(n_clusters=10)
threeCPO.fit(X)
```

Alternatively, you can directly run one of the experiments, containing the whole pipeline (loading datasets, running algorithms, evaluation).
```python
from threecpo import experiment_table, experiment_tfidf, experiment_ablations, experiment_robustness_number_noise_columns, experiment_robustness_maximum_noise_value, experiment_estiamte_k, experiment_runtime

experiment_table()
experiment_tfidf()
experiment_ablations()
experiment_robustness_number_noise_columns()
experiment_robustness_maximum_noise_value()
experiment_estiamte_k()
experiment_runtime()
```