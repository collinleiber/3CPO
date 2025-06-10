# 3CPO

Poisson Subspace Clustering: Focusing on the Essentials in Count Data

## Install Requirements

To install the requirements do the following:

`pip install numpy`

`pip install git+https://github.com/collinleiber/ClustPy.git`

## Experiments

You can test 3CPO manually by testing on some dataset.
```python
from threecpo import ThreeCPO

X, L = load_some_dataset()
threeCPO = ThreeCPO(n_clusters=10)
threeCPO.fit(X)
```

Our results and executions can be found in the **threecpo_run.ipynb** file.

Alternatively, you can directly run one of the experiments, containing the whole pipeline (loading datasets, running algorithms, evaluation).
```python
from threecpo import experiment_table, experiment_text_data, experiment_ablations, 
experiment_initializations, experiment_robustness_amount_noise_columns, experiment_robustness_maximum_noise_value, experiment_runtime_rows, experiment_runtime_columns, experiment_estiamte_k, load_synth_data

experiment_table()
experiment_text_data()
experiment_ablations()
experiment_initializations()
experiment_robustness_amount_noise_columns()
experiment_robustness_maximum_noise_value()
experiment_runtime_rows()
experiment_runtime_columns()
X, L = load_synth_data(return_X_y=True)
experiment_estimate_k(X, L)
```