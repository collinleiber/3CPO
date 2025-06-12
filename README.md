# 3CPO

Poisson Subspace Clustering: Focusing on the Essentials in Count Data

## Install Requirements

To install the requirements do the following:

`pip install numpy`

`pip install git+https://github.com/collinleiber/ClustPy.git`

## Datasets

The used datasets are available here:
- Wholesales: https://archive.ics.uci.edu/dataset/292/wholesale+customers
- SportA: https://archive.ics.uci.edu/dataset/450/sports+articles+for+objectivity+analysis
- Optdigits: https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits
- WebKB: https://www.cs.cmu.edu/~webkb/
- Reuters: https://archive.ics.uci.edu/dataset/137/reuters+21578+text+categorization+collection
- 20NewsG: https://archive.ics.uci.edu/dataset/113/twenty+newsgroups (https://scikit-learn.org/0.19/datasets/twenty_newsgroups.html)
- GeneExp: https://archive.ics.uci.edu/dataset/401/gene+expression+cancer+rna+seq

## Experiments

You can test 3CPO manually by testing on some dataset.
```python
from threecpo import ThreeCPO

X, L = load_some_dataset() # Replace by actual dataset
n_clusters = len(np.unique(L))
threeCPO = ThreeCPO(n_clusters=n_clusters)
threeCPO.fit(X)
```

Our results and executions can be found in the **threecpo_run.ipynb** file.

Alternatively, you can directly run each of the experiments manually. The methods include the whole pipeline (loading datasets, running algorithms, evaluation).
```python
from threecpo import experiment_table, experiment_text_data, experiment_ablations, experiment_initializations, experiment_robustness_amount_noise_columns, experiment_robustness_maximum_noise_value, experiment_runtime_rows, experiment_runtime_columns, experiment_estiamte_k, load_synth_data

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