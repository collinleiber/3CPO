import numpy as np
from sklearn.preprocessing import normalize
from clustpy.utils import EvaluationAlgorithm, EvaluationDataset, EvaluationMetric, evaluate_multiple_datasets, plot_image
from clustpy.metrics import ConfusionMatrix, purity
from sklearn.metrics import normalized_mutual_info_score as nmi, adjusted_rand_score as ari, silhouette_score as sil
import matplotlib.pyplot as plt
import time
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from threecpo import ThreeCPO
from competitors import PoissonC, PoissonL, SphericalKMeans
from datasets import load_synth_data, load_sport_articles, load_wholesale_customers, load_optdigits, load_webkb, load_reuters21578, load_newsgroups, load_gene_expression_cancer_rna_seq, load_bbc_news_summaries, load_bbc_sports, load_human_dendritic_cells, load_mouse_cell_atlas
from clustpy.partition.xmeans import _bic_score
from coclustering.coclust_ELBMcem import CoclustELBMcem
from coclustering.coclust_SELBMcem import CoclustSELBMcem
from coclustering.coclust_package import CoclustInfo, CoclustMod, CoclustSpecMod
from coclustering.coclust_taucc import TauCC
from matplotlib.lines import Line2D
from kneed import KneeLocator

"""
=======
Metrics
=======
"""

def acc(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    if -1 in labels_pred:
        labels_pred = labels_pred.copy()
        labels_pred[labels_pred == -1] = labels_pred.max() + 1
    if -1 in labels_true:
        labels_true = labels_true.copy()
        labels_true[labels_true == -1] = labels_true.max() + 1
    max_label = int(max(labels_pred.max(), labels_true.max()) + 1)
    match_matrix = np.zeros((max_label, max_label), dtype=np.int64)
    for i in range(labels_true.shape[0]):
        match_matrix[int(labels_true[i]), int(labels_pred[i])] -= 1
    indices = linear_sum_assignment(match_matrix)
    acc = -np.sum(match_matrix[indices]) / labels_pred.size
    return acc


def _metric_wo_outliers(labels_true: np.ndarray, labels_pred: np.ndarray, metric):
    labels_pred = labels_pred.copy()
    labels_true = labels_true.copy()
    is_not_outlier = (labels_pred != -1)
    labels_true = labels_true[is_not_outlier]
    labels_pred = labels_pred[is_not_outlier]
    return metric(labels_true, labels_pred)


def acc_wo_outliers(labels_true: np.ndarray, labels_pred: np.ndarray):
    return _metric_wo_outliers(labels_true, labels_pred, acc)


def ari_wo_outliers(labels_true: np.ndarray, labels_pred: np.ndarray):
    return _metric_wo_outliers(labels_true, labels_pred, ari)


def nmi_wo_outliers(labels_true: np.ndarray, labels_pred: np.ndarray):
    return _metric_wo_outliers(labels_true, labels_pred, nmi)


def metric_n_outliers(labels_true, labels_pred):
    return (labels_pred == -1).sum()


def metric_n_iter(X, labels_true, labels_pred, algorithm_obj):
    if hasattr(algorithm_obj, "n_iter_"):
        return algorithm_obj.n_iter_
    else:
        return -1


def metric_n_features(X, labels_true, labels_pred, algorithm_obj):
    if hasattr(algorithm_obj, "c_one_"):
        return algorithm_obj.c_one_.sum()
    elif hasattr(algorithm_obj, "m_"):
        return algorithm_obj.m_
    else:
        return -1


def metric_n_iter(X, labels_true, labels_pred, algorithm_obj):
    if hasattr(algorithm_obj, "n_iter_"):
        return algorithm_obj.n_iter_
    else:
        return -1


def metric_n_features(X, labels_true, labels_pred, algorithm_obj):
    if hasattr(algorithm_obj, "c_one_"):
        return algorithm_obj.c_one_.sum()
    else:
        return -1


def _export_legend(ax1, ax2=None, save_path=None):
    # 1. Collect handles and labels from both axes
    handles1, labels1 = ax1.get_legend_handles_labels()
    if ax2 is not None:
        handles2, labels2 = ax2.get_legend_handles_labels()
        # 2. Combine and deduplicate (using a dictionary to keep order)
        by_label = dict(zip(labels1 + labels2, handles1 + handles2))
    else:
        by_label = dict(zip(labels1 , handles1 ))
    # 3. Create a new figure for the legend
    fig_leg = plt.figure(figsize=(3, 5)) # Adjust size as needed
    ax_leg = fig_leg.add_subplot(111)
    # 4. Add the legend to the new figure
    # ncol=1 for a vertical list, or more for a horizontal grid
    legend = ax_leg.legend(by_label.values(), by_label.keys(), loc='center', frameon=False, fontsize=12)
    # 5. Hide the axes of the legend figure
    ax_leg.axis('off')
    # 6. Save the legend file (bbox_inches='tight' removes white space)
    if save_path is not None:
        fig_leg.savefig(save_path + "_legend.pdf", bbox_inches='tight')


"""
===============
Transformations
===============
"""


def transform_uni_length(X):
    X_uni_row = normalize(X)
    return X_uni_row


def transform_row_standardize(X):
    X_std = X.std(1)
    X_std[X_std == 0] = 1
    X_z_score_row = (X - X.mean(1).reshape(-1,1)) / X_std.reshape(-1,1)
    return X_z_score_row


def transform_row_min_max(X):
    X_min = X.min(1)
    X_range = X.max(1) - X_min
    X_range[X_range == 0] = 1
    X_min_max_row = (X - X_min.reshape(-1,1)) / X_range.reshape(-1,1)
    return X_min_max_row


def transform_rf(X):
    X_row_sums = X.sum(axis=1)
    X_row_sums[X_row_sums == 0] = 1
    X_rf = X / X_row_sums.reshape(-1, 1)
    return X_rf


def transform_rca(X):
    X = X.astype(float)
    X_row_sums = X.sum(axis=1)
    X_column_sums = X.sum(axis=0)
    X_total_sums = np.sum(X_column_sums)
    matrix_prod = (X_row_sums.reshape(-1,1) @ X_column_sums.reshape(1,-1))
    matrix_prod[matrix_prod == 0] = 1e-10
    X_rca = (X * X_total_sums) / matrix_prod
    return X_rca


def bm25(X, k=1.5, b=0.75):
    #tfidf_trans = TfidfTransformer(smooth_idf=False)
    #tfidf_trans.fit(X)
    #idf = tfidf_trans.idf_
    n_documents_with_q = (X > 0).sum(0)
    idf = np.log((X.shape[0] - n_documents_with_q + 0.5) / (n_documents_with_q + 0.5) + 1)
    length_D = X.sum(1)
    bm25 = X * (k + 1) / (X + k * (1 - b + b * length_D.reshape((-1, 1)) / length_D.mean()))
    bm25 = bm25 * idf.reshape((1, -1))
    return bm25


"""
===========
Experiments
===========
"""


def experiment_table():
    metrics = [EvaluationMetric("ACC", acc), EvaluationMetric("NMI", nmi), EvaluationMetric("ARI", ari), EvaluationMetric("iterations", metric_n_iter, metric_type="custom"), 
               EvaluationMetric("|C_1|", metric_n_features, metric_type="custom")]
    datasets = [EvaluationDataset("Synth", load_synth_data),
                EvaluationDataset("Wholesales", load_wholesale_customers),
                EvaluationDataset("SportA", load_sport_articles),
                EvaluationDataset("Optdigits", load_optdigits),
                EvaluationDataset("BBCSports", load_bbc_sports),
                EvaluationDataset("BBCNews", load_bbc_news_summaries),
                EvaluationDataset("WebKB", load_webkb),
                EvaluationDataset("Reuters", load_reuters21578),
                EvaluationDataset("20NewsG", load_newsgroups),
                EvaluationDataset("MouseAtlas", load_mouse_cell_atlas),
                EvaluationDataset("GeneExp", load_gene_expression_cancer_rna_seq),
                EvaluationDataset("HDendritic", load_human_dendritic_cells)]
    algorithms =[EvaluationAlgorithm("3CPO", ThreeCPO, params={"n_clusters":None, "n_init":10}),
                EvaluationAlgorithm("PoissonL", PoissonL, params={"n_clusters":None, "n_init":10}),
                EvaluationAlgorithm("PoissonC", PoissonC, params={"n_clusters":None, "n_init":10}),
                EvaluationAlgorithm("SKM", SphericalKMeans, params={"n_clusters":None, "n_init":10}),
                EvaluationAlgorithm("KM", KMeans, params={"n_clusters":None, "n_init":10}),
                EvaluationAlgorithm("STD+KM", KMeans, params={"n_clusters":None, "n_init":10}, preprocess_methods=transform_row_standardize),
                EvaluationAlgorithm("MM+KM", KMeans, params={"n_clusters":None, "n_init":10}, preprocess_methods=transform_row_min_max),
                EvaluationAlgorithm("RF+KM", KMeans, params={"n_clusters":None, "n_init":10}, preprocess_methods=transform_rf),
                EvaluationAlgorithm("RCA+KM", KMeans, params={"n_clusters":None, "n_init":10}, preprocess_methods=transform_rca)
                ]
    df_results = evaluate_multiple_datasets(datasets, algorithms, metrics, 10, (np.mean, np.std), save_path="3cpo_results/experiment_table.csv", save_intermediate_results=True, random_state=1)
    return df_results


def experiment_text_data():
    metrics = [EvaluationMetric("ACC", acc), EvaluationMetric("NMI", nmi), EvaluationMetric("ARI", ari), EvaluationMetric("iterations", metric_n_iter, metric_type="custom")]
    datasets = [EvaluationDataset("BBCSports+TF-IDF", load_bbc_sports, data_loader_params={"use_tfidf":True}),
                EvaluationDataset("BBCNews+TF-IDF", load_bbc_news_summaries, data_loader_params={"use_tfidf":True}),
                EvaluationDataset("WebKB+TF-IDF", load_webkb, data_loader_params={"use_tfidf":True}),
                EvaluationDataset("Reuters+TF-IDF", load_reuters21578, data_loader_params={"use_tfidf":True}),
                EvaluationDataset("20NewsG+TF-IDF", load_newsgroups, data_loader_params={"use_tfidf":True}),
                EvaluationDataset("BBCSports+BM25", load_bbc_sports, data_loader_params={"use_tfidf":False}, preprocess_methods=bm25),
                EvaluationDataset("BBCNews+BM25", load_bbc_news_summaries, data_loader_params={"use_tfidf":False}, preprocess_methods=bm25),
                EvaluationDataset("WebKB+BM25", load_webkb, data_loader_params={"use_tfidf":False}, preprocess_methods=bm25),
                EvaluationDataset("Reuters+BM25", load_reuters21578, data_loader_params={"use_tfidf":False}, preprocess_methods=bm25),
                EvaluationDataset("20NewsG+BM25", load_newsgroups, data_loader_params={"use_tfidf":False}, preprocess_methods=bm25)
    ]
    algorithms =[EvaluationAlgorithm("KM", KMeans, params={"n_clusters":None, "n_init":10}),
                EvaluationAlgorithm("SKM", SphericalKMeans, params={"n_clusters":None, "n_init":10})]
    df_results = evaluate_multiple_datasets(datasets, algorithms, metrics, 10, (np.mean, np.std), save_path="3cpo_results/experiment_text_data.csv", save_intermediate_results=True, random_state=1)
    return df_results


def experiment_ablations():
    metrics = [EvaluationMetric("ACC", acc), EvaluationMetric("NMI", nmi), EvaluationMetric("ARI", ari), EvaluationMetric("iterations", metric_n_iter, metric_type="custom"), 
               EvaluationMetric("|C_1|", metric_n_features, metric_type="custom")]
    datasets = [EvaluationDataset("Synth", load_synth_data),
                EvaluationDataset("Wholesales", load_wholesale_customers),
                EvaluationDataset("SportA", load_sport_articles),
                EvaluationDataset("Optdigits", load_optdigits),
                EvaluationDataset("BBCSports", load_bbc_sports),
                EvaluationDataset("BBCNews", load_bbc_news_summaries),
                EvaluationDataset("WebKB", load_webkb),
                EvaluationDataset("Reuters", load_reuters21578),
                EvaluationDataset("20NewsG", load_newsgroups),
                EvaluationDataset("MouseAtlas", load_mouse_cell_atlas),
                EvaluationDataset("GeneExp", load_gene_expression_cancer_rna_seq),
                EvaluationDataset("HDendritic", load_human_dendritic_cells)]
    algorithms =[EvaluationAlgorithm("3CPO", ThreeCPO, params={"n_clusters":None, "n_init":10}),
                EvaluationAlgorithm("3CPO_wo_c_minus", ThreeCPO, params={"n_clusters":None, "n_init":10, "ignore_c_minus":True}),
                EvaluationAlgorithm("3CPO_wo_c_zero", ThreeCPO, params={"n_clusters":None, "n_init":10, "ignore_c_zero":True}),
                EvaluationAlgorithm("3CPO_wo_bias", ThreeCPO, params={"n_clusters":None, "n_init":10, "column_bias_type":"none"}),
                EvaluationAlgorithm("3CPO_w_bic_bias", ThreeCPO, params={"n_clusters":None, "n_init":10, "column_bias_type":"bic"})]
    df_results = evaluate_multiple_datasets(datasets, algorithms, metrics, 10, (np.mean, np.std), save_path="3cpo_results/experiment_ablations.csv", save_intermediate_results=True, random_state=1)
    return df_results


def experiment_outliers():
    metrics = [EvaluationMetric("ACC", acc), EvaluationMetric("NMI", nmi), EvaluationMetric("ARI", ari), 
               EvaluationMetric("ACC_wo_outliers", acc_wo_outliers), EvaluationMetric("NMI_wo_outliers", nmi_wo_outliers), EvaluationMetric("ARI_wo_outliers", ari_wo_outliers), 
               EvaluationMetric("|O|", metric_n_outliers), 
               EvaluationMetric("iterations", metric_n_iter, metric_type="custom"), 
               EvaluationMetric("|C_1|", metric_n_features, metric_type="custom")]
    datasets = [EvaluationDataset("Synth", load_synth_data),
                EvaluationDataset("Wholesales", load_wholesale_customers),
                EvaluationDataset("SportA", load_sport_articles),
                EvaluationDataset("Optdigits", load_optdigits),
                EvaluationDataset("BBCSports", load_bbc_sports),
                EvaluationDataset("BBCNews", load_bbc_news_summaries),
                EvaluationDataset("WebKB", load_webkb),
                EvaluationDataset("Reuters", load_reuters21578),
                EvaluationDataset("20NewsG", load_newsgroups),
                EvaluationDataset("MouseAtlas", load_mouse_cell_atlas),
                EvaluationDataset("GeneExp", load_gene_expression_cancer_rna_seq),
                EvaluationDataset("HDendritic", load_human_dendritic_cells)
                ]
    algorithms =[EvaluationAlgorithm("3CPO", ThreeCPO, params={"n_clusters": None, "n_init":10, "outliers": True})]
    df_results = evaluate_multiple_datasets(datasets, algorithms, metrics, 10, (np.mean, np.std), save_path="3cpo_results/experiment_outliers.csv", save_intermediate_results=True, random_state=1)
    return df_results


def experiment_initializations_threecpo():
    metrics = [EvaluationMetric("ACC", acc), EvaluationMetric("NMI", nmi), EvaluationMetric("ARI", ari), EvaluationMetric("iterations", metric_n_iter, metric_type="custom"), 
               EvaluationMetric("|C_1|", metric_n_features, metric_type="custom")]
    datasets = [EvaluationDataset("Synth", load_synth_data),
                EvaluationDataset("Wholesales", load_wholesale_customers),
                EvaluationDataset("SportA", load_sport_articles),
                EvaluationDataset("Optdigits", load_optdigits),
                EvaluationDataset("BBCSports", load_bbc_sports),
                EvaluationDataset("BBCNews", load_bbc_news_summaries),
                EvaluationDataset("WebKB", load_webkb),
                EvaluationDataset("Reuters", load_reuters21578),
                EvaluationDataset("20NewsG", load_newsgroups),
                EvaluationDataset("MouseAtlas", load_mouse_cell_atlas),
                EvaluationDataset("GeneExp", load_gene_expression_cancer_rna_seq),
                EvaluationDataset("HDendritic", load_human_dendritic_cells)
                ]
    algorithms =[EvaluationAlgorithm("3CPO_poisson++", ThreeCPO, params={"n_clusters":None, "n_init":10, "init_strat_rows": "poisson++"}),
                 EvaluationAlgorithm("3CPO_random", ThreeCPO, params={"n_clusters":None, "n_init":10, "init_strat_rows": "random"}),
                 EvaluationAlgorithm("3CPO_random-centers", ThreeCPO, params={"n_clusters":None, "n_init":10, "init_strat_rows": "random-centers"}),
                 EvaluationAlgorithm("3CPO_kmeans++", ThreeCPO, params={"n_clusters":None, "n_init":10, "init_strat_rows": "kmeans++"}),
                 EvaluationAlgorithm("3CPO_kmeans_full", ThreeCPO, params={"n_clusters":None, "n_init":10, "init_strat_rows": "kmeans"}),
                 EvaluationAlgorithm("3CPO_RF+kmeans++", ThreeCPO, params={"n_clusters":None, "n_init":10, "init_strat_rows": "rf+kmeans++"}),
                 EvaluationAlgorithm("3CPO_RF+kmeans_full", ThreeCPO, params={"n_clusters":None, "n_init":10, "init_strat_rows": "rf+kmeans"})]
    df_results = evaluate_multiple_datasets(datasets, algorithms, metrics, 10, (np.mean, np.std), save_path="3cpo_results/experiment_initializations_threecpo.csv", save_intermediate_results=True, random_state=1)
    return df_results


def experiment_column_initializations_threecpo():
    metrics = [EvaluationMetric("ACC", acc), EvaluationMetric("NMI", nmi), EvaluationMetric("ARI", ari), EvaluationMetric("iterations", metric_n_iter, metric_type="custom"), 
               EvaluationMetric("|C_1|", metric_n_features, metric_type="custom")]
    datasets = [EvaluationDataset("Synth", load_synth_data),
                EvaluationDataset("Wholesales", load_wholesale_customers),
                EvaluationDataset("SportA", load_sport_articles),
                EvaluationDataset("Optdigits", load_optdigits),
                EvaluationDataset("BBCSports", load_bbc_sports),
                EvaluationDataset("BBCNews", load_bbc_news_summaries),
                EvaluationDataset("WebKB", load_webkb),
                EvaluationDataset("Reuters", load_reuters21578),
                EvaluationDataset("20NewsG", load_newsgroups),
                EvaluationDataset("MouseAtlas", load_mouse_cell_atlas),
                EvaluationDataset("GeneExp", load_gene_expression_cancer_rna_seq),
                EvaluationDataset("HDendritic", load_human_dendritic_cells)
                ]
    algorithms =[EvaluationAlgorithm("3CPO_strategy", ThreeCPO, params={"n_clusters":None, "n_init":10, "init_strat_columns":"strategy"}),
                 EvaluationAlgorithm("3CPO_random", ThreeCPO, params={"n_clusters":None, "n_init":10, "init_strat_columns":"random"}),
                 EvaluationAlgorithm("3CPO_none", ThreeCPO, params={"n_clusters":None, "n_init":10, "init_strat_columns":"none"})
                 ]
    df_results = evaluate_multiple_datasets(datasets, algorithms, metrics, 10, (np.mean, np.std), save_path="3cpo_results/experiment_column_initializations_threecpo.csv", save_intermediate_results=True, random_state=1)
    return df_results


def experiment_initializations_poissonl_poissonc():
    metrics = [EvaluationMetric("ACC", acc), EvaluationMetric("NMI", nmi), EvaluationMetric("ARI", ari), EvaluationMetric("iterations", metric_n_iter, metric_type="custom")]
    datasets = [EvaluationDataset("Synth", load_synth_data),
                EvaluationDataset("Wholesales", load_wholesale_customers),
                EvaluationDataset("SportA", load_sport_articles),
                EvaluationDataset("Optdigits", load_optdigits),
                EvaluationDataset("BBCSports", load_bbc_sports),
                EvaluationDataset("BBCNews", load_bbc_news_summaries),
                EvaluationDataset("WebKB", load_webkb),
                EvaluationDataset("Reuters", load_reuters21578),
                EvaluationDataset("20NewsG", load_newsgroups),
                EvaluationDataset("MouseAtlas", load_mouse_cell_atlas),
                EvaluationDataset("GeneExp", load_gene_expression_cancer_rna_seq),
                EvaluationDataset("HDendritic", load_human_dendritic_cells)]
    algorithms =[EvaluationAlgorithm("PoissonL_poisson++", PoissonL, params={"n_clusters":None, "n_init":10, "init_strat": "poisson++"}),
                 EvaluationAlgorithm("PoissonL_random", PoissonL, params={"n_clusters":None, "n_init":10, "init_strat": "random"}),
                 EvaluationAlgorithm("PoissonL_random-centers", PoissonL, params={"n_clusters":None, "n_init":10, "init_strat": "random-centers"}),
                 EvaluationAlgorithm("PoissonL_kmeans++", PoissonL, params={"n_clusters":None, "n_init":10, "init_strat": "kmeans++"}),
                 EvaluationAlgorithm("PoissonL_kmeans_full", PoissonL, params={"n_clusters":None, "n_init":10, "init_strat": "kmeans"}),
                 EvaluationAlgorithm("PoissonL_RF+kmeans++", PoissonL, params={"n_clusters":None, "n_init":10, "init_strat": "rf+kmeans++"}),
                 EvaluationAlgorithm("PoissonL_RF+kmeans_full", PoissonL, params={"n_clusters":None, "n_init":10, "init_strat": "rf+kmeans"}),
                 EvaluationAlgorithm("PoissonC_poisson++", PoissonC, params={"n_clusters":None, "n_init":10, "init_strat": "poisson++"}),
                 EvaluationAlgorithm("PoissonC_random", PoissonC, params={"n_clusters":None, "n_init":10, "init_strat": "random"}),
                 EvaluationAlgorithm("PoissonC_random-centers", PoissonC, params={"n_clusters":None, "n_init":10, "init_strat": "random-centers"}),
                 EvaluationAlgorithm("PoissonC_kmeans++", PoissonC, params={"n_clusters":None, "n_init":10, "init_strat": "kmeans++"}),
                 EvaluationAlgorithm("PoissonC_kmeans_full", PoissonC, params={"n_clusters":None, "n_init":10, "init_strat": "kmeans"}),
                 EvaluationAlgorithm("PoissonC_RF+kmeans++", PoissonC, params={"n_clusters":None, "n_init":10, "init_strat": "rf+kmeans++"}),
                 EvaluationAlgorithm("PoissonC_RF+kmeans_full", PoissonC, params={"n_clusters":None, "n_init":10, "init_strat": "rf+kmeans"})]
    df_results = evaluate_multiple_datasets(datasets, algorithms, metrics, 10, (np.mean, np.std), save_path="3cpo_results/experiment_initializations_poissonl_poissonc.csv", save_intermediate_results=True, random_state=1)
    return df_results


def experiment_robustness_amount_noise_columns(save_path=None):
    if save_path is not None and "." not in save_path:
        save_path += ".pdf"
    threecpo_results =[]
    poissonL_results = []
    poissonC_results = []
    skm_results = []
    km_results = []
    std_km_results = []
    mm_km_results = []
    rf_km_results = []
    rca_km_results = []
    croinfo_results = []
    coclustmod_results = []
    coclustspecmod_results = []
    elbm_results = []
    selbm_results = []
    taucc_results = []
    step_size = 2
    for i in range(0, 51, step_size):
        noise_random = [15] * i
        X, L = load_synth_data(noise_const=None, amount_jitter=0, max_noise_random=noise_random, random_state=1)
        print("Iteration", i, X.shape)
        # 3CPO
        threeCPO = ThreeCPO(3, n_init=10, random_state=1)
        threeCPO.fit(X)
        threecpo_results.append([acc(L, threeCPO.labels_), nmi(L, threeCPO.labels_), ari(L, threeCPO.labels_)])
        # PoissonL
        poissonL = PoissonL(3, n_init=10, random_state=1)
        poissonL.fit(X)
        poissonL_results.append([acc(L, poissonL.labels_), nmi(L, poissonL.labels_), ari(L, poissonL.labels_)])
        # PoissonC
        poissonC = PoissonC(3, n_init=10, random_state=1)
        poissonC.fit(X)
        poissonC_results.append([acc(L, poissonC.labels_), nmi(L, poissonC.labels_), ari(L, poissonC.labels_)])    
        # SKM
        skm = SphericalKMeans(3, n_init=10, random_state=1)
        skm.fit(X)
        skm_results.append([acc(L, skm.labels_), nmi(L, skm.labels_), ari(L, skm.labels_)])    
        # KM
        km = KMeans(3, n_init=10, random_state=1)
        km.fit(X)
        km_results.append([acc(L, km.labels_), nmi(L, km.labels_), ari(L, km.labels_)])
        # STD-KM
        std_km = KMeans(3, n_init=10, random_state=1)
        std_km.fit(transform_row_standardize(X))
        std_km_results.append([acc(L, std_km.labels_), nmi(L, std_km.labels_), ari(L, std_km.labels_)])
        # MM-KM
        mm_km = KMeans(3, n_init=10, random_state=1)
        mm_km.fit(transform_row_min_max(X))
        mm_km_results.append([acc(L, mm_km.labels_), nmi(L, mm_km.labels_), ari(L, mm_km.labels_)])
        # RF-KM
        rf_km = KMeans(3, n_init=10, random_state=1)
        rf_km.fit(transform_rf(X))
        rf_km_results.append([acc(L, rf_km.labels_), nmi(L, rf_km.labels_), ari(L, rf_km.labels_)])
        # RCA-KM
        rca_km = KMeans(3, n_init=10, random_state=1)
        rca_km.fit(transform_rca(X))
        rca_km_results.append([acc(L, rca_km.labels_), nmi(L, rca_km.labels_), ari(L, rca_km.labels_)])
        # CROINFO
        croinfo = CoclustInfo(3, 3, n_init=10, random_state=1)
        croinfo.fit(X)
        croinfo_results.append([acc(L, croinfo.labels_), nmi(L, croinfo.labels_), ari(L, croinfo.labels_)])
        # CoclustMod
        coclustmod = CoclustMod(3, n_init=10, random_state=1)
        coclustmod.fit(X)
        coclustmod_results.append([acc(L, coclustmod.labels_), nmi(L, coclustmod.labels_), ari(L, coclustmod.labels_)])
        # CoclustSpecMod
        coclustspecmod = CoclustSpecMod(3, n_init=10, random_state=1)
        coclustspecmod.fit(X)
        coclustspecmod_results.append([acc(L, coclustspecmod.labels_), nmi(L, coclustspecmod.labels_), ari(L, coclustspecmod.labels_)])
        # ELBM
        elbm = CoclustELBMcem(3, 3, n_init=10, random_state=1)
        elbm.fit(X)
        elbm_results.append([acc(L, elbm.labels_), nmi(L, elbm.labels_), ari(L, elbm.labels_)])
        # SELBM
        selbm = CoclustSELBMcem(3, 3, n_init=10, random_state=1)
        selbm.fit(X)
        selbm_results.append([acc(L, selbm.labels_), nmi(L, selbm.labels_), ari(L, selbm.labels_)])
        # TauCC
        taucc = TauCC(random_state=1)
        taucc.fit(X)
        taucc_results.append([acc(L, taucc.labels_), nmi(L, taucc.labels_), ari(L, taucc.labels_)])
    # Do plots
    for i, metric in enumerate(["ACC", "NMI", "ARI"]):
        fig, (ax1, ax2) = plt.subplots(nrows=2, sharex=True, sharey=True)
        fig.add_subplot(111, frameon=False)
        plt.ylabel(metric, fontsize=20)
        plt.tick_params(labelcolor='none', which='both', top=False, bottom=False, left=False, right=False)
        
        ax1.plot(np.arange(len(threecpo_results)) * step_size, np.array(threecpo_results)[:, i], label="3CPO", c="blue")
        ax1.plot(np.arange(len(poissonL_results)) * step_size, np.array(poissonL_results)[:, i], label="PoissonL", c="orange")
        ax1.plot(np.arange(len(poissonC_results)) * step_size, np.array(poissonC_results)[:, i], label="PoissonC", c="green")
        ax1.plot(np.arange(len(skm_results)) * step_size, np.array(skm_results)[:, i], label="SKM", c="red")
        ax1.plot(np.arange(len(km_results)) * step_size, np.array(km_results)[:, i], label="KM", c="purple")
        ax1.plot(np.arange(len(std_km_results)) * step_size, np.array(std_km_results)[:, i], label="STD+KM", c="brown")
        ax1.plot(np.arange(len(mm_km_results)) * step_size, np.array(mm_km_results)[:, i], label="MM+KM", c="pink")
        ax1.plot(np.arange(len(rf_km_results)) * step_size, np.array(rf_km_results)[:, i], label="RF+KM", c="gray")
        ax1.plot(np.arange(len(rca_km_results)) * step_size, np.array(rca_km_results)[:, i], label="RCA+KM", c="olive")
        ax1.set_ylim([-0.1,1.1])
        #ax1.set_ylabel(metric, fontsize=20)
        ax1.tick_params(axis='x', labelsize=15)
        ax1.tick_params(axis='y', labelsize=15)

        ax2.plot(np.arange(len(threecpo_results)) * step_size, np.array(threecpo_results)[:, i], label="3CPO", c="blue")
        ax2.plot(np.arange(len(croinfo_results)) * step_size, np.array(croinfo_results)[:, i], label="CROINFO", c="cyan", linestyle="--")
        ax2.plot(np.arange(len(coclustmod_results)) * step_size, np.array(coclustmod_results)[:, i], label="CoclustMod", c="gold", linestyle="--")
        ax2.plot(np.arange(len(coclustspecmod_results)) * step_size, np.array(coclustspecmod_results)[:, i], label="CoclustSpecMod", c="lime", linestyle="--")
        ax2.plot(np.arange(len(elbm_results)) * step_size, np.array(elbm_results)[:, i], label="ELBM", c="salmon", linestyle="--")
        ax2.plot(np.arange(len(selbm_results)) * step_size, np.array(selbm_results)[:, i], label="SELBM", c="magenta", linestyle="--")
        ax2.plot(np.arange(len(taucc_results)) * step_size, np.array(taucc_results)[:, i], label="TauCC", c="peru", linestyle="--")
        ax2.set_ylim([-0.1,1.1])
        #ax2.set_ylabel(metric, fontsize=20)
        ax2.tick_params(axis='x', labelsize=15)
        ax2.tick_params(axis='y', labelsize=15)
        ax2.set_xlabel("# Noise Columns", fontsize=20)

        #plt.legend(loc="lower right", fontsize=12)
        if save_path is not None:
            plt.savefig(save_path.split(".")[0] + "_" + metric + "." + save_path.split(".")[1], bbox_inches='tight')
            _export_legend(ax1, ax2, save_path)
        plt.show()
    return threecpo_results, poissonL_results, poissonC_results, skm_results, km_results, std_km_results, mm_km_results, rf_km_results, rca_km_results


def experiment_robustness_maximum_noise_value(save_path=None):
    if save_path is not None and "." not in save_path:
        save_path += ".pdf"
    threecpo_results =[]
    poissonL_results = []
    poissonC_results = []
    skm_results = []
    km_results = []
    std_km_results = []
    mm_km_results = []
    rf_km_results = []
    rca_km_results = []
    croinfo_results = []
    coclustmod_results = []
    coclustspecmod_results = []
    elbm_results = []
    selbm_results = []
    taucc_results = []
    step_size = 2
    for i in range(0, 101, step_size):
        noise_random = [i]
        X, L = load_synth_data(noise_const=None, amount_jitter=0, max_noise_random=noise_random, random_state=1)
        print("Iteration", i, X.shape)
        # 3CPO
        threeCPO = ThreeCPO(3, n_init=10, random_state=1)
        threeCPO.fit(X)
        threecpo_results.append([acc(L, threeCPO.labels_), nmi(L, threeCPO.labels_), ari(L, threeCPO.labels_)])
        # PoissonL
        poissonL = PoissonL(3, n_init=10, random_state=1)
        poissonL.fit(X)
        poissonL_results.append([acc(L, poissonL.labels_), nmi(L, poissonL.labels_), ari(L, poissonL.labels_)])
        # PoissonC
        poissonC = PoissonC(3, n_init=10, random_state=1)
        poissonC.fit(X)
        poissonC_results.append([acc(L, poissonC.labels_), nmi(L, poissonC.labels_), ari(L, poissonC.labels_)])    
        # SKM
        skm = SphericalKMeans(3, n_init=10, random_state=1)
        skm.fit(X)
        skm_results.append([acc(L, skm.labels_), nmi(L, skm.labels_), ari(L, skm.labels_)])    
        # KM
        km = KMeans(3, n_init=10, random_state=1)
        km.fit(X)
        km_results.append([acc(L, km.labels_), nmi(L, km.labels_), ari(L, km.labels_)])
        # STD-KM
        std_km = KMeans(3, n_init=10, random_state=1)
        std_km.fit(transform_row_standardize(X))
        std_km_results.append([acc(L, std_km.labels_), nmi(L, std_km.labels_), ari(L, std_km.labels_)])
        # MM-KM
        mm_km = KMeans(3, n_init=10, random_state=1)
        mm_km.fit(transform_row_min_max(X))
        mm_km_results.append([acc(L, mm_km.labels_), nmi(L, mm_km.labels_), ari(L, mm_km.labels_)])
        # RF-KM
        rf_km = KMeans(3, n_init=10, random_state=1)
        rf_km.fit(transform_rf(X))
        rf_km_results.append([acc(L, rf_km.labels_), nmi(L, rf_km.labels_), ari(L, rf_km.labels_)])
        # RCA-KM
        rca_km = KMeans(3, n_init=10, random_state=1)
        rca_km.fit(transform_rca(X))
        rca_km_results.append([acc(L, rca_km.labels_), nmi(L, rca_km.labels_), ari(L, rca_km.labels_)])
        # CROINFO
        croinfo = CoclustInfo(3, 3, n_init=10, random_state=1)
        croinfo.fit(X)
        croinfo_results.append([acc(L, croinfo.labels_), nmi(L, croinfo.labels_), ari(L, croinfo.labels_)])
        # CoclustMod
        coclustmod = CoclustMod(3, n_init=10, random_state=1)
        coclustmod.fit(X)
        coclustmod_results.append([acc(L, coclustmod.labels_), nmi(L, coclustmod.labels_), ari(L, coclustmod.labels_)])
        # CoclustSpecMod
        coclustspecmod = CoclustSpecMod(3, n_init=10, random_state=1)
        coclustspecmod.fit(X)
        coclustspecmod_results.append([acc(L, coclustspecmod.labels_), nmi(L, coclustspecmod.labels_), ari(L, coclustspecmod.labels_)])
        # ELBM
        elbm = CoclustELBMcem(3, 3, n_init=10, random_state=1)
        elbm.fit(X)
        elbm_results.append([acc(L, elbm.labels_), nmi(L, elbm.labels_), ari(L, elbm.labels_)])
        # SELBM
        selbm = CoclustSELBMcem(3, 3, n_init=10, random_state=1)
        selbm.fit(X)
        selbm_results.append([acc(L, selbm.labels_), nmi(L, selbm.labels_), ari(L, selbm.labels_)])
        # TauCC
        taucc = TauCC(random_state=1)
        taucc.fit(X)
        taucc_results.append([acc(L, taucc.labels_), nmi(L, taucc.labels_), ari(L, taucc.labels_)])

    for i, metric in enumerate(["ACC", "NMI", "ARI"]):
        fig, (ax1, ax2) = plt.subplots(nrows=2, sharex=True, sharey=True)
        fig.add_subplot(111, frameon=False)
        plt.ylabel(metric, fontsize=20)
        plt.tick_params(labelcolor='none', which='both', top=False, bottom=False, left=False, right=False)
        
        ax1.plot(np.arange(len(threecpo_results)) * step_size, np.array(threecpo_results)[:, i], label="3CPO", c="blue")
        ax1.plot(np.arange(len(poissonL_results)) * step_size, np.array(poissonL_results)[:, i], label="PoissonL", c="orange")
        ax1.plot(np.arange(len(poissonC_results)) * step_size, np.array(poissonC_results)[:, i], label="PoissonC", c="green")
        ax1.plot(np.arange(len(skm_results)) * step_size, np.array(skm_results)[:, i], label="SKM", c="red")
        ax1.plot(np.arange(len(km_results)) * step_size, np.array(km_results)[:, i], label="KM", c="purple")
        ax1.plot(np.arange(len(std_km_results)) * step_size, np.array(std_km_results)[:, i], label="STD+KM", c="brown")
        ax1.plot(np.arange(len(mm_km_results)) * step_size, np.array(mm_km_results)[:, i], label="MM+KM", c="pink")
        ax1.plot(np.arange(len(rf_km_results)) * step_size, np.array(rf_km_results)[:, i], label="RF+KM", c="gray")
        ax1.plot(np.arange(len(rca_km_results)) * step_size, np.array(rca_km_results)[:, i], label="RCA+KM", c="olive")
        ax1.set_ylim([-0.1,1.1])
        #ax1.set_ylabel(metric, fontsize=20)
        ax1.tick_params(axis='x', labelsize=15)
        ax1.tick_params(axis='y', labelsize=15)

        ax2.plot(np.arange(len(threecpo_results)) * step_size, np.array(threecpo_results)[:, i], label="3CPO", c="blue")
        ax2.plot(np.arange(len(croinfo_results)) * step_size, np.array(croinfo_results)[:, i], label="CROINFO", c="cyan", linestyle="--")
        ax2.plot(np.arange(len(coclustmod_results)) * step_size, np.array(coclustmod_results)[:, i], label="CoclustMod", c="gold", linestyle="--")
        ax2.plot(np.arange(len(coclustspecmod_results)) * step_size, np.array(coclustspecmod_results)[:, i], label="CoclustSpecMod", c="lime", linestyle="--")
        ax2.plot(np.arange(len(elbm_results)) * step_size, np.array(elbm_results)[:, i], label="ELBM", c="salmon", linestyle="--")
        ax2.plot(np.arange(len(selbm_results)) * step_size, np.array(selbm_results)[:, i], label="SELBM", c="magenta", linestyle="--")
        ax2.plot(np.arange(len(taucc_results)) * step_size, np.array(taucc_results)[:, i], label="TauCC", c="peru", linestyle="--")
        ax2.set_ylim([-0.1,1.1])
        #ax2.set_ylabel(metric, fontsize=20)
        ax2.tick_params(axis='x', labelsize=15)
        ax2.tick_params(axis='y', labelsize=15)
        ax2.set_xlabel("Maximum Noise Value", fontsize=20)

        #ax.legend(loc="lower right", fontsize=12)
        if save_path is not None:
            plt.savefig(save_path.split(".")[0] + "_" + metric + "." + save_path.split(".")[1], bbox_inches='tight')
            _export_legend(ax1, ax2, save_path)
        plt.show()
    return threecpo_results, poissonL_results, poissonC_results, skm_results, km_results, std_km_results, mm_km_results, rf_km_results, rca_km_results


def experiment_estimate_k_threecpo(X, L, outliers=False, k_max=30, n_init=20, formulatea_as_reward: bool = False, add_size_c1: bool = True, add_purity: bool = False, save_path=None, show_plot=True):
    if save_path is not None:
        log_path = save_path.split(".")[0] + "_results.txt"
        with open(log_path, "a") as f:
            f.write("Start k estimation for 3CPO")

    rewards = []
    sizes_c1 = []
    purity_values = []
    ari_values = []
    acc_values = []
    nmi_values = []
    best_reward = -np.inf if formulatea_as_reward else np.inf
    best_3cpo = None
    k_max = k_max + 1
    for k in range(2,k_max):
        print("run with k =", k)
        threeCPO = ThreeCPO(k, n_init=n_init, outliers=outliers, random_state=1)
        threeCPO.fit(X)
        print("identified k", np.unique(threeCPO.labels_).shape[0],  " / Columns", threeCPO.c_one_.sum(), threeCPO.c_zero_.sum(), threeCPO.c_minus_.sum())
        ari_values.append(ari(L, threeCPO.labels_))
        nmi_values.append(nmi(L, threeCPO.labels_))
        acc_values.append(acc(L, threeCPO.labels_))
        purity_values.append(purity(L, threeCPO.labels_))
        my_reward = threeCPO.reward_
        print("Reward", my_reward)
        c1_size = threeCPO.c_one_.sum()
        print("|C_1|", c1_size)
        my_reward = my_reward if formulatea_as_reward else -my_reward
        rewards.append(my_reward)
        sizes_c1.append(c1_size)
        if save_path is not None:
            with open(log_path, "a") as f:
                f.write("k = {0} , ARI = {1} ,  purity = {2} , NMI = {3} , ACC = {4}, Reward = {5}\n".format(k, ari_values[-1], purity_values[-1], nmi_values[-1], acc_values[-1], my_reward))
        if (my_reward > best_reward and formulatea_as_reward) or (my_reward < best_reward and not formulatea_as_reward):
            best_reward = my_reward
            best_3cpo = threeCPO
    best_k = best_3cpo.n_clusters
    worst_reward = np.min(rewards) if formulatea_as_reward else np.max(rewards)

    fig, ax1 = plt.subplots()
    ax1.plot(range(2,k_max), rewards, color="blue")
    ax1.scatter([best_k], [best_reward], c="red")
    ax1.set_xlabel("K", fontsize=20)
    if formulatea_as_reward:
        ax1.set_ylabel("Reward (incl. penalty for K)", fontsize=20, color="blue")
        ax1.text(best_k + k_max * 0.005, worst_reward + np.abs(worst_reward - best_reward) * 0.4, "K="+str(best_k), c="red", size=20)
        ax1.plot([best_k, best_k], [worst_reward + np.abs(worst_reward - best_reward) * 0.425, best_reward], ":", c="red")
    else:
        ax1.set_ylabel("Loss (incl. penalty for K)", fontsize=20, color="blue")
        ax1.text(best_k + k_max * 0.005, worst_reward - np.abs(worst_reward - best_reward) * 0.4, "K="+str(best_k), c="red", size=20)
        ax1.plot([best_k, best_k], [worst_reward - np.abs(worst_reward - best_reward) * 0.375, best_reward], ":", c="red")
    ax1.tick_params(axis='y', labelcolor="blue")
    ax1.tick_params(axis="x", labelsize=15)
    ax1.set_yticks([])

    if add_size_c1:
        ax2 = ax1.twinx()
        ax2.set_ylabel("$|C_1|$", fontsize=20, color="green")
        ax2.plot(range(2,k_max), sizes_c1, "--", color="green")
        ax2.tick_params(axis='y', labelcolor="green", labelsize=15)
        #ax2.set_yticks([])
        ax2.set_ylim(top=X.shape[1], bottom=0)

    if add_purity:
        ax3 = ax1.twinx()
        ax3.set_ylabel("Purity", fontsize=20, color="orange")
        ax3.plot(range(2,k_max), purity_values, ":", color="orange")
        ax3.tick_params(axis='y', labelcolor="orange", labelsize=15)
        #ax3.set_yticks([])
        ax3.set_ylim(top=1, bottom=0)

    print("Best K")
    print("k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5}".format(best_k, ari_values[best_k - 2], purity_values[best_k - 2], nmi_values[best_k - 2], acc_values[best_k - 2], best_3cpo.reward_))

    fig.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")
        with open(log_path, "a") as f:
            f.write("Best K\n")
            f.write("k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5}\n".format(best_k, ari_values[best_k - 2], purity_values[best_k - 2], nmi_values[best_k - 2], acc_values[best_k - 2], best_3cpo.reward_))
    if show_plot:
        plt.show()
    else:
        plt.close()

    return best_k, best_3cpo


def experiment_estimate_k_kmeans(X, L, k_max=30, n_init=20, formulatea_as_reward: bool = False, add_purity: bool = False, save_path=None, show_plot=True):

    def _bic_score_xmeans(X_tmp, cluster_algo):
        _, cluster_sizes = np.unique(cluster_algo.labels_, return_counts=True)
        n_clusters = cluster_sizes.shape[0]
        lobal_variance = cluster_algo.inertia_ / (X.shape[0] - n_clusters)
        bic = _bic_score(X_tmp.shape[0], cluster_sizes, X_tmp.shape[1], lobal_variance)
        return bic
    if save_path is not None:
        save_path_split = save_path.split(".")
        log_path = save_path_split[0] + "_results.txt"
        with open(log_path, "a") as f:
            f.write("Start k estimation for k-Means-based methods")

    X_std = transform_row_standardize(X)
    X_mm = transform_row_min_max(X)
    X_rf = transform_rf(X)
    X_rca = transform_rca(X)
    rewards_km = []
    rewards_skm = []
    rewards_km_std = []
    rewards_km_mm = []
    rewards_km_rf = []
    rewards_km_rca = []

    sil_km = []
    sil_skm = []
    sil_km_std = []
    sil_km_mm = []
    sil_km_rf = []
    sil_km_rca = []

    bic_km = []
    bic_skm = []
    bic_km_std = []
    bic_km_mm = []
    bic_km_rf = []
    bic_km_rca = []

    purity_km = []
    purity_skm = []
    purity_km_std = []
    purity_km_mm = []
    purity_km_rf = []
    purity_km_rca = []

    ari_km = []
    ari_skm = []
    ari_km_std = []
    ari_km_mm = []
    ari_km_rf = []
    ari_km_rca = []

    nmi_km = []
    nmi_skm = []
    nmi_km_std = []
    nmi_km_mm = []
    nmi_km_rf = []
    nmi_km_rca = []

    acc_km = []
    acc_skm = []
    acc_km_std = []
    acc_km_mm = []
    acc_km_rf = []
    acc_km_rca = []

    k_max = k_max + 1
    for k in range(2,k_max):
        print("run with k =", k)

        skm = SphericalKMeans(k, n_init=n_init, random_state=1)
        skm.fit(X)
        skm_loss = skm.inertia_
        skm_reward = -skm_loss if formulatea_as_reward else skm_loss
        rewards_skm.append(skm_reward)
        sil_skm.append(sil(X, skm.labels_))
        bic_skm.append(_bic_score_xmeans(X, skm))
        purity_skm.append(purity(L, skm.labels_))
        ari_skm.append(ari(L, skm.labels_))
        nmi_skm.append(nmi(L, skm.labels_))
        acc_skm.append(acc(L, skm.labels_))

        km = KMeans(k, n_init=n_init, random_state=1)
        km.fit(X)
        km_loss = km.inertia_
        km_reward = -km_loss if formulatea_as_reward else km_loss
        rewards_km.append(km_reward)
        sil_km.append(sil(X, km.labels_))
        bic_km.append(_bic_score_xmeans(X, km))
        purity_km.append(purity(L, km.labels_))
        ari_km.append(ari(L, km.labels_))
        nmi_km.append(nmi(L, km.labels_))
        acc_km.append(acc(L, km.labels_))

        km_std = KMeans(k, n_init=n_init, random_state=1)
        km_std.fit(X_std)
        km_std_loss = km_std.inertia_
        km_std_reward = -km_std_loss if formulatea_as_reward else km_std_loss
        rewards_km_std.append(km_std_reward)
        sil_km_std.append(sil(X_std, km_std.labels_))
        bic_km_std.append(_bic_score_xmeans(X_std, km_std))
        purity_km_std.append(purity(L, km_std.labels_))
        ari_km_std.append(ari(L, km_std.labels_))
        nmi_km_std.append(nmi(L, km_std.labels_))
        acc_km_std.append(acc(L, km_std.labels_))

        km_mm = KMeans(k, n_init=n_init, random_state=1)
        km_mm.fit(X_mm)
        km_mm_loss = km_mm.inertia_
        km_mm_reward = -km_mm_loss if formulatea_as_reward else km_mm_loss
        rewards_km_mm.append(km_mm_reward)
        sil_km_mm.append(sil(X_mm, km_mm.labels_))
        bic_km_mm.append(_bic_score_xmeans(X_mm, km_mm))
        purity_km_mm.append(purity(L, km_mm.labels_))
        ari_km_mm.append(ari(L, km_mm.labels_))
        nmi_km_mm.append(nmi(L, km_mm.labels_))
        acc_km_mm.append(acc(L, km_mm.labels_))

        km_rf = KMeans(k, n_init=n_init, random_state=1)
        km_rf.fit(X_rf)
        km_rf_loss = km_rf.inertia_
        km_rf_reward = -km_rf_loss if formulatea_as_reward else km_rf_loss
        rewards_km_rf.append(km_rf_reward)
        sil_km_rf.append(sil(X_rf, km_rf.labels_))
        bic_km_rf.append(_bic_score_xmeans(X_rf, km_rf))
        purity_km_rf.append(purity(L, km_rf.labels_))
        ari_km_rf.append(ari(L, km_rf.labels_))
        nmi_km_rf.append(nmi(L, km_rf.labels_))
        acc_km_rf.append(acc(L, km_rf.labels_))

        km_rca = KMeans(k, n_init=n_init, random_state=1)
        km_rca.fit(X_rca)
        km_rca_loss = km_rca.inertia_
        km_rca_reward = -km_rca_loss if formulatea_as_reward else km_rca_loss
        rewards_km_rca.append(km_rca_reward)
        sil_km_rca.append(sil(X_rca, km_rca.labels_))
        bic_km_rca.append(_bic_score_xmeans(X_rca, km_rca))
        purity_km_rca.append(purity(L, km_rca.labels_))
        ari_km_rca.append(ari(L, km_rca.labels_))
        nmi_km_rca.append(nmi(L, km_rca.labels_))
        acc_km_rca.append(acc(L, km_rca.labels_))

        if save_path is not None:
            with open(log_path, "a") as f:
                f.write("SKM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}\n".format(k, ari_skm[-1], purity_skm[-1], nmi_skm[-1], acc_skm[-1], rewards_skm[-1], sil_skm[-1], bic_skm[-1]))
                f.write("KM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}\n".format(k, ari_km[-1], purity_km[-1], nmi_km[-1], acc_km[-1], rewards_km[-1], sil_km[-1], bic_km[-1]))
                f.write("STD+KM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}\n".format(k, ari_km_std[-1], purity_km_std[-1], nmi_km_std[-1], acc_km_std[-1], rewards_km_std[-1], sil_km_std[-1], bic_km_std[-1]))
                f.write("MM+KM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}\n".format(k, ari_km_mm[-1], purity_km_mm[-1], nmi_km_mm[-1], acc_km_mm[-1], rewards_km_mm[-1], sil_km_mm[-1], bic_km_mm[-1]))
                f.write("RF+KM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}\n".format(k, ari_km_rf[-1], purity_km_rf[-1], nmi_km_rf[-1], acc_km_rf[-1], rewards_km_rf[-1], sil_km_rf[-1], bic_km_rf[-1]))
                f.write("RCA+KM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}\n".format(k, ari_km_rca[-1], purity_km_rca[-1], nmi_km_rca[-1], acc_km_rca[-1], rewards_km_rca[-1], sil_km_rca[-1], bic_km_rca[-1]))

    # Inertia
    rewards_skm = (np.array(rewards_skm) - np.min(rewards_skm)) / (np.max(rewards_skm) - np.min(rewards_skm))
    rewards_km = (np.array(rewards_km) - np.min(rewards_km)) / (np.max(rewards_km) - np.min(rewards_km))
    rewards_km_std = (np.array(rewards_km_std) - np.min(rewards_km_std)) / (np.max(rewards_km_std) - np.min(rewards_km_std))
    rewards_km_mm = (np.array(rewards_km_mm) - np.min(rewards_km_mm)) / (np.max(rewards_km_mm) - np.min(rewards_km_mm))
    rewards_km_rf = (np.array(rewards_km_rf) - np.min(rewards_km_rf)) / (np.max(rewards_km_rf) - np.min(rewards_km_rf))
    rewards_km_rca = (np.array(rewards_km_rca) - np.min(rewards_km_rca)) / (np.max(rewards_km_rca) - np.min(rewards_km_rca))
    best_skm = KneeLocator(np.arange(2,k_max), rewards_skm, curve="convex", direction="decreasing").knee - 2
    best_km = KneeLocator(np.arange(2,k_max), rewards_km, curve="convex", direction="decreasing").knee - 2
    best_km_std = KneeLocator(np.arange(2,k_max), rewards_km_std, curve="convex", direction="decreasing").knee - 2
    best_km_mm = KneeLocator(np.arange(2,k_max), rewards_km_mm, curve="convex", direction="decreasing").knee - 2
    best_km_rf = KneeLocator(np.arange(2,k_max), rewards_km_rf, curve="convex", direction="decreasing").knee - 2
    best_km_rca = KneeLocator(np.arange(2,k_max), rewards_km_rca, curve="convex", direction="decreasing").knee - 2

    fig, ax1 = plt.subplots()
    ax1.plot(range(2,k_max), rewards_skm, label="SKM", c="red")
    ax1.plot(range(2,k_max), rewards_km, label="KM", c="purple")
    ax1.plot(range(2,k_max), rewards_km_std, label="STD+KM", c="brown")
    ax1.plot(range(2,k_max), rewards_km_mm, label="MM+KM", c="pink")
    ax1.plot(range(2,k_max), rewards_km_rf, label="RF+KM", c="gray")
    ax1.plot(range(2,k_max), rewards_km_rca, label="RCA+KM", c="olive")
    ax1.scatter([best_skm + 2], rewards_skm[best_skm], c="red")
    ax1.scatter([best_km + 2], rewards_km[best_km], c="purple")
    ax1.scatter([best_km_std + 2], rewards_km_std[best_km_std], c="brown")
    ax1.scatter([best_km_mm + 2], rewards_km_mm[best_km_mm], c="pink")
    ax1.scatter([best_km_rf + 2], rewards_km_rf[best_km_rf], c="gray")
    ax1.scatter([best_km_rca + 2], rewards_km_rca[best_km_rca], c="olive")
    ax1.set_xlabel("K", fontsize=20)
    ax1.tick_params(axis="x", labelsize=15)
    if formulatea_as_reward:
        ax1.set_ylabel("Reward", fontsize=20)
    else:
        ax1.set_ylabel("Loss", fontsize=20)
    ax1.set_yticks([])

    if add_purity:
        ax2 = ax1.twinx()
        ax2.set_ylabel("Purity", fontsize=20)
        ax2.plot(range(2,k_max), purity_skm, ":", c="red")
        ax2.plot(range(2,k_max), purity_km, ":", c="purple")
        ax2.plot(range(2,k_max), purity_km_std, ":", c="brown")
        ax2.plot(range(2,k_max), purity_km_mm, ":", c="pink")
        ax2.plot(range(2,k_max), purity_km_rf, ":", c="gray")
        ax2.plot(range(2,k_max), purity_km_rca, ":", c="olive")
        ax2.tick_params(axis='y', labelsize=15)
        #ax3.set_yticks([])
        ax2.set_ylim(top=1, bottom=0)

    print("Best K considering Inertia")
    print("SKM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}".format(best_skm + 2, ari_skm[best_skm], purity_skm[best_skm], nmi_skm[best_skm], acc_skm[best_skm], rewards_skm[best_skm], sil_skm[best_skm], bic_skm[best_skm]))
    print("KM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}".format(best_km + 2, ari_km[best_km], purity_km[best_km], nmi_km[best_km], acc_km[best_km], rewards_km[best_km], sil_km[best_km], bic_km[best_km]))
    print("STD+KM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}".format(best_km_std + 2, ari_km_std[best_km_std], purity_km_std[best_km_std], nmi_km_std[best_km_std], acc_km_std[best_km_std], rewards_km_std[best_km_std], sil_km_std[best_km_std], bic_km_std[best_km_std]))
    print("MM+KM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}".format(best_km_mm + 2, ari_km_mm[best_km_mm], purity_km_mm[best_km_mm], nmi_km_mm[best_km_mm], acc_km_mm[best_km_mm], rewards_km_mm[best_km_mm], sil_km_mm[best_km_mm], bic_km_mm[best_km_mm]))
    print("RF+KM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}".format(best_km_rf + 2, ari_km_rf[best_km_rf], purity_km_rf[best_km_rf], nmi_km_rf[best_km_rf], acc_km_rf[best_km_rf], rewards_km_rf[best_km_rf], sil_km_rf[best_km_rf], bic_km_rf[best_km_rf]))
    print("RCA+KM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}".format(best_km_rca + 2, ari_km_rca[best_km_rca], purity_km_rca[best_km_rca], nmi_km_rca[best_km_rca], acc_km_rca[best_km_rca], rewards_km_rca[best_km_rca], sil_km_rca[best_km_rca], bic_km_rca[best_km_rca]))

    if save_path is not None:
        plt.savefig(save_path_split[0] + "_inertia." + save_path_split[1], bbox_inches="tight")
        with open(log_path, "a") as f:
            f.write("Best K considering Inertia\n")
            f.write("SKM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}\n".format(best_skm + 2, ari_skm[best_skm], purity_skm[best_skm], nmi_skm[best_skm], acc_skm[best_skm], rewards_skm[best_skm], sil_skm[best_skm], bic_skm[best_skm]))
            f.write("KM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}\n".format(best_km + 2, ari_km[best_km], purity_km[best_km], nmi_km[best_km], acc_km[best_km], rewards_km[best_km], sil_km[best_km], bic_km[best_km]))
            f.write("STD+KM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}\n".format(best_km_std + 2, ari_km_std[best_km_std], purity_km_std[best_km_std], nmi_km_std[best_km_std], acc_km_std[best_km_std], rewards_km_std[best_km_std], sil_km_std[best_km_std], bic_km_std[best_km_std]))
            f.write("MM+KM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}\n".format(best_km_mm + 2, ari_km_mm[best_km_mm], purity_km_mm[best_km_mm], nmi_km_mm[best_km_mm], acc_km_mm[best_km_mm], rewards_km_mm[best_km_mm], sil_km_mm[best_km_mm], bic_km_mm[best_km_mm]))
            f.write("RF+KM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}\n".format(best_km_rf + 2, ari_km_rf[best_km_rf], purity_km_rf[best_km_rf], nmi_km_rf[best_km_rf], acc_km_rf[best_km_rf], rewards_km_rf[best_km_rf], sil_km_rf[best_km_rf], bic_km_rf[best_km_rf]))
            f.write("RCA+KM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}\n".format(best_km_rca + 2, ari_km_rca[best_km_rca], purity_km_rca[best_km_rca], nmi_km_rca[best_km_rca], acc_km_rca[best_km_rca], rewards_km_rca[best_km_rca], sil_km_rca[best_km_rca], bic_km_rca[best_km_rca]))

    plt.legend(loc="best")
    if show_plot:
        plt.show()
    else:
        plt.close()

    # SIL
    sil_skm = np.array(sil_skm) #/ np.max(sil_skm)
    sil_km = np.array(sil_km) #/ np.max(sil_km)
    sil_km_std = np.array(sil_km_std) #/ np.max(sil_km_std)
    sil_km_mm = np.array(sil_km_mm) #/ np.max(sil_km_mm)
    sil_km_rf = np.array(sil_km_rf) #/ np.max(sil_km_rf)
    sil_km_rca = np.array(sil_km_rca) #/ np.max(sil_km_rca)
    best_skm = np.argmax(sil_skm)
    best_km = np.argmax(sil_km)
    best_km_std = np.argmax(sil_km_std)
    best_km_mm = np.argmax(sil_km_mm)
    best_km_rf = np.argmax(sil_km_rf)
    best_km_rca = np.argmax(sil_km_rca)
    fig, ax1 = plt.subplots()
    ax1.plot(range(2,k_max), sil_skm, label="SKM", c="red")
    ax1.plot(range(2,k_max), sil_km, label="KM", c="purple")
    ax1.plot(range(2,k_max), sil_km_std, label="STD+KM", c="brown")
    ax1.plot(range(2,k_max), sil_km_mm, label="MM+KM", c="pink")
    ax1.plot(range(2,k_max), sil_km_rf, label="RF+KM", c="gray")
    ax1.plot(range(2,k_max), sil_km_rca, label="RCA+KM", c="olive")
    ax1.scatter([best_skm + 2], sil_skm[best_skm], c="red")
    ax1.scatter([best_km + 2], sil_km[best_km], c="purple")
    ax1.scatter([best_km_std + 2], sil_km_std[best_km_std], c="brown")
    ax1.scatter([best_km_mm + 2], sil_km_mm[best_km_mm], c="pink")
    ax1.scatter([best_km_rf + 2], sil_km_rf[best_km_rf], c="gray")
    ax1.scatter([best_km_rca + 2], sil_km_rca[best_km_rca], c="olive")
    ax1.set_xlabel("K", fontsize=20)
    ax1.tick_params(axis="x", labelsize=15)
    ax1.set_ylabel("Silhouette score", fontsize=20)
    #ax1.set_yticks([])

    if add_purity:
        ax2 = ax1.twinx()
        ax2.set_ylabel("Purity", fontsize=20)
        ax2.plot(range(2,k_max), purity_skm, ":", c="red")
        ax2.plot(range(2,k_max), purity_km, ":", c="purple")
        ax2.plot(range(2,k_max), purity_km_std, ":", c="brown")
        ax2.plot(range(2,k_max), purity_km_mm, ":", c="pink")
        ax2.plot(range(2,k_max), purity_km_rf, ":", c="gray")
        ax2.plot(range(2,k_max), purity_km_rca, ":", c="olive")
        ax2.tick_params(axis='y', labelsize=15)
        #ax3.set_yticks([])
        ax2.set_ylim(top=1, bottom=0)

    print("Best K considering SIL")
    print("SKM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}".format(best_skm + 2, ari_skm[best_skm], purity_skm[best_skm], nmi_skm[best_skm], acc_skm[best_skm], rewards_skm[best_skm], sil_skm[best_skm], bic_skm[best_skm]))
    print("KM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}".format(best_km + 2, ari_km[best_km], purity_km[best_km], nmi_km[best_km], acc_km[best_km], rewards_km[best_km], sil_km[best_km], bic_km[best_km]))
    print("STD+KM: k = {0} , ARI = {1} ,  purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}".format(best_km_std + 2, ari_km_std[best_km_std], purity_km_std[best_km_std], nmi_km_std[best_km_std], acc_km_std[best_km_std], rewards_km_std[best_km_std], sil_km_std[best_km_std], bic_km_std[best_km_std]))
    print("MM+KM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}".format(best_km_mm + 2, ari_km_mm[best_km_mm], purity_km_mm[best_km_mm], nmi_km_mm[best_km_mm], acc_km_mm[best_km_mm], rewards_km_mm[best_km_mm], sil_km_mm[best_km_mm], bic_km_mm[best_km_mm]))
    print("RF+KM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}".format(best_km_rf + 2, ari_km_rf[best_km_rf], purity_km_rf[best_km_rf], nmi_km_rf[best_km_rf], acc_km_rf[best_km_rf], rewards_km_rf[best_km_rf], sil_km_rf[best_km_rf], bic_km_rf[best_km_rf]))
    print("RCA+KM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}".format(best_km_rca + 2, ari_km_rca[best_km_rca], purity_km_rca[best_km_rca], nmi_km_rca[best_km_rca], acc_km_rca[best_km_rca], rewards_km_rca[best_km_rca], sil_km_rca[best_km_rca], bic_km_rca[best_km_rca]))

    if save_path is not None:
        plt.savefig(save_path_split[0] + "_sil." + save_path_split[1], bbox_inches="tight")
        with open(log_path, "a") as f:
            f.write("Best K considering SIL\n")
            f.write("SKM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}\n".format(best_skm + 2, ari_skm[best_skm], purity_skm[best_skm], nmi_skm[best_skm], acc_skm[best_skm], rewards_skm[best_skm], sil_skm[best_skm], bic_skm[best_skm]))
            f.write("KM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}\n".format(best_km + 2, ari_km[best_km], purity_km[best_km], nmi_km[best_km], acc_km[best_km], rewards_km[best_km], sil_km[best_km], bic_km[best_km]))
            f.write("STD+KM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}\n".format(best_km_std + 2, ari_km_std[best_km_std], purity_km_std[best_km_std], nmi_km_std[best_km_std], acc_km_std[best_km_std], rewards_km_std[best_km_std], sil_km_std[best_km_std], bic_km_std[best_km_std]))
            f.write("MM+KM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}\n".format(best_km_mm + 2, ari_km_mm[best_km_mm], purity_km_mm[best_km_mm], nmi_km_mm[best_km_mm], acc_km_mm[best_km_mm], rewards_km_mm[best_km_mm], sil_km_mm[best_km_mm], bic_km_mm[best_km_mm]))
            f.write("RF+KM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}\n".format(best_km_rf + 2, ari_km_rf[best_km_rf], purity_km_rf[best_km_rf], nmi_km_rf[best_km_rf], acc_km_rf[best_km_rf], rewards_km_rf[best_km_rf], sil_km_rf[best_km_rf], bic_km_rf[best_km_rf]))
            f.write("RCA+KM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}\n".format(best_km_rca + 2, ari_km_rca[best_km_rca], purity_km_rca[best_km_rca], nmi_km_rca[best_km_rca], acc_km_rca[best_km_rca], rewards_km_rca[best_km_rca], sil_km_rca[best_km_rca], bic_km_rca[best_km_rca]))
    plt.legend(loc="best")
    if show_plot:
        plt.show()
    else:
        plt.close()

    # BIC
    bic_skm = (np.array(bic_skm) - np.min(bic_skm)) / (np.max(bic_skm) - np.min(bic_skm))
    bic_km = (np.array(bic_km) - np.min(bic_km)) / (np.max(bic_km) - np.min(bic_km))
    bic_km_std = (np.array(bic_km_std) - np.min(bic_km_std)) / (np.max(bic_km_std) - np.min(bic_km_std))
    bic_km_mm = (np.array(bic_km_mm) - np.min(bic_km_mm)) / (np.max(bic_km_mm) - np.min(bic_km_mm))
    bic_km_rf = (np.array(bic_km_rf) - np.min(bic_km_rf)) / (np.max(bic_km_rf) - np.min(bic_km_rf))
    bic_km_rca = (np.array(bic_km_rca) - np.min(bic_km_rca)) / (np.max(bic_km_rca) - np.min(bic_km_rca))
    best_skm = np.argmax(bic_skm)
    best_km = np.argmax(bic_km)
    best_km_std = np.argmax(bic_km_std)
    best_km_mm = np.argmax(bic_km_mm)
    best_km_rf = np.argmax(bic_km_rf)
    best_km_rca = np.argmax(bic_km_rca)
    fig, ax1 = plt.subplots()
    ax1.plot(range(2,k_max), bic_skm, label="SKM", c="red")
    ax1.plot(range(2,k_max), bic_km, label="KM", c="purple")
    ax1.plot(range(2,k_max), bic_km_std, label="STD+KM", c="brown")
    ax1.plot(range(2,k_max), bic_km_mm, label="MM+KM", c="pink")
    ax1.plot(range(2,k_max), bic_km_rf, label="RF+KM", c="gray")
    ax1.plot(range(2,k_max), bic_km_rca, label="RCA+KM", c="olive")
    ax1.scatter([best_skm + 2], bic_skm[best_skm], c="red")
    ax1.scatter([best_km + 2], bic_km[best_km], c="purple")
    ax1.scatter([best_km_std + 2], bic_km_std[best_km_std], c="brown")
    ax1.scatter([best_km_mm + 2], bic_km_mm[best_km_mm], c="pink")
    ax1.scatter([best_km_rf + 2], bic_km_rf[best_km_rf], c="gray")
    ax1.scatter([best_km_rca + 2], bic_km_rca[best_km_rca], c="olive")
    ax1.set_xlabel("K", fontsize=20)
    ax1.tick_params(axis="x", labelsize=15)
    ax1.set_ylabel("BIC score", fontsize=20)
    ax1.set_yticks([])

    if add_purity:
        ax2 = ax1.twinx()
        ax2.set_ylabel("Purity", fontsize=20)
        ax2.plot(range(2,k_max), purity_skm, ":", c="red")
        ax2.plot(range(2,k_max), purity_km, ":", c="purple")
        ax2.plot(range(2,k_max), purity_km_std, ":", c="brown")
        ax2.plot(range(2,k_max), purity_km_mm, ":", c="pink")
        ax2.plot(range(2,k_max), purity_km_rf, ":", c="gray")
        ax2.plot(range(2,k_max), purity_km_rca, ":", c="olive")
        ax2.tick_params(axis='y', labelsize=15)
        #ax3.set_yticks([])
        ax2.set_ylim(top=1, bottom=0)

    print("Best K considering BIC")
    print("SKM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}".format(best_skm + 2, ari_skm[best_skm], purity_skm[best_skm], nmi_skm[best_skm], acc_skm[best_skm], rewards_skm[best_skm], sil_skm[best_skm], bic_skm[best_skm]))
    print("KM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}".format(best_km + 2, ari_km[best_km], purity_km[best_km], nmi_km[best_km], acc_km[best_km], rewards_km[best_km], sil_km[best_km], bic_km[best_km]))
    print("STD+KM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}".format(best_km_std + 2, ari_km_std[best_km_std], purity_km_std[best_km_std], nmi_km_std[best_km_std], acc_km_std[best_km_std], rewards_km_std[best_km_std], sil_km_std[best_km_std], bic_km_std[best_km_std]))
    print("MM+KM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}".format(best_km_mm + 2, ari_km_mm[best_km_mm], purity_km_mm[best_km_mm], nmi_km_mm[best_km_mm], acc_km_mm[best_km_mm], rewards_km_mm[best_km_mm], sil_km_mm[best_km_mm], bic_km_mm[best_km_mm]))
    print("RF+KM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}".format(best_km_rf + 2, ari_km_rf[best_km_rf], purity_km_rf[best_km_rf], nmi_km_rf[best_km_rf], acc_km_rf[best_km_rf], rewards_km_rf[best_km_rf], sil_km_rf[best_km_rf], bic_km_rf[best_km_rf]))
    print("RCA+KM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}".format(best_km_rca + 2, ari_km_rca[best_km_rca], purity_km_rca[best_km_rca], nmi_km_rca[best_km_rca], acc_km_rca[best_km_rca], rewards_km_rca[best_km_rca], sil_km_rca[best_km_rca], bic_km_rca[best_km_rca]))

    if save_path is not None:
        plt.savefig(save_path_split[0] + "_bic." + save_path_split[1], bbox_inches="tight")
        with open(log_path, "a") as f:
            f.write("Best K considering BIC\n")
            f.write("SKM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}\n".format(best_skm + 2, ari_skm[best_skm], purity_skm[best_skm], nmi_skm[best_skm], acc_skm[best_skm], rewards_skm[best_skm], sil_skm[best_skm], bic_skm[best_skm]))
            f.write("KM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}\n".format(best_km + 2, ari_km[best_km], purity_km[best_km], nmi_km[best_km], acc_km[best_km], rewards_km[best_km], sil_km[best_km], bic_km[best_km]))
            f.write("STD+KM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}\n".format(best_km_std + 2, ari_km_std[best_km_std], purity_km_std[best_km_std], nmi_km_std[best_km_std], acc_km_std[best_km_std], rewards_km_std[best_km_std], sil_km_std[best_km_std], bic_km_std[best_km_std]))
            f.write("MM+KM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}\n".format(best_km_mm + 2, ari_km_mm[best_km_mm], purity_km_mm[best_km_mm], nmi_km_mm[best_km_mm], acc_km_mm[best_km_mm], rewards_km_mm[best_km_mm], sil_km_mm[best_km_mm], bic_km_mm[best_km_mm]))
            f.write("RF+KM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}\n".format(best_km_rf + 2, ari_km_rf[best_km_rf], purity_km_rf[best_km_rf], nmi_km_rf[best_km_rf], acc_km_rf[best_km_rf], rewards_km_rf[best_km_rf], sil_km_rf[best_km_rf], bic_km_rf[best_km_rf]))
            f.write("RCA+KM: k = {0} , ARI = {1} , purity = {2} , NMI = {3} , ACC = {4} , Reward = {5} , SIL = {6} , BIC = {7}\n".format(best_km_rca + 2, ari_km_rca[best_km_rca], purity_km_rca[best_km_rca], nmi_km_rca[best_km_rca], acc_km_rca[best_km_rca], rewards_km_rca[best_km_rca], sil_km_rca[best_km_rca], bic_km_rca[best_km_rca]))
    plt.legend(loc="best")
    if show_plot:
        plt.show()
    else:
        plt.close()

    # Add legend
    legend_elements = [Line2D([0], [0], color='red', lw=4, label='SKM'),
                      Line2D([0], [0], color='purple', lw=4, label='KM'),
                      Line2D([0], [0], color='brown', lw=4, label='STD+KM'),
                      Line2D([0], [0], color='pink', lw=4, label='MM+KM'),
                      Line2D([0], [0], color='gray', lw=4, label='RF+KM'),
                      Line2D([0], [0], color='olive', lw=4, label='RCA+KM')]
    # Create the figure
    fig, ax = plt.subplots(figsize=(10,1))
    ax.legend(handles=legend_elements, loc='center', ncol=6)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.get_xaxis().set_ticks([])
    ax.get_yaxis().set_ticks([])
    if save_path is not None:
        plt.savefig(save_path_split[0] + "_legend." + save_path_split[1], bbox_inches="tight")
    if show_plot:
        plt.show()
    else:
        plt.close()


def experiment_runtime_rows(save_path=None):
    threecpo_results = []
    poissonL_results = []
    poissonC_results = []
    croinfo_results = []
    coclustmod_results = []
    coclustspecmod_results = []
    elbm_results = []
    selbm_results = []
    taucc_results = []
    step_size = 5
    for i in range(1, 52, step_size):
        X, L = load_synth_data(size = i*1000, random_state=1)
        print("Iteration", i, X.shape)
        # 3CPO
        a = time.time()
        threeCPO = ThreeCPO(3, n_init=10, random_state=1)
        threeCPO.fit(X)
        b = time.time()
        threecpo_results.append(b-a)
        # PoissonL
        a = time.time()
        poissonL = PoissonL(3, n_init=10, random_state=1)
        poissonL.fit(X)
        b = time.time()
        poissonL_results.append(b-a)
        # PoissonC
        a = time.time()
        poissonC = PoissonC(3, n_init=10, random_state=1)
        poissonC.fit(X)
        b = time.time()
        poissonC_results.append(b-a)
        # CROINFO
        a = time.time()
        croinfo = CoclustInfo(3, 3, n_init=10, random_state=1)
        croinfo.fit(X)
        b = time.time()
        croinfo_results.append(b-a)
        # CoclustMod
        a = time.time()
        coclustmod = CoclustMod(3, n_init=10, random_state=1)
        coclustmod.fit(X)
        b = time.time()
        coclustmod_results.append(b-a)
        # CoclustSpecMod
        a = time.time()
        coclustspecmod = CoclustSpecMod(3, n_init=10, random_state=1)
        coclustspecmod.fit(X)
        b = time.time()
        coclustspecmod_results.append(b-a)
        # ELBM
        a = time.time()
        elbm = CoclustELBMcem(3, 3, n_init=10, random_state=1)
        elbm.fit(X)
        b = time.time()
        elbm_results.append(b-a)
        # SELBM
        a = time.time()
        selbm = CoclustSELBMcem(3, 3, n_init=10, random_state=1)
        selbm.fit(X)
        b = time.time()
        selbm_results.append(b-a)
        # TauCC
        a = time.time()
        taucc = TauCC(random_state=1)
        taucc.fit(X)
        b = time.time()
        taucc_results.append(b-a)
    
    plt.plot(np.arange(len(threecpo_results)) * step_size, np.array(threecpo_results), label="3CPO", c="blue")
    plt.plot(np.arange(len(poissonL_results)) * step_size, np.array(poissonL_results), label="PoissonL", c="orange")
    plt.plot(np.arange(len(poissonC_results)) * step_size, np.array(poissonC_results), label="PoissonC", c="green")
    plt.plot(np.arange(len(croinfo_results)) * step_size, np.array(croinfo_results), label="CROINFO", c="cyan", linestyle="--")
    plt.plot(np.arange(len(coclustmod_results)) * step_size, np.array(coclustmod_results), label="CoclustMod", c="gold", linestyle="--")
    plt.plot(np.arange(len(coclustspecmod_results)) * step_size, np.array(coclustspecmod_results), label="CoclustSpecMod", c="lime", linestyle="--")
    plt.plot(np.arange(len(elbm_results)) * step_size, np.array(elbm_results), label="ELBM", c="salmon", linestyle="--")
    plt.plot(np.arange(len(selbm_results)) * step_size, np.array(selbm_results), label="SELBM", c="magenta", linestyle="--")
    plt.plot(np.arange(len(taucc_results)) * step_size, np.array(taucc_results), label="TauCC", c="peru", linestyle="--")
    #plt.legend(loc="lower right", fontsize=12)
    #plt.ylim([-0.1,1.1])
    plt.xlabel("# Rows (x1000)", fontsize=20)
    plt.ylabel("Runtime (s)", fontsize=20)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.gca().set_yscale('log')
    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight')
        _export_legend(plt.gca(), None, save_path)
    plt.show()
    return threecpo_results, poissonL_results, poissonC_results


def experiment_runtime_columns(save_path=None):
    threecpo_results = []
    poissonL_results = []
    poissonC_results = []
    croinfo_results = []
    coclustmod_results = []
    coclustspecmod_results = []
    elbm_results = []
    selbm_results = []
    taucc_results = []
    dims = []
    step_size = 5
    for i in range(0, 201, step_size):
        cluster_1 = [2,3,4,1] + [2] * i
        cluster_2 = [4,1,4,1] + [2] * i
        cluster_3 = [3,2,4,1] + [2] * i
        X, L = load_synth_data(size=1000, cluster_proportions=(cluster_1, cluster_2, cluster_3), random_state=1)
        print("Iteration", i, X.shape)
        dims.append(X.shape[1])
        # 3CPO
        a = time.time()
        threeCPO = ThreeCPO(3, n_init=10, random_state=1)
        threeCPO.fit(X)
        b = time.time()
        threecpo_results.append(b-a)
        # PoissonL
        a = time.time()
        poissonL = PoissonL(3, n_init=10, random_state=1)
        poissonL.fit(X)
        b = time.time()
        poissonL_results.append(b-a)
        # PoissonC
        a = time.time()
        poissonC = PoissonC(3, n_init=10, random_state=1)
        poissonC.fit(X)
        b = time.time()
        poissonC_results.append(b-a)
        # CROINFO
        a = time.time()
        croinfo = CoclustInfo(3, 3, n_init=10, random_state=1)
        croinfo.fit(X)
        b = time.time()
        croinfo_results.append(b-a)
        # CoclustMod
        a = time.time()
        coclustmod = CoclustMod(3, n_init=10, random_state=1)
        coclustmod.fit(X)
        b = time.time()
        coclustmod_results.append(b-a)
        # CoclustSpecMod
        a = time.time()
        coclustspecmod = CoclustSpecMod(3, n_init=10, random_state=1)
        coclustspecmod.fit(X)
        b = time.time()
        coclustspecmod_results.append(b-a)
        # ELBM
        a = time.time()
        elbm = CoclustELBMcem(3, 3, n_init=10, random_state=1)
        elbm.fit(X)
        b = time.time()
        elbm_results.append(b-a)
        # SELBM
        a = time.time()
        selbm = CoclustSELBMcem(3, 3, n_init=10, random_state=1)
        selbm.fit(X)
        b = time.time()
        selbm_results.append(b-a)
        # TauCC
        a = time.time()
        taucc = TauCC(random_state=1)
        taucc.fit(X)
        b = time.time()
        taucc_results.append(b-a)
    
    plt.plot(dims, np.array(threecpo_results), label="3CPO", c="blue")
    plt.plot(dims, np.array(poissonL_results), label="PoissonL", c="orange")
    plt.plot(dims, np.array(poissonC_results), label="PoissonC", c="green")
    plt.plot(dims, np.array(croinfo_results), label="CROINFO", c="cyan", linestyle="--")
    plt.plot(dims, np.array(coclustmod_results), label="CoclustMod", c="gold", linestyle="--")
    plt.plot(dims, np.array(coclustspecmod_results), label="CoclustSpecMod", c="lime", linestyle="--")
    plt.plot(dims, np.array(elbm_results), label="ELBM", c="salmon", linestyle="--")
    plt.plot(dims, np.array(selbm_results), label="SELBM", c="magenta", linestyle="--")
    plt.plot(dims, np.array(taucc_results), label="TauCC", c="peru", linestyle="--")
    #plt.legend(loc="lower right", fontsize=12)
    #plt.ylim([-0.1,1.1])
    plt.xlabel("# Columns", fontsize=20)
    plt.ylabel("Runtime (s)", fontsize=20)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.gca().set_yscale('log')
    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight')
        _export_legend(plt.gca(), None, save_path)
    plt.show()
    return threecpo_results, poissonL_results, poissonC_results


def experiment_coclustering():
    metrics = [EvaluationMetric("ACC", acc), EvaluationMetric("NMI", nmi), EvaluationMetric("ARI", ari)]
    datasets = [EvaluationDataset("Synth", load_synth_data),
                EvaluationDataset("Wholesales", load_wholesale_customers),
                EvaluationDataset("SportA", load_sport_articles),
                EvaluationDataset("Optdigits", load_optdigits),
                EvaluationDataset("BBCSports", load_bbc_sports),
                EvaluationDataset("BBCNews", load_bbc_news_summaries),
                EvaluationDataset("WebKB", load_webkb),
                EvaluationDataset("Reuters", load_reuters21578),
                EvaluationDataset("20NewsG", load_newsgroups),
                EvaluationDataset("MouseAtlas", load_mouse_cell_atlas),
                EvaluationDataset("GeneExp", load_gene_expression_cancer_rna_seq),
                EvaluationDataset("HDendritic", load_human_dendritic_cells)]
    algorithms =[EvaluationAlgorithm("CROINFO", CoclustInfo, params={"n_clusters":None, "n_col_clusters":None, "n_init":10}),
                EvaluationAlgorithm("CoclustMod", CoclustMod, params={"n_clusters":None, "n_init":10}),
                EvaluationAlgorithm("CoclustSpecMod", CoclustSpecMod, params={"n_clusters":None, "n_init":10}),
                EvaluationAlgorithm("ELBM", CoclustELBMcem, params={"n_clusters":None, "n_col_clusters":None, "n_init":10, "model":"Poisson"}),
                EvaluationAlgorithm("SELBM", CoclustSELBMcem, params={"n_clusters":None, "n_col_clusters":None, "n_init":10, "model":"Poisson"}),
                EvaluationAlgorithm("TauCC", TauCC)]
    df_results = evaluate_multiple_datasets(datasets, algorithms, metrics, 10, (np.mean, np.std), add_n_clusters=True, save_path="3cpo_results/experiment_coclustering.csv", save_intermediate_results=True, random_state=1)
    return df_results


def visualize_column_sets_optdigits():
    X, L = load_optdigits()
    n_clusters = np.unique(L).shape[0]
    threeCPO = ThreeCPO(n_clusters, n_init=10)
    threeCPO.fit(X)
    print("Reward", threeCPO.reward_, " / Iterations", threeCPO.n_iter_)
    print("Column partitions", threeCPO.c_one_.sum(), threeCPO.c_zero_.sum(), threeCPO.c_minus_.sum())
    print("NMI", nmi(L, threeCPO.labels_))
    print("ARI", ari(L, threeCPO.labels_))
    print("ACC", acc(L, threeCPO.labels_))
    image = np.zeros(X.shape[1])
    image[threeCPO.c_zero_] = 1
    image[threeCPO.c_minus_] = 2
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(image.reshape((8, 8)), vmin=0, vmax=2)
    plt.show()


def visualize_outlier_optdigits():
    X, L = load_optdigits()
    n_clusters = np.unique(L).shape[0]
    threeCPO = ThreeCPO(n_clusters, n_init=10, outliers=True).fit(X)
    print("Reward", threeCPO.reward_, " / Iterations", threeCPO.n_iter_)
    print("Column partitions", threeCPO.c_one_.sum(), threeCPO.c_zero_.sum(), threeCPO.c_minus_.sum())
    print("amount outliers", metric_n_outliers(L, threeCPO.labels_))
    print("NMI", nmi(L, threeCPO.labels_))
    print("ARI", ari(L, threeCPO.labels_))
    print("ACC", acc(L, threeCPO.labels_))
    print("NMI w/o Outliers", nmi_wo_outliers(L, threeCPO.labels_))
    print("ARI w/o Outliers", ari_wo_outliers(L, threeCPO.labels_))
    print("ACC w/o Outliers", acc_wo_outliers(L, threeCPO.labels_))
    cm = ConfusionMatrix(L, threeCPO.labels_)
    print(cm.confusion_matrix)
    outliers = np.where(threeCPO.labels_ == -1)[0]
    for i, o in enumerate(outliers):
        if i > 20:
            break
        plot_image(X[o], True, (8,8), title=f"label = {threeCPO.labels_[o]} - gt label = {L[o]}")


def visualize_zero_column_distribution(X, L, save_path=None):
    n_clusters = len(np.unique(L))
    n_zeros_per_column = (X == 0).sum(0)
    plt.hist(n_zeros_per_column, bins = min(n_zeros_per_column.max()-n_zeros_per_column.min() + 1, 50))
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.title("# Zero entries per column in $X$", fontdict = {'fontsize' : 20})
    plt.gca().ticklabel_format(useOffset=False)
    plt.gca().xaxis.get_major_locator().set_params(integer=True)
    plt.gca().yaxis.get_major_locator().set_params(integer=True)
    if save_path is not None:
        save_splits = save_path.split(".")
        plt.savefig(save_splits[0] + "_original." + save_splits[1], bbox_inches='tight')
    plt.show()
    
    threeCPO = ThreeCPO(n_clusters, n_init=10).fit(X)
    print("ARI", ari(L, threeCPO.labels_))
    n_zeros_c_one = (X[:, threeCPO.c_one_] == 0).sum(0)
    print("C_one:", threeCPO.c_one_.sum(), "n zero cols:", n_zeros_c_one)
    plt.hist(n_zeros_c_one, bins = min(n_zeros_c_one.max()-n_zeros_c_one.min() + 1, 50))
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.title("# Zero entries per column in $C_1$", fontdict = {'fontsize' : 20})
    plt.gca().ticklabel_format(useOffset=False)
    plt.gca().xaxis.get_major_locator().set_params(integer=True)
    plt.gca().yaxis.get_major_locator().set_params(integer=True)
    if save_path is not None:
        save_splits = save_path.split(".")
        plt.savefig(save_splits[0] + "_c_one." + save_splits[1], bbox_inches='tight')
    plt.show()
    if threeCPO.c_zero_.sum() > 1:
        n_zeros_c_zero = (X[:, threeCPO.c_zero_] == 0).sum(0)
        print("C_zero:", threeCPO.c_zero_.sum(), "n zero cols:", n_zeros_c_zero)
        plt.hist(n_zeros_c_zero, bins = min(n_zeros_c_zero.max()-n_zeros_c_zero.min() + 1, 50))
        plt.xticks(fontsize=15)
        plt.yticks(fontsize=15)
        plt.title("# Zero entries per column in $C_0$", fontdict = {'fontsize' : 20})
        plt.gca().ticklabel_format(useOffset=False)
        plt.gca().xaxis.get_major_locator().set_params(integer=True)
        plt.gca().yaxis.get_major_locator().set_params(integer=True)
        if save_path is not None:
            save_splits = save_path.split(".")
            plt.savefig(save_splits[0] + "_c_zero." + save_splits[1], bbox_inches='tight')
        plt.show()
    else:
        print("C_zero is empty. Plot will be skipped")
    if threeCPO.c_minus_.sum() > 1:
        n_zeros_c_minus = (X[:, threeCPO.c_minus_] == 0).sum(0)
        print("C_minus:", threeCPO.c_minus_.sum(), "n zero cols:", n_zeros_c_minus)
        plt.hist(n_zeros_c_minus, bins = min(n_zeros_c_minus.max()-n_zeros_c_minus.min() + 1, 50))
        plt.xticks(fontsize=15)
        plt.yticks(fontsize=15)
        plt.title("# Zero entries per column in $C_-$", fontdict = {'fontsize' : 20})
        plt.gca().ticklabel_format(useOffset=False)
        plt.gca().xaxis.get_major_locator().set_params(integer=True)
        plt.gca().yaxis.get_major_locator().set_params(integer=True)
        if save_path is not None:
            save_splits = save_path.split(".")
            plt.savefig(save_splits[0] + "_c_minus." + save_splits[1], bbox_inches='tight')
        plt.show()
    else:
        print("C_minus is empty. Plot will be skipped")


def get_data_info():
    for dataloader in [load_synth_data, load_wholesale_customers, load_sport_articles, load_optdigits, load_bbc_sports, load_bbc_news_summaries, load_webkb, load_reuters21578, load_newsgroups, load_mouse_cell_atlas, load_gene_expression_cancer_rna_seq, load_human_dendritic_cells]:
        X, L = dataloader()
        ratio_0 = np.round((X==0).sum() / (X.shape[0] * X.shape[1]) * 100, 0)
        un_L, size_L = np.unique(L, return_counts=True)
        ratio_size = np.round(np.min(size_L)/np.max(size_L), 2)
        print("{0} & ${1}$ & ${2}$ & ${3}$ & $[{4},{5}]$ & ${6}%$ & ${7}$".format(dataloader.__name__, X.shape[0], X.shape[1], len(un_L), X.min(), X.max(), ratio_0, ratio_size))
