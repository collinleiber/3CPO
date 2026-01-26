import numpy as np
from sklearn.utils import check_random_state
from clustpy.data import load_optdigits as load_optdigits_clustpy, load_sport_articles as load_sport_articles_clustpy, \
        load_wholesale_customers as load_wholesale_customers_clustpy, \
        load_gene_expression_cancer_rna_seq as load_gene_expression_cancer_rna_seq_clustpy, \
        load_newsgroups as load_newsgroups_clustpy, load_reuters21578 as load_reuters21578_clustpy, \
        load_webkb as load_webkb_clustpy
import os
from clustpy.data._utils import _transform_text_data
import pandas as pd


def load_optdigits(downloads_path: str = None):
    # Source: https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits
    data, labels = load_optdigits_clustpy(return_X_y=True, downloads_path=downloads_path)
    return data, labels


def load_sport_articles(downloads_path: str = None):
    # Source: https://archive.ics.uci.edu/dataset/450/sports+articles+for+objectivity+analysis
    data, labels = load_sport_articles_clustpy(return_X_y=True, downloads_path=downloads_path)
    return data, labels


def load_gene_expression_cancer_rna_seq(downloads_path: str = None):
    # Source: https://archive.ics.uci.edu/dataset/401/gene+expression+cancer+rna+seq
    data, labels = load_gene_expression_cancer_rna_seq_clustpy(return_X_y=True, downloads_path=downloads_path)
    data = np.round(data, 0)
    return data, labels


def load_wholesale_customers(downloads_path: str = None):
    # Source: https://archive.ics.uci.edu/dataset/292/wholesale+customers
    data, labels = load_wholesale_customers_clustpy(return_X_y=True, downloads_path=downloads_path)
    labels = labels[:, 0]
    return data, labels
    

def load_newsgroups(use_tfidf: bool = False):
    # Source: https://archive.ics.uci.edu/dataset/113/twenty+newsgroups / https://archive.ics.uci.edu/dataset/137/reuters+21578+text+categorization+collection
    data, labels = load_newsgroups_clustpy(use_tfidf=use_tfidf, use_stemming=True, use_stop_words=False, max_df=1., min_df=1, max_features=2000, min_variance=0, return_X_y=True)
    return data, labels


def load_webkb(use_tfidf: bool = False, downloads_path: str = None):
    # Source: https://www.cs.cmu.edu/~webkb/
    data, labels = load_webkb_clustpy(use_universities=None, use_categories=("student", "staff", "project", "faculty", "department", "course"), use_tfidf=use_tfidf, use_stemming=True, use_stop_words=False, max_df=1., min_df=1, max_features=2000, min_variance=0, return_X_y=True, downloads_path=downloads_path)
    labels = labels[:, 0]
    return data, labels


def load_reuters21578(use_tfidf: bool = False, downloads_path: str = None):
    # Source: https://archive.ics.uci.edu/dataset/137/reuters+21578+text+categorization+collection
    data, labels = load_reuters21578_clustpy(use_tfidf=use_tfidf, use_stemming=True, use_stop_words=False, max_df=1., min_df=1, max_features=2000, min_variance=0, return_X_y=True, downloads_path=downloads_path)
    return data, labels


def load_synth_data(size=1000, cluster_proportions = [(2,3,4,1), (4,1,4,1), (3,2,4,1)], max_cluster_random = 30, max_noise_random=15, 
                    noise_const=20, max_jitter=5, amount_jitter=.2, random_state = 42):
    random_state = check_random_state(random_state)
    n_clusters = len(cluster_proportions)
    n_cluster_features = len(cluster_proportions[0])
    if max_noise_random is None:
        max_noise_random = []
    elif type(max_noise_random) is int:
        max_noise_random = [max_noise_random]
    n_total_features = n_cluster_features + len(max_noise_random)
    avg_cluster_sizes = size // n_clusters
    labels = np.zeros(size, dtype=int) + n_clusters - 1
    data = np.zeros((size, n_total_features))
    for clust in range(n_clusters):
        labels[clust * avg_cluster_sizes:(clust+1) * avg_cluster_sizes] = clust
        cluster_size = (labels==clust).sum()
        basic_cluster_values = random_state.randint(1, max_cluster_random + 1, cluster_size)
        for i in range(n_cluster_features):
            data[labels==clust, i] = basic_cluster_values * cluster_proportions[clust][i]
    for i, max_random in enumerate(max_noise_random):
        data[:, -(i+1)] = random_state.randint(0, max_random + 1, size)
    if noise_const != None:
        data = np.c_[data, [noise_const] * size]
    # Add noise
    is_noise = random_state.rand(data.shape[0], data.shape[1]) < amount_jitter 
    noise_value = random_state.randint(1, max_jitter + 1, data.shape)
    data[is_noise] += noise_value[is_noise]
    # Shuffle data
    random_order = np.arange(size)
    random_state.shuffle(random_order)
    data = data[random_order]
    labels = labels[random_order]
    # Return data
    return data, labels


def load_bbc_news_summaries(use_tfidf: bool = False):
    # Source: http://mlg.ucd.ie/datasets/bbc.html
    path = "bbc/"
    labels = []
    texts = []
    topics = ["business", "entertainment", "politics", "sport", "tech"]
    for i, topic in enumerate(topics):
        inner_directory = path + topic + "/"
        files = os.listdir(inner_directory)
        for file in files:
            with open(inner_directory + file, "r") as f:
                lines = f.read()
                texts.append(lines)
                labels.append(i)
    # Transform raw data
    data = _transform_text_data(texts, use_tfidf, True, False, 1., 1, 2000, 0, False)
    labels = np.array(labels)
    # Return values
    return data, labels


def load_bbc_sports(use_tfidf: bool = False):
    # Source: http://mlg.ucd.ie/datasets/bbc.html
    path = "bbcsport/"
    labels = []
    texts = []
    topics = ["athletics", "cricket", "football", "rugby", "tennis"]
    for i, topic in enumerate(topics):
        inner_directory = path + topic + "/"
        files = os.listdir(inner_directory)
        for file in files:
            with open(inner_directory + file, "r") as f:
                lines = f.read()
                texts.append(lines)
                labels.append(i)
    # Transform raw data
    data = _transform_text_data(texts, use_tfidf, True, False, 1., 1, 2000, 0, False)
    labels = np.array(labels)
    # Return values
    return data, labels


def load_mouse_cell_atlas():
    # Source: https://github.com/JinmiaoChenLab/Batch-effect-removal-benchmarking/tree/master/Data/dataset2
    df = pd.read_csv("mouse_cell_atlas.txt", sep="\t")
    # 11 cell types
    cell_types = [c.split("_")[0] for c in df.columns.tolist()]
    _, L = np.unique(cell_types, return_inverse=True)
    X = df.values.T
    # Return values
    return X, L
    
def load_human_dendritic_cells():
    # Source: https://github.com/JinmiaoChenLab/Batch-effect-removal-benchmarking/tree/master/Data/dataset1
    df = pd.read_csv("human_dendritic_cells.txt", sep="\t")
    # 4 cell types
    cell_types = [c.split("_")[0] for c in df.columns.tolist()]
    A, L = np.unique(cell_types, return_inverse=True)
    X = df.values.T
    X = np.round(X, 0)
    # Return values
    return X, L


def load_mouse_hematoppietic_stem():
    # Source: https://github.com/JinmiaoChenLab/Batch-effect-removal-benchmarking/tree/master/Data/dataset10
    df_1 = pd.read_csv("mouse_hematoppietic_stem_1.txt", sep="\t")
    df_celltype_1 = pd.read_csv("mouse_hematoppietic_stem_celltype_1.txt", sep="\t")
    df_2 = pd.read_csv("mouse_hematoppietic_stem_2.txt", sep="\t")
    df_celltype_2 = pd.read_csv("mouse_hematoppietic_stem_celltype_2.txt", sep="\t")
    assert all(df_1.columns[1:] == df_celltype_1.CellId)
    assert all(df_2.columns[1:] == df_celltype_2.CellId)
    assert len(df_1.columns[1:].unique()) == len(df_celltype_1)
    assert len(df_2.columns[1:].unique()) == len(df_celltype_2)
    # 7 cell types
    _, L_1 = np.unique(df_celltype_1.CellType, return_inverse=True)
    _, L_2 = np.unique(df_celltype_2.CellType, return_inverse=True)
    L = np.r_[L_1, L_2]
    X_1 = df_1.values.T[1:]
    X_2 = df_2.values.T[1:]
    X = np.r_[X_1, X_2]
    X = X.astype(int)
    # Return values
    return X, L
