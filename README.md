# MORPHEUS: Million-Scale Time-Series Clustering Entirely in the Frequency Domain

This repository contains PM (Phase Morphing), a frequency-domain-only distance measure, MORPHEUS, a frequency-domain-only
clustering algorithm, and the baselines they are compared with.

Note: all methods are implemented in Python with Numba and run single-threaded, pinned to one CPU core.

## Setting up the environment

```shell
conda create -n MORPHEUS python=3.10
conda activate MORPHEUS
pip install -r requirements.txt
```

## Time-Series Distances Evaluation

Code is under the [Distance_Measure](Distance_Measure) folder.

### 1. Getting the datasets

1-NN classification uses the 128 datasets of the UCR archive with their predefined train-test split, in this layout
(comma-separated text, one series per line, the label first; equal length, no missing values). The preprocessed archive is
available as [UCR_DATASETS.zip](https://drive.google.com/file/d/1aeVgiWmLgrzV3N_a2LzSDDYJQsc5gshL/view?usp=sharing) (327 MB);
unzip it in the repository root:

```
UCR_DATASETS/
  Coffee/
    Coffee_TRAIN
    Coffee_TEST
```

Every series is Z-score normalized by the code.

### 2. Running classification experiments

Run [Distance_Measure/main.py](Distance_Measure/main.py) with the following arguments:
- `-d` or `--data` - path to the data directory
- `-m` or `--metric` - `PM`, `ED`, `SBD`, `PER`, `TROUT`, `PhaseSlope`, `PM_Mauto`, `PM_Mmin`
- `-p` or `--problem` - dataset name (default: every dataset)
- `-e` or `--energy` - energy ratio of PM (default 0.99)
- `-i` or `--itr` - iteration number
- `-s` or `--save_path` - path to save results

Example 1: PM on one dataset

```shell
python3 Distance_Measure/main.py -d $DATASET_DIR$ -m PM -p Coffee -i 1 -s $SAVE_DIR$
```

Example 2: PM on every dataset with energy ratio 0.95

```shell
python3 Distance_Measure/main.py -d $DATASET_DIR$ -m PM -e 0.95 -i 1 -s $SAVE_DIR$
```

All distance experiments of the paper (five iterations, one core):

```shell
DATA=$DATASET_DIR$ SAVE=$SAVE_DIR$ bash Distance_Measure/run_distance.sh
```

### 3. Calling PM from Python

Run from the `Distance_Measure` folder. The number of retained bins is selected once from the training set.

```python
from utils import load_dataset
from distance_measures.frequency_domain.PM import auto_truncation, transform, pm_distance_matrix, pm_distance

X_train, y_train, X_test, y_test = load_dataset("./UCR_DATASETS", "Coffee")

R_train, M = auto_truncation(X_train, rho=0.99)   # Algorithm 2
R_test = transform(X_test, M)
D = pm_distance_matrix(R_test, R_train)           # Algorithm 1, shape (n_test, n_train)
accuracy = (y_train[D.argmin(axis=1)] == y_test).mean()

d = pm_distance(X_test[0], X_train[0], M)         # one pair
```

## Time-Series Clustering

Code is under the [Clustering](Clustering) folder.

### 1. Getting the datasets

Clustering uses the 128 UCR datasets with train and test merged and every series Z-score normalized, one folder per dataset:

```
z_norm_uni_data_concat/
  Coffee/
    Coffee_DATA.h5     # key "data", shape (N, L, 1)
    Coffee_LABEL.h5    # key "data", shape (N,)
```

This is the format of the [MUFASA repository](https://github.com/TheDatumOrg/MUFASA), which provides a
[download link](https://drive.google.com/file/d/1_5RmFtmWPY6olFYpgVNSxoG5bWTnmrIz/view?usp=sharing) for the preprocessed archive.

### 2. Running clustering experiments

Run [Clustering/Running_baseline_iter_univariate.py](Clustering/Running_baseline_iter_univariate.py) with the following arguments:
- `-p` or `--path` - path to the dataset directory
- `-a` or `--algo` - `MORPHEUS`, `k-Shape`, `FASA`, `k-Means`, `DFT-kMeans`, `PER-HC`, `FCM`
- `-i` or `--itr` - iteration number (seeds the random initialization)
- `-s` or `--save_path` - path to save results
- `-e` or `--energy` - energy ratio of MORPHEUS (default 0.99)
- `-d` or `--datasets` - comma-separated dataset names (default: every dataset)

Example 1: Run MORPHEUS

```shell
python3 Clustering/Running_baseline_iter_univariate.py -p $DATASET_DIR$ -a MORPHEUS -i 1 -s $SAVE_DIR$
```

Example 2: Run FASA on two datasets

```shell
python3 Clustering/Running_baseline_iter_univariate.py -p $DATASET_DIR$ -a FASA -d Coffee,ECG200 -i 1 -s $SAVE_DIR$
```

All clustering experiments of the paper (five iterations, one core):

```shell
DATA=$DATASET_DIR$ SAVE=$SAVE_DIR$ bash Clustering/run_clustering.sh
```

### 3. Calling MORPHEUS from Python

Run from the `Clustering` folder.

```python
from sklearn.metrics import adjusted_rand_score
from utils import load_dataset
from MORPHEUS.MORPHEUS import MORPHEUS

X, y = load_dataset("./z_norm_uni_data_concat", "Coffee")
labels, centroids = MORPHEUS(X, n_clusters=len(set(y.tolist())), rho=0.99, seed=0)
print(adjusted_rand_score(y, labels))
```

The Python call draws its own random initialization from `seed`. The experiment script uses an initialization determined by the
dataset name and the iteration number, which is shared by all partitional methods.

## Experimental settings

| Setting | Value |
|---|---|
| Datasets | 128 UCR datasets, Z-score normalized |
| Distance evaluation | 1-NN on the predefined train-test split |
| Clustering | train and test merged; number of clusters = number of classes |
| Maximum iterations | 100 |
| Initialization | random, the same for the partitional methods; results averaged over five iterations |
| Energy ratio | 0.99 (sensitivity: 0.95, 0.90) |
| Number of bins of PM | selected from the training set |
| Hardware use | one CPU core, one thread |
| Runtime | wall-clock, including the offline Fourier transform; compilation excluded |
| Baseline parameters | DFT k-Means: energy 0.99; FCM: cepstral coefficients, m = 2, p = ceil(sqrt(L)); PER-HC: complete linkage |
