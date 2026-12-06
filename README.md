# Machine Learning From Scratch

Classical machine learning and numerical optimisation implemented with NumPy only
(linear algebra included), applied to the **Wisconsin Diagnostic Breast Cancer** dataset
(569 tumours, 30 features, 37% malignant).

What is built from scratch:

| Area | Implemented |
|---|---|
| Linear algebra | classical and modified Gram-Schmidt, QR, back-substitution, SVD, truncated SVD (Eckart-Young), Moore-Penrose pseudo-inverse |
| Objectives | least squares and binary cross-entropy, each with value, gradient and Hessian, plus ridge (Tikhonov) regularisation |
| Optimizers | gradient descent, steepest descent, linear and nonlinear (Fletcher-Reeves) conjugate gradient, damped Newton, mini-batch SGD, closed-form QR, projected gradient, Uzawa |
| Step-size rules | fixed, Armijo backtracking, Goldstein, exact step for quadratics |
| Models | least-squares classifier, logistic regression, KNN (4 distances, uniform or distance-weighted), PCA |
| Evaluation | stratified split, stratified k-fold CV, pipeline, accuracy / precision / recall / specificity / F1 / ROC-AUC |

scikit-learn appears only as two reference baselines (SVM and random forest) and in the tests,
where every from-scratch component is checked against NumPy or scikit-learn.

## Results

Test set: 113 patients held out before any modelling. CV: 5-fold stratified on the 456
training patients. Hyper-parameters were chosen by CV on the training set only, and the
test set was used once.

**Best model by cross-validation: logistic regression** (ridge λ = 0.01).
It scores 98.2% CV accuracy, and 98.2% test accuracy with 1 missed cancer out of 42.
The model chosen by the rule (CV accuracy, then CV ROC-AUC), PCA(10) + logistic regression,
is tied on CV and gets 97.4% on test.

![Model comparison](figures/model_comparison.png)

| Model | CV accuracy (%) | Test accuracy (%) | Test recall (%) | Test specificity (%) | Test ROC-AUC | Missed cancers (FN) |
|---|---|---|---|---|---|---|
| **Logistic regression** (any converged optimizer) | **98.2 ± 1.1** | **98.2** | **97.6** | 98.6 | 0.997 | **1** |
| Logistic regression, PCA(10) | 98.2 ± 1.1 | 97.4 | 95.2 | 98.6 | 0.996 | 2 |
| SVM, RBF kernel (scikit-learn) | 97.8 ± 1.0 | 98.2 | 97.6 | 98.6 | 0.998 | 1 |
| KNN, k = 3, Euclidean | 97.2 ± 1.1 | 97.4 | 92.9 | 100.0 | 0.984 | 3 |
| KNN, k = 3, Minkowski p = 3 | 97.2 ± 0.9 | 95.6 | 90.5 | 98.6 | 0.981 | 4 |
| KNN, k = 3, Manhattan | 96.5 ± 0.8 | 97.4 | 95.2 | 98.6 | 0.985 | 2 |
| Least-squares classifier (exact solution) | 96.5 ± 0.8 | 93.8 | 83.3 | 100.0 | 0.994 | 7 |
| KNN, k = 3, Chebyshev | 95.0 ± 2.0 | 91.1 | 83.3 | 95.8 | 0.982 | 7 |
| Random forest (scikit-learn) | 95.0 ± 2.3 | 97.4 | 95.2 | 98.6 | 0.990 | 2 |

All 21 configurations, with precision, F1 and confusion counts, are in
[`results/metrics.csv`](results/metrics.csv).

What the numbers say:

* **Logistic regression is the right model for this data.** It matches the RBF SVM with a
  model of 31 interpretable coefficients.
* **The least-squares classifier misses too many cancers** (7 of 42). Its ROC-AUC is
  still 0.994, so the ranking is good; the problem is that a squared loss on 0/1 targets puts
  the 0.5 threshold in the wrong place.
* **With 113 test patients, one patient is 0.9 percentage points.** Differences under about
  2 points are within noise. The CV standard deviations (about 1 point) make the same case.
  Random forest is a good example: 95.0% CV but 97.4% on test.

![Confusion matrix](figures/confusion_matrix.png)

### Optimizer comparison

Every optimizer of a family minimises **the same objective**, so the converged ones reach the
same parameters and the same predictions. They differ only in how fast they get there, which is
what the [benchmark below](#optimizer-and-step-size-benchmark) measures:

![Convergence](figures/convergence.png)

The least-squares Hessian has condition number about 10⁵, because many features are almost
collinear (radius, perimeter and area are pairwise correlated at r ≥ 0.98; see
`figures/correlation_matrix.png`). In training, first-order methods stop at the 5,000-iteration
cap before converging, linear CG needs 59 iterations, and Newton or QR need 1. The logistic
objective is better conditioned thanks to its ridge term, which also keeps Newton's Hessian
invertible.

### Hyper-parameter search (training set only)

![Hyper-parameter search](figures/hyperparameter_search.png)

| Hyper-parameter | Grid | Chosen |
|---|---|---|
| KNN k | 1, 3, ..., 31 | 3 |
| Ridge λ, least squares | 0, 1e-4, ..., 1 | 0 |
| Ridge λ, logistic regression | 0, 1e-4, ..., 1 | 0.01 |

### Data

![PCA](figures/pca.png)

The two classes separate mostly along the first principal component (44% of variance), and
10 components keep 95% of the variance.

## Optimizer and step-size benchmark

`python scripts/benchmark.py` (about 30 s) asks every method the same question: **how much work
does it take to reduce the suboptimality f(θ) − f\* by a factor of 10⁸**, starting from θ = 0?
f\* comes from an exact solver (QR for least squares, Newton run to machine precision for
logistic regression). Work is counted four ways:

* iterations;
* gradient evaluations;
* function evaluations made **by the line search** (the loss recorded once per iteration
  for the history is not counted);
* Hessian evaluations, plus wall-clock time (best of 7 runs).

The counting needs no change to the library. The objective is wrapped in a subclass of its own
class, so type checks such as `ExactQuadratic`'s still pass, and each step rule is wrapped in a
counting decorator. Full results are in [`results/benchmark.csv`](results/benchmark.csv) and
[`results/benchmark_sgd.csv`](results/benchmark_sgd.csv). Counts are deterministic; times depend
on the machine.

### 1. Conditioning

Synthetic least squares (n = 1,000, d = 100) where the Hessian's eigenvalues are spread from
1 down to 1/κ, so L = 1 and the fixed step is exactly 1/L.

![Conditioning benchmark](figures/benchmark_conditioning.png)

| Iterations to target | κ = 10 | 10² | 10³ | 10⁴ | 10⁵ |
|---|---|---|---|---|---|
| GD, fixed step 1/L | 64 | 550 | 4,500 | – | – |
| GD + Armijo | 64 | 550 | 4,500 | – | – |
| GD + Goldstein | 22 | 152 | 1,135 | 11,214 | – |
| Steepest descent (exact step) | 34 | 277 | 2,242 | – | – |
| Linear CG (exact step) | 14 | 37 | 80 | 166 | 330 |
| Nonlinear CG + Armijo | 24 | 79 | 233 | 694 | 2,075 |
| Newton | 1 | 1 | 1 | 1 | 1 |

– = not reached within 20,000 iterations.

* **Gradient descent costs grow in proportion to κ** (slope 1 on the log-log plot), whatever
  the step rule. The textbook bound κ·ln(10⁸) is about 4× pessimistic here, but it has the right slope.
* **Armijo gives exactly the same iterates as the fixed step here.** With L = 1 its first trial
  step α = 1 always passes the sufficient-decrease test. It only adds two function evaluations
  per iteration (3× the oracle calls). A line search pays off when L is unknown or pessimistic
  (next section).
* **The exactly optimal step is not the best step.** Steepest descent halves the iterations of
  1/L but still zig-zags. Goldstein, which can also *lengthen* a step that is too short, needs
  half as many iterations again and is the only gradient method to reach κ = 10⁴.
* **Conjugate gradient grows like √κ** (slope ½): 14 to 330 iterations across four orders of
  magnitude. In exact arithmetic it would finish within d = 100 steps; at κ = 10⁵ rounding
  errors erode conjugacy and it needs 330. Nonlinear CG (Armijo instead of the exact step)
  follows the same √κ slope with 2 to 6× more iterations.
* **Newton solves any quadratic in one step**, but each step forms and solves a d × d system
  (O(nd² + d³)). That is cheap at d = 100 and prohibitive at d = 10⁵.

### 2. Logistic regression on the real data

Ridge λ = 0.01, 456 training samples, 31 parameters. Here L = λ_max(XᵀX/n)/4 + λ = 3.32 is a
global worst-case bound: the sigmoid's curvature reaches 1/4 only where p = ½.

![Logistic benchmark](figures/benchmark_logistic.png)

| Method | Iterations | Gradients | Line-search f evals | Hessians | Time (ms)* |
|---|---|---|---|---|---|
| GD, fixed step 1/L | 1,670 | 1,671 | 0 | 0 | 426 |
| GD + Armijo | 511 | 512 | 1,022 | 0 | 188 |
| GD + Goldstein | 34 | 35 | 174 | 0 | 19 |
| Nonlinear CG + Armijo | 74 | 75 | 148 | 0 | 27 |
| Newton + Armijo | 7 | 8 | 14 | 7 | 5.2 |
| Newton, pure (step 1) | 7 | 8 | 0 | 7 | 3.5 |

\* Best of 7 interleaved runs on a laptop. Absolute times varied by about 3× between sessions,
but the ratios between methods stayed stable.

* **Here the line searches win.** 1/L is too cautious away from p = ½. Armijo starts at α = 1,
  takes 3× fewer iterations and is about 2× faster despite its extra evaluations. Goldstein
  lengthens steps further: 34 iterations, about 20× faster than the fixed step.
* **Newton is the fastest**: 7 iterations, about 4× faster than Goldstein and 100× faster than
  fixed-step GD, because with 31 parameters a Hessian is cheap. Damping costs 2 function
  evaluations per iteration and is never needed from θ = 0 (the pure step converges with the same iterates), but it is cheap
  insurance. The summer version's undamped, unregularised Newton scored 89%.

### 3. SGD learning-rate schedule

`SGD` uses lr_t = lr / (1 + decay · epoch) with mini-batches of 32. Gap to f\* after 100 epochs,
mean ± std over 5 seeds:

![SGD schedules](figures/benchmark_sgd.png)

| Starting lr | constant (decay 0) | 1/(1 + 0.1·epoch) (default) | 1/(1 + epoch) |
|---|---|---|---|
| 0.1 | 8.2e-5 ± 3.3e-5 | 2.2e-3 ± 4.9e-5 | 2.5e-2 ± 1.7e-4 |
| 0.5 | 1.1e-3 ± 1.0e-3 | **2.6e-5 ± 7.4e-6** | 1.9e-3 ± 9.5e-5 |
| 2.0 | 3.3e-2 ± 3.0e-2 | 1.5e-4 ± 1.3e-4 | 7.4e-5 ± 4.2e-5 |

* **A constant learning rate stalls at a noise floor that grows with lr** (8e-5, 1e-3 and 3e-2).
  It never converges to f\*, and its seeds disagree (large std).
* **1/(1 + epoch) decays too fast**: the steps shrink before the iterate arrives, so it only
  works with a large initial lr.
* **The default 1/(1 + 0.1·epoch) gives the best result overall** (lr 0.5) and is the most
  robust across learning rates.
* **Every SGD run beats full-batch GD at equal passes over the data** (GD reaches 3.2e-3 after
  100 gradients). But no SGD run gets near the 10⁻⁸ that Newton reaches in 7 iterations. SGD's
  advantage needs a large n; with 456 samples a second-order method is the right tool.

## Design: polymorphism instead of `if/elif`

The summer version picked algorithms with strings
(`LinearRegression(method="gd_variable", line_search_method="armijo")`) and long `if/elif`
chains inside every model. Now each choice is an object that implements a small interface,
and the code that uses it never checks which concrete class it has.

```
Configurable                          get_params / clone / repr
├── BaseEstimator                     fit
│   ├── Transformer                   transform           StandardScaler, MinMaxScaler, PCA
│   └── Predictor                     predict
│       ├── LinearModel               fit() written once:  objective + optimizer
│       │   ├── LinearRegression ── LeastSquaresClassifier
│       │   └── LogisticRegression
│       └── Classifier                score               KNN, Pipeline, SklearnClassifier
├── Optimizer                         minimize(objective, theta0)
│   ├── LineSearchOptimizer           the loop, written once
│   │   ├── GradientDescent           d = -g
│   │   ├── ConjugateGradient         d = -g + beta d_prev
│   │   ├── Newton                    H d = -g
│   │   └── ProjectedGradientDescent  + projection after each step
│   ├── SGD
│   └── LeastSquaresQR
├── StepRule                          FixedStep, Armijo, Goldstein, ExactQuadratic
└── Distance                          Euclidean, Manhattan, Chebyshev, Minkowski

Objective                             value / gradient / hessian / subset
├── QuadraticObjective ── LeastSquares
└── Logistic
```

Choosing an algorithm is now composition:

```python
from mlscratch import *

LogisticRegression(Newton(Armijo()), l2=0.01)                   # damped Newton
LogisticRegression(GradientDescent(Goldstein()), l2=0.01)      # GD with Goldstein line search
LeastSquaresClassifier(GradientDescent(ExactQuadratic()))       # steepest descent
LeastSquaresClassifier(ConjugateGradient(ExactQuadratic()))     # linear CG
KNN(k=3, distance=Minkowski(p=3), weighted=True)

model = Pipeline([("scale", StandardScaler()), ("pca", PCA(10)),
                  ("model", LogisticRegression(l2=0.01))])
cross_validate(model, X_train, y_train)    # works for any of the above, or an sklearn model
```

New behaviour means a new class, not another `elif`. A new line search is a `StepRule`
subclass that works with every optimizer at once. Three classic algorithms needed no code of
their own: steepest descent is `GradientDescent(step=ExactQuadratic())`, linear CG is
`ConjugateGradient(step=ExactQuadratic())`, and damped Newton is `Newton(step=Armijo())`.

## Project structure

```
pyproject.toml                package metadata: pip install -e .
requirements.txt              pinned versions for exact reproduction
data/breast_cancer.csv        WDBC dataset (UCI)
src/mlscratch/
  base.py                     interfaces: Configurable, BaseEstimator, Transformer, Predictor, Classifier
  linalg.py                   Gram-Schmidt, QR, back-substitution, SVD, pseudo-inverse
  objectives.py               LeastSquares, Logistic (+ ridge)
  optim.py                    step rules and optimizers
  models.py                   linear models, KNN + distances, PCA, scikit-learn adapter
  preprocessing.py            data loading, scalers, stratified split, Pipeline
  evaluation.py               metrics, ROC-AUC, stratified cross-validation
  visualization.py            figures
scripts/train.py              trains and evaluates every model: results/metrics.csv + figures
scripts/benchmark.py          optimizer / step-size / SGD-schedule benchmark: results/benchmark*.csv
tests/test_mlscratch.py       29 checks against NumPy / scikit-learn
notebooks/exploration.ipynb   exploratory data analysis
results/                      metrics.csv, run_info.json, benchmark.csv, benchmark_sgd.csv
figures/                      generated by the two scripts
```

## Reproduce

Requires Python 3.12 (3.10+ works for the library). Always work inside a virtual environment,
so the pinned versions never clash with other projects.

**Windows (PowerShell)**

```powershell
git clone https://github.com/Zanteni/Machine-Learning-From-Scratch.git
cd Machine-Learning-From-Scratch

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt   # exact versions used for the published results
python -m pip install -e .                  # installs the mlscratch package (editable)

python scripts/train.py        # about 20 s: results/metrics.csv and figures
python scripts/benchmark.py    # about 30 s: results/benchmark*.csv and figures
python -m pytest -q            # 29 tests
```

If PowerShell refuses to run `Activate.ps1`, allow local scripts once with
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

**macOS / Linux**: same commands, with `source .venv/bin/activate` to activate.

`.venv/` is listed in `.gitignore`: each user creates their own environment, and it is never
committed.

### About `requirements.txt`

It is written by hand and pins the exact versions of the **direct** dependencies that produced
`results/`; pip resolves their own dependencies. Do not regenerate it with
`pip freeze > requirements.txt`. That would add a line
`-e git+https://github.com/...@<commit>#egg=mlscratch`, pinning the project to whatever commit
you happen to be on (or to a local path outside a git checkout). It would also list all 115
installed packages, most of them Jupyter's own dependencies. To upgrade a library, edit its
pin, rerun both scripts and the tests, and commit the new pin together with the regenerated
results.

`pyproject.toml` declares the same dependencies with flexible bounds, for using `mlscratch` as a
library: `python -m pip install -e ".[dev]"`. Install it in editable mode from a clone, because
`load_breast_cancer()` reads `data/breast_cancer.csv` from the repository (pass `path=` to use
another copy).

### Determinism

Every random step is seeded: the split (42), the CV folds, SGD and the random forest. Two runs
give byte-identical `results/metrics.csv`. Package versions are recorded in
`results/run_info.json`.

## Methodology notes

* **No leakage.** The scaler and PCA live inside the pipeline, so they are refitted on each
  training fold. Hyper-parameters and the "best model" are chosen on CV, never on the test set.
* **The intercept is not regularised.** The ridge penalty uses a mask, consistently across
  every optimizer and the closed-form solver.
* **Closed-form least squares** factorises the augmented matrix `[X/√n ; √λ I]` with QR.
  It never forms `XᵀX`, which would square the condition number.
* **Known limitation:** `linalg.svd` goes through the eigen-decomposition of `XᵀX`. That is
  accurate for this well-scaled data, but it loses precision on very small singular values
  (LAPACK uses bidiagonalisation instead).

## Changes from the summer version

* The code did not run: modules imported a non-existent `my_ml` package, and the notebooks used
  absolute paths from another machine.
* `heart.csv` actually contained the breast-cancer data; it is renamed `breast_cancer.csv`.
* **Steepest descent** used `XᵀX` as curvature while the gradient was scaled by `1/n`, so
  every step was n times too short (75% accuracy). It now uses the objective's Hessian.
* **Normal equations and CG** solved `(XᵀX + λI)θ = Xᵀy` while the loss was
  `1/(2n)‖Xθ−y‖² + λ/2‖θ‖²`. These are two different ridge problems; every solver now
  minimises the same objective.
* **Logistic Newton** ran undamped and unregularised, which is unstable on near-separable data
  (89%). It now uses Armijo damping and the ridge term chosen by CV.
* The KNN k was chosen on the test set; it is now chosen by CV on the training set.
* The split was not stratified, although the log said it was. Initial parameters were random
  draws from NumPy's global state; they now start at zero, and every random step has its own seed.
* The confusion-matrix figure had its class labels swapped.

## Dataset

W. N. Street, W. H. Wolberg and O. L. Mangasarian, *Nuclear feature extraction for breast tumor
diagnosis*, 1993. [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic).
