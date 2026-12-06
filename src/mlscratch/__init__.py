"""mlscratch - classical machine learning and optimisation from scratch with NumPy."""
from .base import BaseEstimator, Classifier, Predictor, Transformer
from .evaluation import classification_report, cross_validate, evaluate
from .models import (KNN, PCA, Chebyshev, Euclidean, LeastSquaresClassifier,
                     LinearRegression, LogisticRegression, Manhattan, Minkowski,
                     SklearnClassifier)
from .objectives import LeastSquares, Logistic
from .optim import (SGD, Armijo, ConjugateGradient, ExactQuadratic, FixedStep,
                    Goldstein, GradientDescent, LeastSquaresQR, Newton,
                    ProjectedGradientDescent)
from .preprocessing import (MinMaxScaler, Pipeline, StandardScaler,
                            load_breast_cancer, train_test_split)

__version__ = "1.0.0"
