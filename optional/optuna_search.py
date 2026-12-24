"""Optional Optuna search used for the original hyperparameter study (Table S1).

The final notebook workflow reads the selected parameters in config/hyperparameters.json.
This function accepts the prepared training predictors and a single outcome.
It does not modify those parameters or read the held-out test set.
"""

import optuna
from sklearn.model_selection import cross_val_score, KFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import AdaBoostRegressor, GradientBoostingRegressor, RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline


def search(X_train, y_tr, name):
    """Run the original 50-trial search for one family and one outcome."""
    N_TRIALS = 50
    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    def objective(trial, m_name=name):
        if m_name == "RF":
            param = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 500),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
                "bootstrap": trial.suggest_categorical("bootstrap", [True, False]),
            }
        elif m_name == "XGBoost":
            param = {
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "n_estimators": trial.suggest_int("n_estimators", 100, 500),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 1e3, log=True),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 1e3, log=True),
            }
        elif m_name == "LightGBM":
            param = {
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "num_leaves": trial.suggest_int("num_leaves", 20, 100),
                "n_estimators": trial.suggest_int("n_estimators", 50, 500),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "verbose": -1,
            }
        elif m_name == "GBM":
            param = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 500),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
            }
        elif m_name == "AdaBoost":
            param = {
                "n_estimators": trial.suggest_int("n_estimators", 50, 150),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 1.0, log=True),
            }
        elif m_name == "SVM":
            param = {
                "C": trial.suggest_float("C", 1e-2, 1e2, log=True),
                "epsilon": trial.suggest_float("epsilon", 0.01, 0.1),
                "kernel": trial.suggest_categorical("kernel", ["linear", "rbf"]),
            }
        elif m_name == "KNN":
            param = {
                "n_neighbors": trial.suggest_int("n_neighbors", 3, 50),
                "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
                "p": trial.suggest_int("p", 1, 2),
            }
        elif m_name == "MLP":
            param = {
                "hidden_layer_sizes": trial.suggest_categorical(
                    "hidden_layer_sizes", [(50,), (100,), (50, 50), (100, 100)]
                ),
                "activation": trial.suggest_categorical("activation", ["relu", "tanh"]),
                "solver": trial.suggest_categorical("solver", ["adam", "lbfgs"]),
                "alpha": trial.suggest_float("alpha", 1e-5, 1e-1, log=True),
                "learning_rate": trial.suggest_categorical("learning_rate", ["constant", "adaptive"]),
                "max_iter": trial.suggest_int("max_iter", 200, 1000),
            }
        if m_name == "RF":
            model = RandomForestRegressor(**param, random_state=42)
        elif m_name == "XGBoost":
            model = XGBRegressor(**param, random_state=42)
        elif m_name == "LightGBM":
            model = LGBMRegressor(**param, random_state=42)
        elif m_name == "GBM":
            model = GradientBoostingRegressor(**param, random_state=42)
        elif m_name == "AdaBoost":
            model = AdaBoostRegressor(**param, random_state=42)
        elif m_name == "SVM":
            model = SVR(**param)
        elif m_name == "KNN":
            model = KNeighborsRegressor(**param)
        elif m_name == "MLP":
            model = MLPRegressor(**param, random_state=42)
        pipeline = make_pipeline(MinMaxScaler(), model)
        return cross_val_score(pipeline, X_train, y_tr, cv=cv, scoring="r2").mean()

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=N_TRIALS)
    return study
