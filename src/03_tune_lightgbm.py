"""Optuna で LightGBM の設定値（ハイパーパラメータ）を探し、output/tables/best_params.json に保存する。

学習期間で作ったモデルを検証期間で採点し、MAE が最も小さくなる設定を選ぶ。
テスト期間はここでは一切使わない（使うと、テストに合わせて設定を選んだことになるため）。
"""
import json

import lightgbm as lgb
import optuna

from common import ALL_FEATURES, TARGET, evaluate, load_dataset, split
from config import BEST_PARAMS_PATH, SEED, TABLE_DIR

N_TRIALS = 60


def main():
    train, valid, _ = split(load_dataset())
    X_train, y_train = train[ALL_FEATURES], train[TARGET]
    X_valid, y_valid = valid[ALL_FEATURES], valid[TARGET]

    def objective(trial):
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
        model = lgb.LGBMRegressor(n_estimators=3000, random_state=SEED, verbose=-1, **params)
        # 検証期間の誤差が 100 回続けて良くならなければ、木を増やすのをやめる
        model.fit(X_train, y_train, eval_X=X_valid, eval_y=y_valid, eval_metric="l1",
                  callbacks=[lgb.early_stopping(100, verbose=False)])
        trial.set_user_attr("n_estimators", model.best_iteration_)
        return evaluate(y_valid, model.predict(X_valid))["MAE"]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=N_TRIALS)

    best = dict(study.best_params, subsample_freq=1,
                n_estimators=study.best_trial.user_attrs["n_estimators"])
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    BEST_PARAMS_PATH.write_text(json.dumps(best, indent=2), encoding="utf-8")
    print(f"検証期間の MAE: {study.best_value:.0f} MW")
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
