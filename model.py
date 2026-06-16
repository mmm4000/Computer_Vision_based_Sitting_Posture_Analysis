import os
import cv2
import shutil
import random
import numpy as np
from PIL import Image
from matplotlib import pyplot as plt
from scipy import stats
from sklearn.preprocessing import StandardScaler
import pandas as pd
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from imblearn.under_sampling import RandomUnderSampler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, GridSearchCV,cross_val_score
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
import joblib
import rpy2.robjects as ro
from rpy2.robjects import pandas2ri, conversion 
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from joblib import Parallel, delayed
from tqdm import tqdm
from sklearn.base import clone
from sklearn.feature_selection import RFECV
from sklearn.svm import SVC, LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import  StratifiedKFold
from sklearn.ensemble import AdaBoostClassifier
import optuna
import json
import matplotlib.ticker as mtick

class model_basyes:
    """
    可替換版：全模型統一支援 search_method="grid" / "bayes" / "none"
    - grid : GridSearchCV
    - bayes: Optuna(TPE) Bayesian Optimization
    - none : 直接 fit（不搜尋）

    注意：
    1) 若 scale=True，會建立 Pipeline(StandardScaler -> estimator)，避免資料外洩
    2) bayes 模式下 param_grid 可為：
       - callable(trial)->dict（推薦）
       - dict 搜尋空間（list=類別；(low,high)=連續/整數；(low,high,"log")=log連續）
    """

    def __init__(self, X_train, y_train, X_test, y_test, cv=5, seed=42):
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        self.cv = cv
        self.seed = seed
        random.seed(seed)
        np.random.seed(seed)
        self.report = pd.DataFrame()

    # ============================================================
    # 基礎工具
    # ============================================================
    def _cv_splitter(self):
        return StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=self.seed)

    def _record_report(self, model_name, y_pred, cv_score, search_method, scoring):
        output = classification_report(self.y_test, y_pred, output_dict=True)
        df_macro = pd.DataFrame(output).transpose().loc[["macro avg"]]
        df_macro["model"] = model_name
        df_macro["cv_score"] = float(cv_score) if cv_score is not None else np.nan
        df_macro["search_method"] = search_method
        df_macro["scoring"] = scoring
        self.report = pd.concat([self.report, df_macro], ignore_index=True)

    def _build_pipeline(self, estimator, scale: bool):
        """
        回傳 (pipe, last_step_name_or_None)
        - 若 scale=True：make_pipeline(StandardScaler(), estimator)
          last_step_name 會是最後一步的 key（如 svc / kneighborsclassifier / gaussiannb）
        - 若 scale=False：pipe=estimator，last_step_name=None
        """
        if not scale:
            return estimator, None
        pipe = make_pipeline(StandardScaler(), estimator)
        last_step_name = list(pipe.named_steps.keys())[-1]
        return pipe, last_step_name

    def _is_prefixed_params(self, params: dict) -> bool:
        """判斷 params 的 key 是否已含 '__' 前綴（例如 svc__C）。"""
        if not isinstance(params, dict):
            return False
        return any("__" in k for k in params.keys())

    def _ensure_prefix(self, params: dict, prefix: str | None):
        """
        若 prefix 不為 None 且 params 未帶前綴，則自動補 <prefix>__。
        若 params 已含 '__'，視為已前綴，不再改寫。
        """
        if prefix is None:
            return dict(params)
        if self._is_prefixed_params(params):
            return dict(params)

        out = {}
        for k, v in params.items():
            out[f"{prefix}__{k}"] = v
        return out

    def _space_to_suggest(self, space_dict: dict):
        """
        dict 空間 -> suggest_fn(trial)->dict
        支援：
          - list                      -> categorical
          - (low, high)               -> int 或 float（依型別判斷）
          - (low, high, "log")        -> float log=True
          - callable(trial)->value    -> 自訂單一參數
        """
        def suggest_fn(trial):
            params = {}
            for k, v in space_dict.items():
                if callable(v):
                    params[k] = v(trial)
                    continue

                if isinstance(v, list):
                    params[k] = trial.suggest_categorical(k, v)
                elif isinstance(v, tuple) and len(v) == 2:
                    low, high = v
                    if isinstance(low, int) and isinstance(high, int):
                        params[k] = trial.suggest_int(k, low, high)
                    else:
                        params[k] = trial.suggest_float(k, float(low), float(high))
                elif isinstance(v, tuple) and len(v) == 3 and str(v[2]).lower() == "log":
                    low, high, _ = v
                    params[k] = trial.suggest_float(k, float(low), float(high), log=True)
                else:
                    raise ValueError(f"Unsupported search space for {k}: {v}")
            return params

        return suggest_fn

    # ============================================================
    # Grid Search
    # ============================================================
    def _run_grid_search(self, pipe, param_grid: dict, scoring: str, model_name: str, record: bool, prefix: str | None):
        cv_split = self._cv_splitter()

        tuned_grid = self._ensure_prefix(param_grid, prefix)
        grid = GridSearchCV(pipe, tuned_grid, cv=cv_split, scoring=scoring, n_jobs=-1)
        grid.fit(self.X_train, self.y_train)

        best_model = grid.best_estimator_
        best_params = grid.best_params_
        cv_score = grid.best_score_

        y_pred = best_model.predict(self.X_test)
        if record:
            self._record_report(model_name, y_pred, cv_score, "grid", scoring)

        return best_model, best_params

    # ============================================================
    # Bayesian Optimization (Optuna TPE)
    # ============================================================
    def _run_bayes_search(
        self,
        pipe,
        suggest_params,        # callable(trial)->dict 或 dict 空間
        scoring: str,
        model_name: str,
        record: bool,
        prefix: str | None,
        n_trials: int = 50,
        timeout: int | None = None,
    ):
        cv_split = self._cv_splitter()

        if isinstance(suggest_params, dict):
            suggest_fn = self._space_to_suggest(suggest_params)
        elif callable(suggest_params):
            suggest_fn = suggest_params
        else:
            raise ValueError("search_method='bayes' 時，param_grid 必須是 callable(trial)->dict 或 dict search space")

        def objective(trial):
            raw_params = suggest_fn(trial)                   # 可能未加前綴
            tuned_params = self._ensure_prefix(raw_params, prefix)
            m = clone(pipe)
            m.set_params(**tuned_params)

            scores = cross_val_score(
                m, self.X_train, self.y_train,
                cv=cv_split, scoring=scoring, n_jobs=1
            )
            return float(np.mean(scores))

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=self.seed),
        )
        study.optimize(objective, n_trials=n_trials, timeout=timeout)

        # 注意：study.best_trial.params 的 key 會等於你在 suggest_fn 裡用的 key
        # 如果你用的是「未前綴 key」，這裡要補一次前綴才能 set_params
        best_trial_params = dict(study.best_trial.params)
        best_params = self._ensure_prefix(best_trial_params, prefix)
        cv_score = study.best_value

        best_model = clone(pipe)
        best_model.set_params(**best_params)
        best_model.fit(self.X_train, self.y_train)

        y_pred = best_model.predict(self.X_test)
        if record:
            self._record_report(model_name, y_pred, cv_score, f"bayes(n_trials={n_trials})", scoring)

        return best_model, best_params

    # ============================================================
    # 直接訓練 (none)
    # ============================================================
    def _run_none(self, pipe, params: dict, scoring: str, model_name: str, record: bool, prefix: str | None):
        if isinstance(params, dict) and len(params) > 0:
            tuned_params = self._ensure_prefix(params, prefix)
            pipe.set_params(**tuned_params)

        pipe.fit(self.X_train, self.y_train)
        y_pred = pipe.predict(self.X_test)

        if record:
            self._record_report(model_name, y_pred, cv_score=None, search_method="none", scoring=scoring)

        return pipe, params

    # ============================================================
    # 通用 wrapper：grid / bayes / none
    # ============================================================
    def _train_wrapper(
        self,
        estimator,
        param_grid,
        model_name: str,
        search: bool = True,
        scale: bool = False,
        record: bool = True,
        search_method: str = "grid",   # "grid" / "bayes" / "none"
        scoring: str = "accuracy",
        n_trials: int = 50,
        timeout: int | None = None,
    ):
        pipe, last_step = self._build_pipeline(estimator, scale=scale)
        prefix = last_step  # 若 scale=True，最後一步會是 estimator 的 step name；否則 None

        if (not search) or (search_method == "none"):
            return self._run_none(pipe, param_grid if isinstance(param_grid, dict) else {}, scoring, model_name, record, prefix)

        if search_method == "grid":
            if not isinstance(param_grid, dict):
                raise ValueError("search_method='grid' 時，param_grid 必須是 dict(list) 的 GridSearchCV 參數空間")
            return self._run_grid_search(pipe, param_grid, scoring, model_name, record, prefix)

        if search_method == "bayes":
            return self._run_bayes_search(pipe, param_grid, scoring, model_name, record, prefix, n_trials=n_trials, timeout=timeout)

        raise ValueError("search_method 必須是 'grid' / 'bayes' / 'none'")

    # ============================================================
    # 公開模型方法
    # ============================================================
    def svc(self, param_grid, search=True, record=True, search_method="grid", scoring="accuracy", n_trials=50, timeout=None):
        return self._train_wrapper(
            SVC(max_iter=30000, random_state=self.seed),
            param_grid=param_grid,
            model_name="SVC",
            search=search,
            scale=True,
            record=record,
            search_method=search_method,
            scoring=scoring,
            n_trials=n_trials,
            timeout=timeout,
        )

    def rf(self, param_grid, search=True, record=True, search_method="grid", scoring="f1_macro", n_trials=50, timeout=None):
        return self._train_wrapper(
            RandomForestClassifier(random_state=self.seed, n_jobs=-1),
            param_grid=param_grid,
            model_name="RF",
            search=search,
            scale=False,
            record=record,
            search_method=search_method,
            scoring=scoring,
            n_trials=n_trials,
            timeout=timeout,
        )

    def knn(self, param_grid, search=True, record=True, search_method="grid", scoring="f1_macro", n_trials=50, timeout=None):
        return self._train_wrapper(
            KNeighborsClassifier(),
            param_grid=param_grid,
            model_name="KNN",
            search=search,
            scale=True,
            record=record,
            search_method=search_method,
            scoring=scoring,
            n_trials=n_trials,
            timeout=timeout,
        )

    def gnb(self, param_grid, search=True, record=True, search_method="grid", scoring="accuracy", n_trials=50, timeout=None):
        return self._train_wrapper(
            GaussianNB(),
            param_grid=param_grid,
            model_name="GaussianNB",
            search=search,
            scale=True,
            record=record,
            search_method=search_method,
            scoring=scoring,
            n_trials=n_trials,
            timeout=timeout,
        )
    
    def adaboost(self, param_grid, search=True, record=True, search_method="grid", scoring="accuracy", n_trials=50, timeout=None):
        """
        AdaBoost 分類器
        預設 scale=False (樹模型通常不需要標準化)
        """
        return self._train_wrapper(
            estimator=AdaBoostClassifier(random_state=self.seed, algorithm='SAMME.R'),
            param_grid=param_grid,
            model_name="AdaBoost",
            search=search,
            scale=False,  # 樹模型不需要 StandardScalar
            record=record,
            search_method=search_method,
            scoring=scoring,
            n_trials=n_trials,
            timeout=timeout,
        )
    # ============================================================
    # SVC + RFECV：支援 grid / bayes / none，且回傳 selected_feats 不變
    # ============================================================
    def svc_with_rfecv(self,
        param_grid,
        search=True,
        record=True,
        search_method="grid",     # "grid" / "bayes" / "none"
        scoring="accuracy",
        n_trials=50,
        timeout=None,
        step=5,
        selector_n_estimators=200
    ):
        return self._model_rfecv(
            model= SVC(max_iter=30000, random_state=self.seed),
            param_grid=param_grid,
            model_name="SVC_RFECV",
            search=search,
            record=record,
            search_method=search_method,
            scoring=scoring,
            n_trials=n_trials,
            timeout=timeout,
            step = step,
            selector_n_estimators = selector_n_estimators
        )


    def rf_with_rfecv(self,
        param_grid,
        search=True,
        record=True,
        search_method="grid",     # "grid" / "bayes" / "none"
        scoring="accuracy",
        n_trials=50,
        timeout=None,
        step=5,
        selector_n_estimators=200
    ):
        return self._model_rfecv(
            model=RandomForestClassifier(random_state=self.seed,n_jobs=1),
            param_grid=param_grid,
            model_name="RF_RFECV",
            search=search,
            record=record,
            search_method=search_method,
            scoring=scoring,
            n_trials=n_trials,
            timeout=timeout,
            step = step,
            selector_n_estimators = selector_n_estimators
        )

    def knn_with_rfecv(self,
        param_grid,
        search=True,
        record=True,
        search_method="grid",     # "grid" / "bayes" / "none"
        scoring="accuracy",
        n_trials=50,
        timeout=None,
        step=5,
        selector_n_estimators=200
    ):
        return self._model_rfecv(
            model=KNeighborsClassifier(),
            param_grid=param_grid,
            model_name="KNN_RFECV",
            search=search,
            record=record,
            search_method=search_method,
            scoring=scoring,
            n_trials=n_trials,
            timeout=timeout,
            step = step,
            selector_n_estimators = selector_n_estimators
        )


    def gnb_with_rfecv(self,
        param_grid,
        search=True,
        record=True,
        search_method="grid",     # "grid" / "bayes" / "none"
        scoring="accuracy",
        n_trials=50,
        timeout=None,
        step=5,
        selector_n_estimators=200
    ):
        return self._model_rfecv(
            model=GaussianNB(),
            param_grid=param_grid,
            model_name="GNB_RFECV",
            search=search,
            record=record,
            search_method=search_method,
            scoring=scoring,
            n_trials=n_trials,
            timeout=timeout,
            step = step,
            selector_n_estimators = selector_n_estimators
        )

    def perform_feature_selection(self, selector_n_estimators=200, step=1,scoring="accuracy", cv_splits=5,n_jobs=-1):
        """
            獨立執行遞迴消除與子集選擇 (Recursive Elimination and Subset Selection)
        回傳：
            X_train_selected: 篩選後的訓練資料矩陣
            selected_feats: 挑選出的最佳特徵名單 (S*)
            scaler: 訓練好的標準化物件 (供後續測試集使用)
        """
        # 1. 資料標準化
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(self.X_train)
        
        # 2. 處理 y 維度問題 (避免 DataConversionWarning)
        # 如果 y_train 是 Pandas DataFrame 或二維陣列，將其攤平為 1D
        y_train_1d = self.y_train.values.ravel() if hasattr(self.y_train, "values") else self.y_train.ravel()

        # 3. 定義特徵挑選器 (隨機森林)
        selector = RandomForestClassifier(
            n_estimators=selector_n_estimators, 
            random_state=self.seed, 
            n_jobs=n_jobs
        )

        # 4. 定義交叉驗證與 RFECV 演算法
        cv_split = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=self.seed)
        rfecv = RFECV(
            estimator=selector,
            step=step,
            cv=cv_split,
            scoring=scoring,
            n_jobs=n_jobs,
            verbose=2
        )

        # 5. 執行特徵篩選 (此步驟耗時最長，但只需執行一次)
        X_train_selected = rfecv.fit_transform(X_train_scaled, y_train_1d)

        # 6. 萃取最佳特徵名單 (S*)
        mask = rfecv.get_support()
        if hasattr(self.X_train, "columns"):
            selected_feats = self.X_train.columns[mask].tolist()
        else:
            selected_feats = np.where(mask)[0].tolist()

        print(f"原始特徵維度: {self.X_train.shape[1]}")
        print(f"篩選後特徵維度: {len(selected_feats)}")
        
        return X_train_selected, scaler,selected_feats



def run_once_with_rus(X_full, y_full, hog_list, import_feats,
                      pca_dim, best_param_dict, seed, model_class,model_name,cm_flag=False,labels=None):

    # 1) RUS
    rus = RandomUnderSampler(random_state=seed)
    X_res, y_res = rus.fit_resample(X_full, y_full)

    # 2) split
    X_train, X_test, y_train, y_test = train_test_split(
        X_res, y_res, test_size=0.2, random_state=seed, stratify=y_res
    )

    # 3) 分離 HOG
    X_train_hog = X_train[hog_list]
    X_test_hog  = X_test[hog_list]
    # 4) PCA
    pca = PCA(n_components=pca_dim, random_state=seed)
    X_train_pca = pca.fit_transform(X_train_hog)
    X_test_pca  = pca.transform(X_test_hog)

    # 5) 合併
    X_train_non = X_train.drop(columns=hog_list).reset_index(drop=True)
    X_test_non  = X_test.drop(columns=hog_list).reset_index(drop=True)

    X_train2 = pd.concat([X_train_non,
                          pd.DataFrame(X_train_pca,
                                       columns=[f"pca_{i}" for i in range(pca_dim)])],
                         axis=1)

    X_test2 = pd.concat([X_test_non,
                         pd.DataFrame(X_test_pca,
                                      columns=[f"pca_{i}" for i in range(pca_dim)])],
                        axis=1)

    all_feats = X_train2.columns.tolist()


    X_train2 = pd.DataFrame(X_train2, columns=all_feats)
    X_test2  = pd.DataFrame(X_test2, columns=all_feats)
    X_train2 = X_train2.reindex(sorted(X_train2.columns), axis=1)
    X_test2 = X_test2.reindex(sorted(X_test2.columns), axis=1)
    # 7) Final model using best_param_dict
    all_model_once = model_class(X_train2, y_train, X_test2, y_test)
    train_func = getattr(all_model_once, model_name.lower())
            
            # --- 優化點 2：接收 3 個回傳值 ---
    best_model_once, _ = train_func(
            best_param_dict, 
            search_method="none", 
            scoring="accuracy", 
            n_trials=60
    )

    y_pred = best_model_once.predict(X_test2)
    

    metrics = dict(
        seed=seed,
        accuracy=accuracy_score(y_test, y_pred),
        f1_macro=f1_score(y_test, y_pred, average="macro"),
        f1_weighted=f1_score(y_test, y_pred, average="weighted"),
        precision_macro=precision_score(y_test, y_pred, average="macro", zero_division=0),
        recall_macro=recall_score(y_test, y_pred, average="macro", zero_division=0),
    )

    if cm_flag:
        cm = confusion_matrix(y_test, y_pred, labels=labels)
        return metrics, best_model_once, (X_test2, y_test), cm
    else:
        return metrics, best_model_once, (X_test2, y_test)

    return metrics, best_model_once, (X_test2, y_test)

# ============================================================
# Pipeline 主體
# ============================================================
class PCA_RUS_Pipeline:

    def __init__(self, import_feats, hog_list, model_param_grid,
                 pca_dims, csv_name,model_name, n_runs=50, n_jobs=1, base_seed=42,
                 selected_classes=None, model_class=None):

        self.import_feats = import_feats
        self.hog_list = hog_list
        self.model_param_grid = model_param_grid
        self.pca_dims = pca_dims
        self.csv_name = csv_name
        self.model_name = model_name
        self.n_runs = n_runs
        self.n_jobs = n_jobs
        self.base_seed = base_seed
        self.model_class = model_class if model_class is not None else model_basyes

        # If user does not specify class list, use default
        if selected_classes is None:
            self.selected_classes = [
                "upperbody0","upperbody1","upperbody2",
                "upperbody3","upperbody4","upperbody6"
            ]
        else:
            self.selected_classes = selected_classes

    # ---------------------------------------------------------
    # 多次 RUS 平行運算
    # ---------------------------------------------------------
    def evaluate_many_rus_parallel(self, X_full, y_full, pca_dim, best_param_dict, cm_flag=False, labels=None):

        results = Parallel(n_jobs=self.n_jobs)(
            delayed(run_once_with_rus)(
                X_full, y_full,
                self.hog_list, self.import_feats,
                pca_dim, best_param_dict,
                seed=self.base_seed + k,
                model_class=self.model_class,
                model_name = self.model_name,
                cm_flag = cm_flag,
                labels = labels
            )
            for k in range(self.n_runs)
        )
        if cm_flag:
            metrics_list = []
            models = []
            cms = []

            for m, model_i, data_i, cm in results:
                metrics_list.append(m)
                models.append((m["seed"], model_i, *data_i))
                cms.append(cm)

            df_runs = pd.DataFrame(metrics_list)

            summary = df_runs.drop(columns=["seed"]).agg(["mean", "std"]).T
            summary.columns = ["mean", "std"]
            mean_cm = np.mean(cms, axis=0) 

            return df_runs, summary, models, mean_cm
        else:
            metrics_list = []
            models = []

            for m, model_i, data_i in results:
                metrics_list.append(m)
                models.append((m["seed"], model_i, *data_i))

            df_runs = pd.DataFrame(metrics_list)

            summary = df_runs.drop(columns=["seed"]).agg(["mean", "std"]).T
            summary.columns = ["mean", "std"]

            return df_runs, summary, models

    # ---------------------------------------------------------
    # 小提琴圖
    # ---------------------------------------------------------
    def plot_violin(self, df_each):
        import matplotlib.ticker as mtick # 記得匯入
        
        metrics_to_plot = ["accuracy", "f1_macro", "f1_weighted",
                        "precision_macro", "recall_macro"]

        plt.figure(figsize=(12, 7)) # 稍微加寬一點
        ax = sns.violinplot(data=df_each[metrics_to_plot],
                            inner="box", linewidth=1.2)

        medians = df_each[metrics_to_plot].median()

        for i, metric in enumerate(metrics_to_plot):
            # 標註中位數百分比
            ax.text(i, medians[metric] + 0.002, 
                    f"{medians[metric]*100:.2f}%", # 顯示 95.50%
                    color="yellow", 
                    fontsize=11, 
                    ha="center", 
                    va="bottom", 
                    fontweight="bold")

        plt.xlabel("Metric", fontsize=14)
        plt.ylabel("Score (%)", fontsize=14) # 提示單位是百分比
        plt.xticks(fontsize=14) # 稍微調小一點點以免重疊
        plt.yticks(fontsize=14)
        
        # 將 Y 軸改為百分比格式
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
        
        plt.ylim(0.85, 1.05)
        plt.grid(axis='y', alpha=0.3) # 只留橫向網格會比較乾淨
        plt.tight_layout()
        plt.show()
        df_each.to_csv("results/"+self.csv_name+".csv", index=False)

    def plot_confusion_matrix(self, cm, title="Average Confusion Matrix (%)"):
        """
        繪製百分比化的混淆矩陣並儲存。
        """
        # 1. 將數值轉換為百分比 (Row-wise normalization)
        # cm.sum(axis=1) 是每一橫列的加總，[:, np.newaxis] 是為了讓維度匹配進行除法
        label_dict = {"upperbody0":"UPwB", "upperbody1":"UPwoB", "upperbody2":"LF",
                      "upperbody3":"LR", "upperbody4":"RR", "upperbody6":"FRwB","lowerbody0":"LS", "lowerbody1":"LKoRK", "lowerbody2":"RKoLK",}
        label = [label_dict[c] for c in self.selected_classes]
        cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

        plt.figure(figsize=(11, 9))
        
        # 2. 繪製 Heatmap
        # fmt=".2%" 會自動將 0.95 轉成 95.00%
        sns.heatmap(cm_percent, annot=True, fmt=".2%", cmap="Blues",
                    xticklabels=label,
                    yticklabels=label,
                    annot_kws={"size": 11}) # 調整數字大小

        #plt.title(title, fontsize=16)
        plt.ylabel('True Label (Actual Posture)', fontsize=14)
        plt.xlabel('Predicted Label', fontsize=14)
        plt.tight_layout()
        plt.show()
        
        # 3. 將百分比矩陣轉為 DataFrame 並儲存 CSV
        df_cm = pd.DataFrame(cm_percent, index=self.selected_classes, columns=self.selected_classes)
        # 存檔名建議加上 _percent 以防跟原始數據混淆
        df_cm.to_csv(f"results/{self.csv_name}_cm_percent.csv")
    # ---------------------------------------------------------
    # 主流程：找最佳 PCA 維度
    # ---------------------------------------------------------
    def fit(self, df, selected_classes=None):

        if selected_classes is not None:
            self.selected_classes = selected_classes

        df_sel = df[df["Class"].isin(self.selected_classes)]
        X_all = df_sel[self.import_feats + self.hog_list]
        y_all = df_sel["Class"]

        mean_accuracy_log = []
        median_accuracy_log = []

        best_score = -1
        best_dim = None
        best_pa_up = None


        # ===================================================
        # 逐 PCA 維度搜尋
        # ===================================================
        for dim in self.pca_dims:

            print("\n===========================================")
            print(f"▶ 測試 PCA 維度 = {dim}")
            print("===========================================\n")

            # Step A：基礎模型 + GridSearch 找 pa_up_dim
            rus = RandomUnderSampler(random_state=self.base_seed)
            X_res0, y_res0 = rus.fit_resample(X_all, y_all)

            X_train0, X_test0, y_train0, y_test0 = train_test_split(
                X_res0, y_res0,
                test_size=0.2,
                random_state=self.base_seed,
                stratify=y_res0
            )

            # HOG + PCA
            X_train_hog0 = X_train0[self.hog_list]
            X_test_hog0  = X_test0[self.hog_list]

            pca0 = PCA(n_components=dim, random_state=self.base_seed)
            X_train_pca0 = pca0.fit_transform(X_train_hog0)
            X_test_pca0  = pca0.transform(X_test_hog0)

            X_train0_non = X_train0.drop(columns=self.hog_list).reset_index(drop=True)
            X_test0_non  = X_test0.drop(columns=self.hog_list).reset_index(drop=True)

            X_train_merge = pd.concat(
                [X_train0_non,
                 pd.DataFrame(X_train_pca0, columns=[f"pca_{i}" for i in range(dim)])],
                axis=1
            )

            X_test_merge = pd.concat(
                [X_test0_non,
                 pd.DataFrame(X_test_pca0, columns=[f"pca_{i}" for i in range(dim)])],
                axis=1
            )

            all_feats0 = X_train_merge.columns.tolist()

            X_train_merge = pd.DataFrame(X_train_merge, columns=all_feats0)
            X_test_merge  = pd.DataFrame(X_test_merge, columns=all_feats0)

            all_model_dim = self.model_class(X_train_merge, y_train0, X_test_merge, y_test0)

            train_func = getattr(all_model_dim, self.model_name.lower())
            
            # --- 優化點 2：接收 3 個回傳值 ---
            best_model_dim, pa_up_dim = train_func(
                self.model_param_grid, 
                search_method="bayes", 
                scoring="accuracy", 
                n_trials=self.n_runs
            )

            print(f"✔ pa_up_dim = {pa_up_dim}")

            # Step B：計算 n_runs 次 RUS 分布
            df_each, summary, models = self.evaluate_many_rus_parallel(
                X_all, y_all,
                pca_dim=dim,
                best_param_dict=pa_up_dim
            )

            mean_acc = summary.loc["accuracy", "mean"]
            median_acc = df_each["accuracy"].median()

            mean_accuracy_log.append((dim, mean_acc))
            median_accuracy_log.append((dim, median_acc))

            print(f"   → mean accuracy   = {mean_acc:.4f}")
            print(f"   → median accuracy = {median_acc:.4f}")

            score = (mean_acc + median_acc) / 2

            if score > best_score:
                best_score = score
                best_dim = dim
                best_pa_up = pa_up_dim
                df_each_best = df_each.copy()

        self.best_dim = best_dim
        self.best_pa_up = best_pa_up

        if hasattr(best_model_dim, 'named_steps'):
            # 取出 Pipeline 的最後一步 (即分類器物件)，再拿它的類別名稱
            full_classifier_name = type(best_model_dim.steps[-1][1]).__name__
        else:
            full_classifier_name = type(best_model_dim).__name__
        config_path = "results/"+self.csv_name+".json"
        best_config = {
            "pca_num": self.best_dim,
            "classifier_type": full_classifier_name, # 這會得到 "GaussianNB", "SVC", "RandomForestClassifier" 等
            "params": self.best_pa_up
        }
        with open(config_path, 'w') as f:
                json.dump(best_config, f, indent=4)

        # ===================================================
        # 畫 PCA 維度 - mean/median accuracy
        # ===================================================

        df_mean = pd.DataFrame(mean_accuracy_log, columns=["pca_dim","mean_acc"])
        df_med = pd.DataFrame(median_accuracy_log, columns=["pca_dim","median_acc"])
        df_mean = df_mean.merge(df_med,how = "left")
        df_mean.to_csv("results/"+self.csv_name+"_pca.csv", index=False)

        plt.figure(figsize=(10, 5))

        # 數據已經 *100，所以 Y 軸現在是百分比數值
        plt.plot(df_mean["pca_dim"], df_mean["mean_acc"]*100, 
                marker="o", label="Mean Acc", linewidth=2)
        plt.plot(df_med["pca_dim"], df_mean["median_acc"]*100, 
                marker="^", label="Median Acc", linestyle='--', linewidth=2)

        # 設定 Y 軸格式：在數字後面加上 %
        ax = plt.gca() # 取得目前的座標軸
        ax.yaxis.set_major_formatter(mtick.FormatStrFormatter('%.2f%%')) 
        # 如果想要保留一位小數，可以改用 '%.1f%%'

        # 調整圖例位置與大小
        plt.legend(loc="lower right", fontsize=12)

        plt.grid(alpha=0.3)

        # 設定標籤與字體大小
        plt.xlabel("PCA Dimension", fontsize=14)
        plt.ylabel("Accuracy (%)", fontsize=14) # 明確標註單位

        # 放大刻度字體
        plt.xticks(fontsize=16)
        plt.yticks(fontsize=16)

        # 自動調整佈局避免字體被切到
        plt.tight_layout()
        plt.show()

        print("\n============================")
        print(f"🔥 最佳 PCA 維度 = {best_dim}")
        print(f"🔥 最佳 pa_up = {best_pa_up}")
        print("============================\n")

        # ===================================================
        # 佳 PCA 維度再跑 100 次 → 小提琴圖
        # ===================================================
        print("\n▶ 評估最佳 PCA 維度的 100 次 RUS 分布...\n")

        df_each_final, summary_final, models_final = self.evaluate_many_rus_parallel(
            X_all, y_all,
            pca_dim=self.best_dim,
            best_param_dict=self.best_pa_up
        )

        print(f"🔥 mean accuracy = {summary_final.loc['accuracy','mean']:.4f}")
        print(f"🔥 median accuracy = {df_each_final['accuracy'].median():.4f}")
        print("max:", df_each_final['accuracy'].max())
        print("min:", df_each_final['accuracy'].min())
        print("std:", df_each_final['accuracy'].std())

        # 小提琴圖
        self.plot_violin(df_each_final)

        # 保存結果
        self.df_each_best = df_each_final
        self.df_mean = df_mean
        self.df_median = df_med

        return self
    # ---------------------------------------------------------
    # 訓練最終模型
    # ---------------------------------------------------------
    def train_final_model(self, df):

        df_sel = df[df["Class"].isin(self.selected_classes)]
        X_all = df_sel[self.import_feats + self.hog_list]
        y_all = df_sel["Class"]

        # --- 第二階段：重複 n_runs 次評估穩定性 ---
        df_each_final, summary_final,_, mean_cm_final = self.evaluate_many_rus_parallel(
                X_all, y_all, pca_dim=self.best_dim, best_param_dict=self.best_pa_up, cm_flag=True, labels=self.selected_classes
        )
        
        # 繪製平均混淆矩陣
        self.plot_confusion_matrix(mean_cm_final, title=f"Mean Confusion Matrix (n={self.n_runs})")
        
        # 繪製小提琴圖
        self.plot_violin(df_each_final)

        print(f"🔥 Final Accuracy (Mean): {summary_final.loc['accuracy', 'mean']:.4f}")
        return self


    