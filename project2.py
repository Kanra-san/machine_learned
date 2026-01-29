import argparse
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier

from scipy.stats import friedmanchisquare, rankdata, studentized_range

from cleaning import clean, parse_map



class Tee:
    def __init__(self, filepath: str):
        self.file = open(filepath, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, s: str):
        self.stdout.write(s)
        self.file.write(s)

    def flush(self):
        self.stdout.flush()
        self.file.flush()

    def close(self):
        self.file.close()


def imbalance_ratio(y: pd.Series) -> float:
    c = y.value_counts()
    return float(c.max() / c.min())


def tune_with_holdout(estimator, param_grid, X_train, y_train, scoring="f1_macro",
                      val_size=0.2, seed=42):

    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    (sub_idx, val_idx) = next(sss.split(X_train, y_train))

    X_sub, y_sub = X_train.iloc[sub_idx], y_train.iloc[sub_idx]
    X_val, y_val = X_train.iloc[val_idx], y_train.iloc[val_idx]

    best_params = None
    best_score = -np.inf

    for params in ParameterGrid(param_grid):
        est = clone(estimator)
        est.set_params(**params)
        est.fit(X_sub, y_sub)
        pred = est.predict(X_val)

        if scoring == "f1_macro":
            score = f1_score(y_val, pred, average="macro")
        else:
            raise ValueError("Unsupported scoring in this minimal tuner.")

        if score > best_score:
            best_score = score
            best_params = params

    best_est = clone(estimator)
    best_est.set_params(**best_params)
    best_est.fit(X_train, y_train)  # refit on full outer-train
    return best_est, best_params, best_score


def nemenyi_posthoc(scores_matrix, model_names, alpha=0.05):
    N, k = scores_matrix.shape

    # ranks per fold
    ranks = np.zeros_like(scores_matrix, dtype=float)
    for i in range(N):
        ranks[i] = rankdata(-scores_matrix[i], method="average")

    avg_ranks = ranks.mean(axis=0)

    # nemenyi critical difference:
    # CD = q_alpha * sqrt(k*(k+1) / (6N))
    # q_alpha uses studentized range with df=inf; convert to q for Nemenyi:
    q = studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6.0 * N))

    return avg_ranks, cd, ranks


def plot_errorbar(summary_df: pd.DataFrame, outpath: Path,
                  metric_mean_col: str, metric_std_col: str):
    df = summary_df.sort_values(metric_mean_col, ascending=False)

    y = df[metric_mean_col].to_numpy(dtype=float).reshape(-1)
    yerr = df[metric_std_col].to_numpy(dtype=float).reshape(-1)

    x = np.arange(len(df))

    plt.figure()
    plt.errorbar(
        x=x,
        y=y,
        yerr=yerr,
        fmt="o",
        capsize=4,
    )
    plt.xticks(x, df["model"].astype(str).to_list(), rotation=25, ha="right")
    plt.ylabel(metric_mean_col.replace("_", " "))
    plt.title(f"Outer CV performance: {metric_mean_col} (mean ± std)")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="Dataset-Mental-Disorders.csv")
    ap.add_argument("--target", default="expert_diagnose")
    ap.add_argument("--id_cols", default="patient_number", help="comma-separated id cols to drop if present")
    ap.add_argument("--outer_folds", type=int, default=5)
    ap.add_argument("--val_size", type=float, default=0.2, help="holdout fraction inside each outer fold for tuning")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", default="outputs_cv")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    tee = Tee(str(outdir / "results.txt"))
    sys.stdout = tee

    try:
        df = pd.read_csv(args.data)
        df = clean(df)
        df = parse_map(df)

        if args.target not in df.columns:
            raise ValueError(f"Target '{args.target}' not found. Columns: {list(df.columns)}")

        id_cols = [c.strip() for c in args.id_cols.split(",") if c.strip()]
        drop_cols = [c for c in id_cols + [args.target] if c in df.columns]

        X = df.drop(columns=drop_cols)
        y = df[args.target].astype(str)

        mask = ~X.isna().any(axis=1) & ~y.isna()
        X = X.loc[mask].reset_index(drop=True)
        y = y.loc[mask].reset_index(drop=True)

        # dataset stats
        counts = y.value_counts()
        ratios = (counts / counts.sum()).round(3)
        print("---- DATASET SUMMARY")
        print(f"N samples: {len(X)}")
        print(f"d features: {X.shape[1]}")
        print(f"K classes: {counts.shape[0]}")
        print("Class counts:")
        for cls, c in counts.items():
            print(f"  {cls}: {c} ({ratios[cls]*100:.1f}%)")
        imb = imbalance_ratio(y)
        print(f"Imbalance ratio (max/min): {imb:.3f}")
        print()

        use_bal_acc = imb > 1.5
        print(f"Accuracy metric used for reporting: {'balanced accuracy' if use_bal_acc else 'standard accuracy'}")
        print("Primary selection metric: macro-F1")
        print()

        models = [
            (
                "SVM_RBF",
                Pipeline([("scaler", StandardScaler()), ("clf", SVC(kernel="rbf"))]),
                {"clf__C": [0.1, 1, 10, 100], "clf__gamma": [0.001, 0.01, 0.1, 1]},
            ),
            (
                "SVM_LINEAR",
                Pipeline([("scaler", StandardScaler()), ("clf", SVC(kernel="linear"))]),
                {"clf__C": [0.1, 1, 10, 100]},
            ),
            (
                "DecisionTree",
                DecisionTreeClassifier(random_state=args.seed),
                {"max_depth": [None, 5, 10, 20], "min_samples_leaf": [1, 5, 10], "criterion": ["gini", "entropy"]},
            ),
            (
                "KNN",
                Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier())]),
                {"clf__n_neighbors": [3, 5, 7, 9, 11], "clf__weights": ["uniform", "distance"], "clf__p": [1, 2]},
            ),
            (
                "NaiveBayes",
                GaussianNB(),
                {"var_smoothing": np.logspace(-12, -3, 6)},
            ),
            (
                "RandomForest",
                RandomForestClassifier(random_state=args.seed, n_jobs=-1),
                {"n_estimators": [100, 200, 400], "max_depth": [None, 10, 20], "min_samples_leaf": [1, 2, 5],
                 "class_weight": [None, "balanced"]},
            ),
        ]
        model_names = [m[0] for m in models]



        outer = StratifiedKFold(n_splits=args.outer_folds, shuffle=True, random_state=args.seed)

        fold_f1 = np.zeros((args.outer_folds, len(models)), dtype=float)
        fold_acc = np.zeros((args.outer_folds, len(models)), dtype=float)

        best_params_all = {name: [] for name in model_names}
        y_true_oof = {name: [] for name in model_names} # out-of-fold predictions for confusion matrices
        y_pred_oof = {name: [] for name in model_names}

        print("---- PROTOCOL")
        print(f"Outer loop: Stratified {args.outer_folds}-fold CV (used for model comparison)")
        print(f"Inner tuning: single stratified hold-out split inside each outer fold (val_size={args.val_size})")
        print()

        for fold_idx, (train_idx, test_idx) in enumerate(outer.split(X, y), start=1):
            X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
            X_te, y_te = X.iloc[test_idx], y.iloc[test_idx]

            print("-" * 80)
            print(f"Outer fold {fold_idx}/{args.outer_folds}: train={len(train_idx)} test={len(test_idx)}")

            for j, (name, est, grid) in enumerate(models):
                best_est, best_params, best_val_f1 = tune_with_holdout(
                    est, grid, X_tr, y_tr, scoring="f1_macro", val_size=args.val_size, seed=args.seed + fold_idx
                )
                best_params_all[name].append(best_params)

                pred = best_est.predict(X_te)
                y_true_oof[name].extend(y_te.to_list())
                y_pred_oof[name].extend(pred.tolist())
                f1m = f1_score(y_te, pred, average="macro")
                if use_bal_acc:
                    acc = balanced_accuracy_score(y_te, pred)
                else:
                    acc = accuracy_score(y_te, pred)

                fold_f1[fold_idx - 1, j] = f1m
                fold_acc[fold_idx - 1, j] = acc

                print(f"{name:12s} | val(best) macro-F1={best_val_f1:.4f} | "
                      f"test macro-F1={f1m:.4f} | test {'bal_acc' if use_bal_acc else 'acc'}={acc:.4f}")

        print("\n---- OUTER CV SUMMARY (mean ± std across folds)")
        rows = []
        for j, name in enumerate(model_names):
            rows.append({
                "model": name,
                "macro_f1_mean": float(fold_f1[:, j].mean()),
                "macro_f1_std": float(fold_f1[:, j].std(ddof=1)),
                ("bal_acc_mean" if use_bal_acc else "acc_mean"): float(fold_acc[:, j].mean()),
                ("bal_acc_std" if use_bal_acc else "acc_std"): float(fold_acc[:, j].std(ddof=1)),
            })
        summary_df = pd.DataFrame(rows).sort_values("macro_f1_mean", ascending=False)
        print(summary_df.to_string(index=False))
        print()

        summary_df.to_csv(outdir / "outer_cv_summary.csv", index=False)


        stat, p = friedmanchisquare(*[fold_f1[:, j] for j in range(len(models))])
        print("---- STATISTICAL TEST (macro-F1 across folds)")
        print(f"Friedman chi-square={stat:.6f}, p-value={p:.6g}")

        avg_ranks, cd, ranks = nemenyi_posthoc(fold_f1, model_names, alpha=0.05)
        rank_df = pd.DataFrame({"model": model_names, "avg_rank": avg_ranks}).sort_values("avg_rank")
        print("\nPost-hoc Nemenyi (average ranks; lower is better):")
        print(rank_df.to_string(index=False))
        print(f"\nCritical Difference (CD) at alpha=0.05: {cd:.4f}")
        print("Models with average-rank difference > CD are significantly different (Nemenyi).")
        print()

        rank_df.to_csv(outdir / "nemenyi_avg_ranks.csv", index=False)

        plot_errorbar(
            summary_df.rename(columns={"macro_f1_mean": "metric_mean", "macro_f1_std": "metric_std"}),
            outdir / "plot_outer_cv_macro_f1.png",
            metric_mean_col="metric_mean",
            metric_std_col="metric_std",
        )

        labels = sorted(y.unique().tolist())
        for name in model_names:
            cm = confusion_matrix(y_true_oof[name], y_pred_oof[name], labels=labels)
            cm_norm = confusion_matrix(y_true_oof[name], y_pred_oof[name], labels=labels, normalize="true")

            pd.DataFrame(cm, index=labels, columns=labels).to_csv(outdir / f"confusion_{name}.csv")
            pd.DataFrame(cm_norm, index=labels, columns=labels).to_csv(outdir / f"confusion_{name}_norm_true.csv")

            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
            plt.figure(figsize=(8, 6))
            disp.plot(values_format="d", xticks_rotation=45)
            plt.title(f"Confusion matrix (OOF): {name}")
            plt.tight_layout()
            plt.savefig(outdir / f"confusion_{name}.png", dpi=200)
            plt.close()

            disp2 = ConfusionMatrixDisplay(confusion_matrix=cm_norm, display_labels=labels)
            plt.figure(figsize=(8, 6))
            disp2.plot(values_format=".2f", xticks_rotation=45)
            plt.title(f"Confusion matrix normalized by true class (OOF): {name}")
            plt.tight_layout()
            plt.savefig(outdir / f"confusion_{name}_norm_true.png", dpi=200)
            plt.close()

        per_class_rows = []
        for name in model_names:
            rep = classification_report(
                y_true_oof[name], y_pred_oof[name],
                labels=labels,
                output_dict=True,
                zero_division=0
            )
            for cls in labels:
                per_class_rows.append({
                    "model": name,
                    "class": cls,
                    "recall": rep[cls]["recall"],
                    "precision": rep[cls]["precision"],
                    "f1": rep[cls]["f1-score"],
                    "support": rep[cls]["support"],
                })

        per_class_df = pd.DataFrame(per_class_rows)
        per_class_df.to_csv(outdir / "per_class_metrics_oof.csv", index=False)
        print(f"Wrote: {outdir / 'per_class_metrics_oof.csv'}")

        #worst-class recall per model
        min_recall_df = (per_class_df.groupby("model")["recall"]
                         .min()
                         .reset_index(name="min_class_recall"))
        min_recall_df.to_csv(outdir / "min_class_recall.csv", index=False)
        print(f"Wrote: {outdir / 'min_class_recall.csv'}")

        select_df = summary_df.merge(min_recall_df, on="model", how="left")

        select_df = select_df.sort_values(
            ["macro_f1_mean", "min_class_recall"],
            ascending=[False, False]
        ).reset_index(drop=True)

        selected_model_name = select_df.loc[0, "model"]

        print("\n---- FINAL MODEL SELECTION ")
        print(select_df[["model", "macro_f1_mean", "min_class_recall"]].to_string(index=False))
        print(f"Selected model: {selected_model_name}")
        select_df.to_csv(outdir / "final_model_selection.csv", index=False)
        print(f"Wrote: {outdir / 'final_model_selection.csv'}")

        model_lookup = {name: (est, grid) for (name, est, grid) in models}
        base_est, _ = model_lookup[selected_model_name]

        selected_idx = model_names.index(selected_model_name)
        best_fold = int(np.argmax(fold_f1[:, selected_idx]))
        final_params = best_params_all[selected_model_name][best_fold]

        print(f"Final params chosen from best fold #{best_fold + 1}: {final_params}")

        final_est = clone(base_est)
        final_est.set_params(**final_params)
        final_est.fit(X, y)

        joblib.dump(final_est, outdir / "final_model_pipeline.joblib")
        print(f"Saved final pipeline to: {outdir / 'final_model_pipeline.joblib'}")

        print(f"Wrote: {outdir / 'results.txt'} (all prints)")
        print(f"Wrote: {outdir / 'outer_cv_summary.csv'}")
        print(f"Wrote: {outdir / 'nemenyi_avg_ranks.csv'}")
        print(f"Wrote plot: {outdir / 'plot_outer_cv_macro_f1.png'}")

        rows = []
        for name in model_names:
            for fold_idx, params in enumerate(best_params_all[name], start=1):
                rows.append({
                    "model": name,
                    "fold": fold_idx,
                    "best_params": json.dumps(params)
                })

        pd.DataFrame(rows).to_csv(outdir / "best_params_per_model.csv", index=False)
        print(f"Saved best params to: {outdir / 'best_params_per_model.csv'}")

    finally:
        sys.stdout = tee.stdout
        tee.close()


if __name__ == "__main__":
    main()