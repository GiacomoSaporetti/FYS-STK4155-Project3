import os

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, f1_score, roc_auc_score, roc_curve


# Save the current figure in figures/<name>.pdf and show it
def save_fig(name):
    os.makedirs("figures", exist_ok=True)
    plt.savefig(f"figures/{name}.pdf", bbox_inches="tight")
    plt.show()



# Final evaluation of ONE method on the test set (CNN, FFNN, ...)
#   tag:     name of the method ("cnn", "ffnn"): used in titles and names of the figures
#   results: output of seed_results, one dict per seed
#   images:  test images [N, 28, 28], in the same order as the labels (to show the mistakes)
#   names:   class names, e.g. full.classes
def final_report(tag, results, images, names):
    P_list = [r["P"] for r in results]          # test probabilities of each seed, [N, 10]
    Y = results[0]["Y"]                         # true labels [N], the same for every seed
    val_accs = [r["val_acc"] for r in results]
    K = len(names)

    # Mean over the seeds 
    accs = [(P.argmax(1) == Y).mean() for P in P_list]        # predicted class = highest probability
    f1s = [f1_score(Y, P.argmax(1), average="macro") for P in P_list]
    p = np.mean(accs)
    std_seeds = np.std(accs, ddof=1) if len(accs) > 1 else np.nan   # variability of the training
    se_binomial = np.sqrt(p * (1 - p) / len(Y))                     # finite test set
    time_s = np.mean([r["train_time"] for r in results])

    print(f"[{tag}] val acc: {np.mean(val_accs):.4f}")
    print(f"[{tag}] test acc: {p:.4f} ± {std_seeds:.4f} (seeds), binomial SE ≈ {se_binomial:.4f}, "
          f"macro F1 {np.mean(f1s):.4f}")
    print(f"[{tag}] params: {results[0]['n_params']:,} | train time: {time_s:.0f} s per model")

    # Details of ONE model (the seed with the best validation accuracy) 
    P = P_list[int(np.argmax(val_accs))]
    pred = P.argmax(1)
    print(classification_report(Y, pred, target_names=names, digits=3))

    # Confusion matrix (each row is a true class normalised to 1)
    cm = confusion_matrix(Y, pred)
    plt.figure(figsize=(3.0, 2.6))
    cmn = cm / cm.sum(1, keepdims=True)
    labels = np.char.mod("%.2f", cmn)   # nasconde i valori trascurabili
    sns.heatmap(cmn, annot=labels, fmt="", annot_kws={"size": 5}, cmap="Blues",
                xticklabels=names, yticklabels=names, cbar_kws={"label": "fraction of true class"})
    plt.xticks(rotation=45, ha="right")
    plt.xlabel("predicted"); plt.ylabel("true"); plt.title(f"Confusion matrix ({tag}, test)")
    save_fig(f"{tag}_confusion")

    # The 6 most frequent mistakes
    mistakes = [(cm[i, j], names[i], names[j]) for i in range(K) for j in range(K) if i != j]
    for n, true, wrong in sorted(mistakes, reverse=True)[:6]:
        print(f"{true} -> {wrong}: {n}")

    # ROC, one class against all the others. Curves only for the 3 classes with the lowest AUC
    auc = np.array([roc_auc_score(Y == k, P[:, k]) for k in range(K)])
    print("AUC per class: " + ", ".join(f"{n} {a:.4f}" for n, a in zip(names, auc))
          + f" | macro {auc.mean():.4f}")
    plt.figure(figsize=(3.0, 2.6))
    for k in np.argsort(auc)[:3]:
        fpr, tpr, _ = roc_curve(Y == k, P[:, k])
        plt.plot(fpr, tpr, label=f"{names[k]} (AUC {auc[k]:.3f})")
    plt.xlim(0, 0.3); plt.ylim(0.6, 1.0)        # zoom on the cornersince the curves are close to 1
    plt.xlabel("false positive rate"); plt.ylabel("true positive rate")
    plt.title(f"ROC, 3 hardest classes ({tag}, zoomed)"); plt.legend(loc="lower right")
    save_fig(f"{tag}_roc")

    # The 12 mistakes made with the highest confidence
    wrong = np.where(pred != Y)[0]
    worst = wrong[np.argsort(-P.max(1)[wrong])][:12]
    fig, axs = plt.subplots(2, 6, figsize=(7, 2.8))
    for ax, i in zip(axs.ravel(), worst):
        ax.imshow(images[i], cmap="gray"); ax.axis("off")
        ax.set_title(f"{names[Y[i]]}\n→ {names[pred[i]]} ({P[i].max():.2f})", fontsize=8)
    plt.tight_layout()
    save_fig(f"{tag}_errors")

    return {"test_acc": p, "acc_std_seeds": std_seeds, "acc_se_binomial": se_binomial,
            "f1_macro": np.mean(f1s), "n_params": results[0]["n_params"], "time_s": time_s}




def _mean_std(x, digits):
    sd = np.std(x, ddof=1) if len(x) > 1 else np.nan
    return f"{np.mean(x):.{digits}f} ± {sd:.{digits}f}"


# One row per method: parameters, training time, test accuracy and macro F1 (mean ± std over the seeds),
# and the binomial standard error of the accuracy.
# results: dict {"CNN": cnn_res, "FFNN": ffnn_res}, the outputs of seed_results
def summary_table(results):
    rows = []
    for name, res in results.items():
        Y = res[0]["Y"]
        accs = [(r["P"].argmax(1) == Y).mean() for r in res]
        f1s = [f1_score(Y, r["P"].argmax(1), average="macro") for r in res]
        p = np.mean(accs)
        rows.append({"Method": name,
                     "Parameters": res[0]["n_params"],
                     "Training time (s)": _mean_std([r["train_time"] for r in res], 0),
                     "Test accuracy": _mean_std(accs, 4),
                     "SE (binomial)": f"{np.sqrt(p * (1 - p) / len(Y)):.4f}",
                     "Macro F1": _mean_std(f1s, 4)})
    return pd.DataFrame(rows)



# Test accuracy vs training time, one point per model (mean ± std over the seeds).
# results: dict {"CNN deep": cnn_res, ...}, the outputs of seed_results.
# Name convention: the first word is the family ("CNN", "FFNN", "XGBoost", "LogReg"),
# the rest (if any) is the label shown next to the point.
def plot_acc_vs_time(results, name="acc_vs_time"):
    colors = {"CNN": "tab:blue", "FFNN": "tab:orange", "XGBoost": "tab:green", "LogReg": "tab:gray"}
    short = {"XGBoost": "GB", "LogReg": "LR"}
    sd = lambda x: np.std(x, ddof=1) if len(x) > 1 else 0.0

    plt.figure(figsize=(3.4, 2.6))
    seen = set()
    for label, res in results.items():
        Y = res[0]["Y"]
        accs = np.array([(r["P"].argmax(1) == Y).mean() for r in res])
        times = np.array([r["train_time"] for r in res])
        fam, _, rest = label.partition(" ")
        plt.errorbar(times.mean(), accs.mean(), xerr=sd(times), yerr=sd(accs), fmt="o", ms=4,
                     capsize=2, color=colors.get(fam, "k"), label=None if fam in seen else fam)
        seen.add(fam)
        plt.annotate(rest or short.get(fam, fam), (times.mean(), accs.mean()),
                     textcoords="offset points", xytext=(4, 3), fontsize=6)

    plt.xscale("log")
    plt.xlabel("Training time per model [s]"); plt.ylabel("Test accuracy")
    plt.grid(alpha=0.3); plt.legend(fontsize=6, loc="lower right")
    save_fig(name)