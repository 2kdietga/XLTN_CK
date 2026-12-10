"""Compare 4 FFT variants on TEST set and save confusion matrices.

Run:
python -m B1.compare_variants TRAIN_ROOT TEST_ROOT
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from B1.preprocessing import preprocess_vowel
from B1.fft_features import N_FFT_VALUES, mean_fft_feature
from B1.training import list_vowel_files, VOWELS


ROOT = Path(__file__).resolve().parents[1]


# =========================
# Feature processing utils
# =========================
def pre_emphasis(signal, alpha=0.97):
    out = np.empty_like(signal)
    out[0] = signal[0]
    out[1:] = signal[1:] - alpha * signal[:-1]
    return out


def l2_normalize(vec):
    norm = np.linalg.norm(vec)
    if norm == 0:
        return vec
    return vec / norm


def extract_feature_from_preprocessed(data, n_fft, use_preemphasis=False, use_l2=False, alpha=0.97):
    frames = data["frames"].copy()

    if use_preemphasis:
        frames = np.array([pre_emphasis(f, alpha=alpha) for f in frames])

    feat = mean_fft_feature(frames, n_fft)

    if use_l2:
        feat = l2_normalize(feat)

    return feat


# =========================
# Train prototypes
# =========================
def train_variant(train_root, use_preemphasis=False, use_l2=False, alpha=0.97):
    files = list_vowel_files(train_root)
    features = {n: {v: [] for v in VOWELS} for n in N_FFT_VALUES}

    for speaker, vowel, path in files:
        data = preprocess_vowel(path)

        for n in N_FFT_VALUES:
            feat = extract_feature_from_preprocessed(
                data, n,
                use_preemphasis=use_preemphasis,
                use_l2=use_l2,
                alpha=alpha
            )
            features[n][vowel].append(feat)

    prototypes = {
        n: np.stack([np.mean(np.stack(features[n][v]), axis=0) for v in VOWELS])
        for n in N_FFT_VALUES
    }

    return prototypes


# =========================
# Predict on TEST
# =========================
def predict_variant(test_root, prototypes, use_preemphasis=False, use_l2=False, alpha=0.97):
    files = list_vowel_files(test_root)
    rows = []

    for speaker, true_label, path in files:
        data = preprocess_vowel(path)

        for n in N_FFT_VALUES:
            feat = extract_feature_from_preprocessed(
                data, n,
                use_preemphasis=use_preemphasis,
                use_l2=use_l2,
                alpha=alpha
            )

            proto = prototypes[n]
            distances = np.linalg.norm(proto - feat[None, :], axis=1)
            pred_idx = int(np.argmin(distances))
            pred_label = VOWELS[pred_idx]

            row = {
                "file": path.relative_to(Path(test_root)).as_posix(),
                "speaker": speaker,
                "n_fft": n,
                "true_label": true_label,
                "predicted_label": pred_label,
                "correct": "CORRECT" if pred_label == true_label else "WRONG",
            }
            for i, v in enumerate(VOWELS):
                row[f"distance_{v}"] = float(distances[i])

            rows.append(row)

    return rows


# =========================
# Save confusion matrix
# =========================
def save_confusion_matrix(y_true, y_pred, title, out_png, out_csv):
    cm = confusion_matrix(y_true, y_pred, labels=list(VOWELS))

    # save csv
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true/pred"] + list(VOWELS))
        for label, row in zip(VOWELS, cm):
            writer.writerow([label] + row.tolist())

    # draw
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(VOWELS)))
    ax.set_yticks(range(len(VOWELS)))
    ax.set_xticklabels([f"/{v}/" for v in VOWELS])
    ax.set_yticklabels([f"/{v}/" for v in VOWELS])
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)

    # Tự động đổi màu chữ theo độ đậm của ô
    threshold = cm.max() * 0.5

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = cm[i, j]

            text_color = "white" if value >= threshold else "black"

            ax.text(
                j, i, str(value),
                ha="center",
                va="center",
                color=text_color,
                fontsize=12,
                fontweight="bold"
            )

    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)

    return cm


def save_predictions(rows, out_csv):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_variant(name, train_root, test_root, use_preemphasis, use_l2, alpha, output_dir):
    print(f"\n=== {name} ===")
    prototypes = train_variant(train_root, use_preemphasis, use_l2, alpha)
    rows = predict_variant(test_root, prototypes, use_preemphasis, use_l2, alpha)

    var_dir = output_dir / name
    var_dir.mkdir(parents=True, exist_ok=True)
    save_predictions(rows, var_dir / "predictions.csv")

    summary = []

    for n in N_FFT_VALUES:
        sub = [r for r in rows if int(r["n_fft"]) == n]
        y_true = [r["true_label"] for r in sub]
        y_pred = [r["predicted_label"] for r in sub]
        correct = sum(t == p for t, p in zip(y_true, y_pred))
        total = len(y_true)
        acc = correct / total * 100.0

        cm = save_confusion_matrix(
            y_true, y_pred,
            title=f"{name} - Confusion matrix - N_FFT={n} | Accuracy={acc:.2f}%",
            out_png=var_dir / f"confusion_matrix_{n}.png",
            out_csv=var_dir / f"confusion_matrix_{n}.csv"
        )

        summary.append({
            "variant": name,
            "n_fft": n,
            "correct": correct,
            "wrong": total - correct,
            "accuracy": acc,
        })

        print(f"N_FFT={n}: {correct}/{total} = {acc:.2f}%")
        print(cm)

    with open(var_dir / "accuracy_summary.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["variant", "n_fft", "correct", "wrong", "accuracy"])
        writer.writeheader()
        writer.writerows(summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("train_root", type=Path)
    parser.add_argument("test_root", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "B1/results/compare_variants")
    parser.add_argument("--alpha", type=float, default=0.97)
    args = parser.parse_args()

    variants = [
        ("baseline", False, False),
        ("preemphasis_only", True, False),
        ("l2_only", False, True),
        ("preemphasis_l2", True, True),
    ]

    for name, pe, l2 in variants:
        evaluate_variant(
            name=name,
            train_root=args.train_root,
            test_root=args.test_root,
            use_preemphasis=pe,
            use_l2=l2,
            alpha=args.alpha,
            output_dir=args.output_dir
        )

    print("\nDone. Output:", args.output_dir.resolve())


if __name__ == "__main__":
    main()