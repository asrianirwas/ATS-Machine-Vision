import os
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from tqdm import tqdm

from torchvision.datasets import EMNIST
from torchvision import transforms
from skimage.feature import hog

from sklearn.svm import LinearSVC
from sklearn.model_selection import LeaveOneOut, cross_val_predict, GridSearchCV
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score, f1_score

# -------------------------------------------------------------
# 1. Load EMNIST letters dataset
# -------------------------------------------------------------
def load_emnist_letters(download_dir="./data"):
    transform = transforms.Compose([transforms.ToTensor()])
    train = EMNIST(root=download_dir, split='letters', train=True, download=True, transform=transform)
    test = EMNIST(root=download_dir, split='letters', train=False, download=True, transform=transform)

    imgs, labels = [], []
    for ds in (train, test):
        for img, lbl in ds:
            arr = img.squeeze(0).numpy()
            imgs.append((arr * 255.0).astype(np.uint8))
            labels.append(int(lbl))
    imgs = np.stack(imgs, axis=0)
    labels = np.array(labels, dtype=int)
    return imgs, labels

# -------------------------------------------------------------
# 2. Sampling seimbang
# -------------------------------------------------------------
def balanced_sample(images, labels, samples_per_class=20, random_state=42):
    np.random.seed(random_state)
    classes = np.unique(labels)
    selected_idx = []
    for c in classes:
        idx = np.where(labels == c)[0]
        chosen = np.random.choice(idx, size=samples_per_class, replace=False)
        selected_idx.extend(chosen)
    np.random.shuffle(selected_idx)
    return images[selected_idx], labels[selected_idx]

# -------------------------------------------------------------
# 3. Ekstraksi fitur HOG
# -------------------------------------------------------------
def extract_hog_features(images):
    features = []
    for img in tqdm(images, desc="Extracting HOG"):
        fd = hog(img,
                 orientations=9,
                 pixels_per_cell=(4, 4),
                 cells_per_block=(2, 2),
                 block_norm='L2-Hys',
                 visualize=False)
        features.append(fd)
    return np.array(features)

# -------------------------------------------------------------
# 4. Main program
# -------------------------------------------------------------
def main():
    print("Loading EMNIST dataset...")
    X, y = load_emnist_letters()
    print("Dataset loaded:", X.shape, "labels:", y.shape)

    # ambil 26 kelas × 20 sampel = 520 total
    print("Sampling 20 per class...")
    X_bal, y_bal = balanced_sample(X, y, samples_per_class=20)
    print("Sampled shape:", X_bal.shape)
    print("Distribusi kelas:", Counter(y_bal))

    y_bal = y_bal - 1  # ubah label jadi 0–25

    # ekstraksi fitur HOG
    print("Ekstraksi fitur HOG...")
    X_hog = extract_hog_features(X_bal)
    print("Fitur HOG shape:", X_hog.shape)

    # ---------------------------------------------------------
    # 5. Parameter tuning sederhana (GridSearch)
    # ---------------------------------------------------------
    print("\nTuning parameter C (SVM)...")
    param_grid = {'C': [0.1, 1, 5]}
    gs = GridSearchCV(LinearSVC(max_iter=10000, dual=False), param_grid,
                      cv=3, scoring='accuracy', n_jobs=-1, verbose=1)
    gs.fit(X_hog, y_bal)
    best_C = gs.best_params_['C']
    print("Best parameter C:", best_C)

    # ---------------------------------------------------------
    # 6. Leave-One-Out Cross Validation
    # ---------------------------------------------------------
    print("\nMelakukan Leave-One-Out Cross Validation (LOOCV)...")
    loo = LeaveOneOut()
    model = LinearSVC(C=best_C, max_iter=10000, dual=False)
    y_pred = cross_val_predict(model, X_hog, y_bal, cv=loo, n_jobs=-1, verbose=1)

    # ---------------------------------------------------------
    # 7. Evaluasi performa
    # ---------------------------------------------------------
    acc = accuracy_score(y_bal, y_pred)
    prec = precision_score(y_bal, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_bal, y_pred, average='macro', zero_division=0)

    print(f"\n=== Hasil Evaluasi LOOCV ===")
    print(f"Akurasi       : {acc*100:.2f}%")
    print(f"Precision     : {prec:.4f}")
    print(f"F1-score      : {f1:.4f}")

    # laporan per kelas
    print("\nLaporan per kelas:")
    print(classification_report(y_bal, y_pred,
                                target_names=[chr(i + 65) for i in range(26)],
                                zero_division=0))

    # confusion matrix
    cm = confusion_matrix(y_bal, y_pred)
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, cmap='Blues')
    plt.title('Confusion Matrix (LOOCV)')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.colorbar()
    plt.show()

    # Simpan hasil
    os.makedirs("results", exist_ok=True)
    np.save("results/y_true.npy", y_bal)
    np.save("results/y_pred.npy", y_pred)
    np.save("results/confusion_matrix.npy", cm)

    with open("results/summary.txt", "w") as f:
        f.write(f"Akurasi: {acc:.4f}\nPrecision: {prec:.4f}\nF1: {f1:.4f}\n")
        f.write(f"Best C: {best_C}\n")

    print("\nHasil evaluasi disimpan di folder 'results/'.")

if __name__ == "__main__":
    main()
