# %% [markdown]
# # Détection de la Maladie d'Alzheimer — ML vs Deep Learning
#
# **Dataset:** Augmented Alzheimer MRI Dataset (Kaggle)
# **Problème:** Classification multi-classes (4 stades)
# **Objectif:** Comparer les approches ML classique vs CNN simple (sans Transfer Learning)
#
# ---
# ### Classes:
# - `NonDemented` — Pas de démence
# - `VeryMildDemented` — Démence très légère
# - `MildDemented` — Démence légère
# - `ModerateDemented` — Démence modérée

# %% [markdown]
# ## ÉTAPE 1 — Importation des bibliothèques

# %%
# ── Core ──
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ── Image processing ──
import cv2
from skimage.feature import hog
from PIL import Image

# ── ML ──
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, f1_score
)
from sklearn.decomposition import PCA

# ── Deep Learning ──
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten,
    Dense, Dropout, BatchNormalization
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator

print('Toutes les bibliothèques importées avec succès')
print(f'TensorFlow version: {tf.__version__}')

# %% [markdown]
# ## ÉTAPE 2 — Chargement du Dataset

# %%
BASE_DIR = 'OriginalDataset'

CLASS_NAMES = ['MildDemented', 'ModerateDemented', 'NonDemented', 'VeryMildDemented']
IMG_SIZE    = 64   # taille réduite pour accélérer ML et DL

def load_dataset(base_dir, class_names, img_size):
    """Charge toutes les images et retourne X (tableaux numpy) et y (labels)."""
    X, y = [], []
    for label, class_name in enumerate(class_names):
        folder = os.path.join(base_dir, class_name)
        files  = os.listdir(folder)
        print(f'  {class_name}: {len(files)} images')
        for fname in files:
            path = os.path.join(folder, fname)
            img  = cv2.imread(path)
            if img is None:
                continue
            img = cv2.resize(img, (img_size, img_size))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            X.append(img)
            y.append(label)
    return np.array(X), np.array(y)

print('Chargement des images...')
X, y = load_dataset(BASE_DIR, CLASS_NAMES, IMG_SIZE)
print(f'\n Dataset chargé: {X.shape[0]} images, taille {IMG_SIZE}x{IMG_SIZE}')

# %% [markdown]
# ## ÉTAPE 3 — Exploration et Analyse des Données (EDA)

# %%
# ── Distribution des classes ──
unique, counts = np.unique(y, return_counts=True)
class_dist = dict(zip([CLASS_NAMES[i] for i in unique], counts))

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52']
plt.bar(class_dist.keys(), class_dist.values(), color=colors, edgecolor='black')
plt.title('Distribution des Classes', fontsize=13, fontweight='bold')
plt.xlabel('Classe')
plt.ylabel('Nombre d\'images')
plt.xticks(rotation=15)
for i, (k, v) in enumerate(class_dist.items()):
    plt.text(i, v + 50, str(v), ha='center', fontweight='bold')

plt.subplot(1, 2, 2)
plt.pie(class_dist.values(), labels=class_dist.keys(),
        colors=colors, autopct='%1.1f%%', startangle=90)
plt.title('Répartition (%)', fontsize=13, fontweight='bold')

plt.tight_layout()
plt.show()
print('\n📊 Résumé du dataset:')
print(pd.DataFrame({'Classe': list(class_dist.keys()), 'Nombre': list(class_dist.values())}))

# %%
# ── Affichage d'exemples d'images par classe ──
fig, axes = plt.subplots(4, 5, figsize=(14, 12))
fig.suptitle('Exemples d\'images IRM par classe', fontsize=15, fontweight='bold')

for cls_idx, cls_name in enumerate(CLASS_NAMES):
    indices = np.where(y == cls_idx)[0][:5]
    for col, idx in enumerate(indices):
        axes[cls_idx, col].imshow(X[idx])
        axes[cls_idx, col].axis('off')
        if col == 0:
            axes[cls_idx, col].set_ylabel(cls_name, fontsize=9, fontweight='bold')

plt.tight_layout()
plt.show()

# %% [markdown]
# ## ÉTAPE 4 — Preprocessing

# %%
# ── Normalisation des images (0-255) → (0.0-1.0) ──
X_normalized = X.astype('float32') / 255.0

print(f'Avant normalisation : min={X.min()}, max={X.max()}')
print(f'Après normalisation : min={X_normalized.min():.2f}, max={X_normalized.max():.2f}')

# ── Split Train / Validation / Test (70% / 15% / 15%) ──
X_temp, X_test, y_temp, y_test = train_test_split(
    X_normalized, y, test_size=0.15, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.176, random_state=42, stratify=y_temp  # 0.176 * 0.85 ≈ 0.15
)

print(f'\n Split effectué:')
print(f'  Train      : {X_train.shape[0]} images ({X_train.shape[0]/len(X)*100:.1f}%)')
print(f'  Validation : {X_val.shape[0]} images ({X_val.shape[0]/len(X)*100:.1f}%)')
print(f'  Test       : {X_test.shape[0]} images ({X_test.shape[0]/len(X)*100:.1f}%)')

# %% [markdown]
# ## ÉTAPE 5 — Feature Engineering (pour ML classique)
#
# > Les modèles ML ne travaillent pas sur des images directement.
# > On extrait des **features HOG** (Histogram of Oriented Gradients) qui capturent les contours et formes.

# %%
def extract_hog_features(images):
    """Extrait les features HOG de chaque image."""
    features = []
    for img in images:
        # Convertir en niveaux de gris pour HOG
        gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        feat = hog(
            gray,
            orientations=8,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            visualize=False
        )
        features.append(feat)
    return np.array(features)

print('🔧 Extraction des features HOG...')
X_train_hog = extract_hog_features(X_train)
X_val_hog   = extract_hog_features(X_val)
X_test_hog  = extract_hog_features(X_test)
print(f'✅ Features HOG extraites: {X_train_hog.shape[1]} features par image')

# ── Réduction de dimension avec PCA (garder 95% de la variance) ──
print('\n🔧 Application de PCA...')
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_hog)
X_val_scaled   = scaler.transform(X_val_hog)
X_test_scaled  = scaler.transform(X_test_hog)

pca = PCA(n_components=0.95, random_state=42)
X_train_pca = pca.fit_transform(X_train_scaled)
X_val_pca   = pca.transform(X_val_scaled)
X_test_pca  = pca.transform(X_test_scaled)

print(f'✅ PCA: {X_train_hog.shape[1]} features → {X_train_pca.shape[1]} composantes (95% variance)')

# %% [markdown]
# ## ÉTAPE 6 — PARTIE ML : Entraînement des Modèles Classiques

# %%
# ── Dictionnaire pour stocker les résultats ──
ml_results = {}

def evaluate_model(model, X_tr, y_tr, X_te, y_te, name):
    """Entraîne et évalue un modèle ML, retourne les métriques."""
    import time
    start = time.time()
    model.fit(X_tr, y_tr)
    train_time = time.time() - start

    y_pred = model.predict(X_te)
    acc    = accuracy_score(y_te, y_pred)
    f1     = f1_score(y_te, y_pred, average='weighted')

    print(f"\n{'='*50}")
    print(f' {name}')
    print(f'  Accuracy  : {acc*100:.2f}%')
    print(f'  F1-Score  : {f1:.4f}')
    print(f'  Temps     : {train_time:.2f}s')
    print(f'\n{classification_report(y_te, y_pred, target_names=CLASS_NAMES)}')

    return {'model': model, 'accuracy': acc, 'f1': f1, 'time': train_time, 'y_pred': y_pred}

# %%
# ── Logistic Regression ──
print('Entraînement: Logistic Regression...')
lr = LogisticRegression(max_iter=1000, random_state=42, C=1.0)
ml_results['Logistic Regression'] = evaluate_model(
    lr, X_train_pca, y_train, X_test_pca, y_test, 'Logistic Regression'
)

# %%
# ── SVM ──
print('Entraînement: SVM...')
svm = SVC(kernel='rbf', C=10, gamma='scale', random_state=42)
ml_results['SVM'] = evaluate_model(
    svm, X_train_pca, y_train, X_test_pca, y_test, 'SVM (RBF kernel)'
)

# %%
# ── Random Forest ──
print('Entraînement: Random Forest...')
rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
ml_results['Random Forest'] = evaluate_model(
    rf, X_train_pca, y_train, X_test_pca, y_test, 'Random Forest'
)

# %%
# ── KNN ──
print('Entraînement: KNN...')
knn = KNeighborsClassifier(n_neighbors=5, metric='euclidean', n_jobs=-1)
ml_results['KNN'] = evaluate_model(
    knn, X_train_pca, y_train, X_test_pca, y_test, 'KNN (k=5)'
)

# %%
# ── Matrices de confusion ML ──
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Matrices de Confusion — Modèles ML', fontsize=15, fontweight='bold')
axes = axes.flatten()

for idx, (name, res) in enumerate(ml_results.items()):
    cm = confusion_matrix(y_test, res['y_pred'])
    sns.heatmap(
        cm, annot=True, fmt='d', ax=axes[idx],
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
        cmap='Blues'
    )
    axes[idx].set_title(f'{name}\nAccuracy: {res["accuracy"]*100:.1f}%')
    axes[idx].set_xlabel('Prédit')
    axes[idx].set_ylabel('Réel')
    axes[idx].tick_params(axis='x', rotation=30)

plt.tight_layout()
plt.show()

# %% [markdown]
# ## ÉTAPE 7 — PARTIE DEEP LEARNING : CNN Simple (From Scratch)
#
# > **Aucun Transfer Learning** — Le CNN est construit et entraîné entièrement depuis zéro.

# %%
# ── Préparation des labels pour DL (one-hot encoding) ──
NUM_CLASSES = len(CLASS_NAMES)

y_train_cat = to_categorical(y_train, NUM_CLASSES)
y_val_cat   = to_categorical(y_val,   NUM_CLASSES)
y_test_cat  = to_categorical(y_test,  NUM_CLASSES)

print(f'Shape X_train (DL): {X_train.shape}')
print(f'Shape y_train_cat : {y_train_cat.shape}')

# %%
# ── Architecture CNN Simple (FROM SCRATCH — pas de Transfer Learning) ──
def build_cnn(input_shape, num_classes):
    model = Sequential([
        # ─── Bloc 1 ───
        Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=input_shape),
        BatchNormalization(),
        Conv2D(32, (3, 3), activation='relu', padding='same'),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # ─── Bloc 2 ───
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # ─── Bloc 3 ───
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # ─── Classifieur ───
        Flatten(),
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')  # Sortie: 4 classes
    ])

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

cnn_model = build_cnn(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=NUM_CLASSES)
cnn_model.summary()

# %%
# ── Data Augmentation (uniquement sur train) ──
datagen = ImageDataGenerator(
    rotation_range=10,
    zoom_range=0.1,
    horizontal_flip=True,
    width_shift_range=0.1,
    height_shift_range=0.1
)
datagen.fit(X_train)

# ── Callbacks ──
callbacks = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6, verbose=1)
]

# ── Entraînement ──
import time
start_dl = time.time()

history = cnn_model.fit(
    datagen.flow(X_train, y_train_cat, batch_size=32),
    epochs=30,
    validation_data=(X_val, y_val_cat),
    callbacks=callbacks,
    verbose=1
)

dl_train_time = time.time() - start_dl
print(f'\n✅ CNN entraîné en {dl_train_time:.1f} secondes')

# %%
# ── Courbes d'apprentissage ──
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Courbes d\'Apprentissage — CNN', fontsize=14, fontweight='bold')

# Accuracy
axes[0].plot(history.history['accuracy'],     label='Train',      color='#4C72B0', linewidth=2)
axes[0].plot(history.history['val_accuracy'], label='Validation', color='#DD8452', linewidth=2)
axes[0].set_title('Accuracy')
axes[0].set_xlabel('Époque')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Loss
axes[1].plot(history.history['loss'],     label='Train',      color='#4C72B0', linewidth=2)
axes[1].plot(history.history['val_loss'], label='Validation', color='#DD8452', linewidth=2)
axes[1].set_title('Loss')
axes[1].set_xlabel('Époque')
axes[1].set_ylabel('Loss')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %%
# ── Évaluation CNN sur Test Set ──
y_pred_proba = cnn_model.predict(X_test)
y_pred_cnn   = np.argmax(y_pred_proba, axis=1)

cnn_acc = accuracy_score(y_test, y_pred_cnn)
cnn_f1  = f1_score(y_test, y_pred_cnn, average='weighted')

print('\n' + '='*50)
print('📌 CNN Simple (From Scratch)')
print(f'  Accuracy  : {cnn_acc*100:.2f}%')
print(f'  F1-Score  : {cnn_f1:.4f}')
print(f'  Temps     : {dl_train_time:.1f}s')
print(f'\n{classification_report(y_test, y_pred_cnn, target_names=CLASS_NAMES)}')

# Matrice de confusion CNN
plt.figure(figsize=(7, 6))
cm_cnn = confusion_matrix(y_test, y_pred_cnn)
sns.heatmap(
    cm_cnn, annot=True, fmt='d',
    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
    cmap='Oranges'
)
plt.title(f'Matrice de Confusion — CNN\nAccuracy: {cnn_acc*100:.1f}%', fontweight='bold')
plt.xlabel('Prédit')
plt.ylabel('Réel')
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## ÉTAPE 8 — COMPARAISON ML vs DL (Tableau Final)

# %%
# ── Tableau comparatif ──
results_data = []
for name, res in ml_results.items():
    results_data.append({
        'Modèle'    : name,
        'Type'      : 'ML Classique',
        'Accuracy'  : f"{res['accuracy']*100:.2f}%",
        'F1-Score'  : f"{res['f1']:.4f}",
        'Temps (s)' : f"{res['time']:.2f}"
    })

results_data.append({
    'Modèle'    : 'CNN (From Scratch)',
    'Type'      : 'Deep Learning',
    'Accuracy'  : f"{cnn_acc*100:.2f}%",
    'F1-Score'  : f"{cnn_f1:.4f}",
    'Temps (s)' : f"{dl_train_time:.1f}"
})

df_results = pd.DataFrame(results_data)
print('\n📊 TABLEAU COMPARATIF FINAL — ML vs DL')
print('='*65)
print(df_results.to_string(index=False))
print('='*65)

# %%
# ── Graphique comparatif ──
model_names = [r['Modèle'] for r in results_data]
accuracies  = [float(r['Accuracy'].replace('%', '')) for r in results_data]
f1_scores   = [float(r['F1-Score']) for r in results_data]
colors_bar  = ['#4C72B0'] * len(ml_results) + ['#C44E52']

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Comparaison ML vs Deep Learning', fontsize=15, fontweight='bold')

# Accuracy
bars = axes[0].bar(model_names, accuracies, color=colors_bar, edgecolor='black', width=0.6)
axes[0].set_title('Accuracy (%)', fontsize=12)
axes[0].set_ylabel('Accuracy (%)')
axes[0].set_ylim([0, 100])
axes[0].tick_params(axis='x', rotation=30)
for bar, acc in zip(bars, accuracies):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f'{acc:.1f}%', ha='center', fontsize=9, fontweight='bold')

# F1-Score
bars2 = axes[1].bar(model_names, f1_scores, color=colors_bar, edgecolor='black', width=0.6)
axes[1].set_title('F1-Score', fontsize=12)
axes[1].set_ylabel('F1-Score')
axes[1].set_ylim([0, 1])
axes[1].tick_params(axis='x', rotation=30)
for bar, f1 in zip(bars2, f1_scores):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f'{f1:.3f}', ha='center', fontsize=9, fontweight='bold')

# Légende
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#4C72B0', label='ML Classique'),
    Patch(facecolor='#C44E52', label='Deep Learning (CNN)')
]
fig.legend(handles=legend_elements, loc='upper right', fontsize=11)

plt.tight_layout()
plt.show()

# %% [markdown]
# ## ÉTAPE 9 — Conclusion et Analyse

# %%
# ── Meilleur modèle ML ──
best_ml_name = max(ml_results, key=lambda k: ml_results[k]['accuracy'])
best_ml_acc  = ml_results[best_ml_name]['accuracy']

print('='*60)
print('📝 CONCLUSION FINALE')
print('='*60)
print(f'\n🏆 Meilleur modèle ML  : {best_ml_name}')
print(f'   Accuracy            : {best_ml_acc*100:.2f}%')
print(f'\n🧠 CNN (Deep Learning) : {cnn_acc*100:.2f}% Accuracy')

diff = (cnn_acc - best_ml_acc) * 100
if diff > 0:
    print(f'\n✅ Le CNN surpasse le meilleur modèle ML de {diff:.2f}%')
    print('   → Le CNN apprend directement les patterns visuels des IRM')
    print('   → Il capture des caractéristiques spatiales complexes automatiquement')
else:
    print(f'\n⚠️  Le meilleur modèle ML surpasse le CNN de {abs(diff):.2f}%')
    print('   → Avec plus d\'epochs ou de tuning, le CNN pourrait faire mieux')

print('\n📌 Avantages ML:')
print('   - Entraînement rapide')
print('   - Interprétable (Random Forest: feature importance)')
print('   - Fonctionne bien sur de petits datasets')
print('\n📌 Avantages DL (CNN):')
print('   - Apprend les features automatiquement depuis les pixels')
print('   - Meilleur sur grands datasets d\'images')
print('   - Pas besoin de feature engineering manuel')
print('='*60)

# %%
# ── Sauvegarde du modèle CNN ──
cnn_model.save('alzheimer_cnn_scratch.keras')
print('✅ Modèle CNN sauvegardé: alzheimer_cnn_scratch.keras')


