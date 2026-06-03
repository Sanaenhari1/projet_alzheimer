import cv2
import numpy as np
import os
from tqdm import tqdm

# ─────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────

DATASET_PATH = "OriginalDataset"
OUTPUT_PATH  = "AugmentedDataset"
NB_AUGMENTATIONS = 10

# ─────────────────────────────────────────
# FONCTIONS DE TRANSFORMATION
# ─────────────────────────────────────────

def rotation(image):
    angle = np.random.uniform(-15, 15)
    h, w = image.shape[:2]
    centre = (w // 2, h // 2)
    matrice = cv2.getRotationMatrix2D(centre, angle, 1.0)
    return cv2.warpAffine(image, matrice, (w, h))

def miroir(image):
    return cv2.flip(image, 1)

def zoom(image):
    facteur = np.random.uniform(0.9, 1.1)
    h, w = image.shape[:2]
    h_new = int(h * facteur)
    w_new = int(w * facteur)
    image_zoomee = cv2.resize(image, (w_new, h_new))
    if facteur > 1:
        debut_h = (h_new - h) // 2
        debut_w = (w_new - w) // 2
        return image_zoomee[debut_h:debut_h+h, debut_w:debut_w+w]
    else:
        result = np.zeros_like(image)
        debut_h = (h - h_new) // 2
        debut_w = (w - w_new) // 2
        result[debut_h:debut_h+h_new, debut_w:debut_w+w_new] = image_zoomee
        return result

def luminosite(image):
    facteur = np.random.uniform(0.7, 1.3)
    return np.clip(image * facteur, 0, 255).astype(np.uint8)

def decalage(image):
    h, w = image.shape[:2]
    tx = np.random.randint(-10, 10)
    ty = np.random.randint(-10, 10)
    matrice = np.float32([[1, 0, tx], [0, 1, ty]])
    return cv2.warpAffine(image, matrice, (w, h))

def augmenter_image(image):
    transformations = [rotation, miroir, zoom, luminosite, decalage]
    transformation = np.random.choice(transformations)
    return transformation(image)

# ─────────────────────────────────────────
# SCRIPT PRINCIPAL
# ─────────────────────────────────────────

classes = ['NonDemented', 'VeryMildDemented',
           'MildDemented', 'ModerateDemented']

for classe in classes:

    dossier_original = os.path.join(DATASET_PATH, classe)
    dossier_sortie   = os.path.join(OUTPUT_PATH, classe)
    os.makedirs(dossier_sortie, exist_ok=True)

    images = os.listdir(dossier_original)
    print(f"\n Classe : {classe}")
    print(f" Images originales : {len(images)}")

    compteur = 0

    for nom_image in tqdm(images):
        chemin = os.path.join(dossier_original, nom_image)
        img = cv2.imread(chemin, cv2.IMREAD_GRAYSCALE)

        if img is None:
            continue

        img = cv2.resize(img, (128, 128))

        # Copier l'image originale
        cv2.imwrite(
            os.path.join(dossier_sortie, f"orig_{compteur}.jpg"),
            img
        )
        compteur += 1

        # Créer 10 nouvelles images
        for i in range(NB_AUGMENTATIONS):
            img_aug = augmenter_image(img)
            cv2.imwrite(
                os.path.join(dossier_sortie, f"aug_{compteur}_{i}.jpg"),
                img_aug
            )
        compteur += 1

    print(f" Images après augmentation : {compteur}")

print("\n Augmentation terminée !")
print(f" Dataset augmenté dans : {OUTPUT_PATH}")