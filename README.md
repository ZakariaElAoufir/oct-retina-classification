# Classification d'images OCT de la rétine

Un modèle de deep learning qui reconnaît, sur une image OCT de la rétine, l'une de quatre catégories : **CNV**, **DME**, **DRUSEN** ou **NORMAL**. Une application Streamlit permet de déposer une image et d'obtenir la prédiction avec la probabilité de chaque classe.

Projet académique réalisé en solo.

> **Avertissement :** projet d'apprentissage, sans validation clinique. Il ne doit pas servir à poser un diagnostic.

<p align="center">
  <img src="docs/app-streamlit.png" alt="L'application Streamlit : une image OCT déposée, classée DME à 72 %, avec la probabilité de chaque classe" width="420">
</p>

## Résultats

| Mesure | Valeur |
|---|---|
| Précision sur le jeu de test | **89,5 %** (10 933 images) |
| Perte sur le jeu de test | 0,302 |
| Meilleure précision en validation | 89,9 % (époque 2) |

L'entraînement s'arrête après 4 époques : l'arrêt anticipé (`EarlyStopping`, patience de 2) constate que la perte de validation ne s'améliore plus et restaure les poids de l'époque 2.

## Les quatre classes

| Classe | Signification |
|---|---|
| CNV | Néovascularisation choroïdienne |
| DME | Œdème maculaire diabétique |
| DRUSEN | Dépôts de drusen, fréquents dans la DMLA précoce |
| NORMAL | Rétine sans anomalie |

## Données

Jeu de données Kaggle [Labeled Optical Coherence Tomography (OCT)](https://www.kaggle.com/datasets/anirudhcv/labeled-optical-coherence-tomography-oct), environ 6,7 Go, déjà réparti en trois dossiers :

| Jeu | Images |
|---|---|
| Entraînement | 76 515 |
| Validation | 21 861 |
| Test | 10 933 |

Les images ne sont pas incluses dans ce dépôt. Consultez la page du jeu de données pour sa licence et ses conditions d'utilisation.

## Le modèle

Apprentissage par transfert à partir de **MobileNetV2**, pré-entraîné sur ImageNet :

1. images redimensionnées en 224 × 224 et normalisées entre 0 et 1 ;
2. MobileNetV2 sans sa couche de classification, poids **gelés** ;
3. `GlobalAveragePooling2D`, puis `Dropout(0.2)` ;
4. une couche `Dense` de 4 sorties en softmax.

Seuls les 5 124 paramètres de la tête de classification sont entraînés, sur 2,26 millions au total. Optimiseur Adam, perte `sparse_categorical_crossentropy`, lots de 16 images.

## Contenu du dépôt

| Fichier | Rôle |
|---|---|
| `deeplearning_project_eyes.ipynb` | Notebook Google Colab : téléchargement des données, préparation, entraînement, courbes et évaluation |
| `best_model.keras` | Modèle entraîné (9,7 Mo) |
| `app.py` | Application Streamlit de prédiction |
| `requirements.txt` | Dépendances Python de l'application |
| `docs/app-streamlit.png` | Capture de l'application |

## Lancer l'application

Avec Python 3.10 ou plus récent :

```bash
pip install -r requirements.txt
streamlit run app.py
```

L'application s'ouvre dans le navigateur. Déposez une image OCT au format JPG ou PNG : elle affiche la classe prédite, sa confiance et la probabilité de chacune des quatre classes. `best_model.keras` doit se trouver dans le même dossier que `app.py`.

## Réentraîner le modèle

Le notebook est prévu pour Google Colab, de préférence avec un GPU :

1. Créez un jeton d'API sur votre compte Kaggle (`kaggle.json`).
2. Ouvrez `deeplearning_project_eyes.ipynb` dans Colab et exécutez les cellules dans l'ordre ; la deuxième vous demande d'importer `kaggle.json`.
3. Le notebook télécharge le jeu de données, entraîne le modèle, trace les courbes de précision et de perte, l'évalue sur le jeu de test et enregistre `best_model.keras`.

Ne publiez jamais votre `kaggle.json`, ni une version du notebook dont les sorties l'affichent.

## Limites et pistes

- La base MobileNetV2 reste gelée : dégeler ses dernières couches avec un faible taux d'apprentissage améliorerait probablement les résultats.
- L'évaluation ne mesure que la précision globale : une matrice de confusion et un rappel par classe diraient quelles maladies sont confondues.
- Aucune augmentation de données n'est appliquée pendant l'entraînement.
- L'application ne vérifie pas que l'image déposée est bien une image OCT.

## Technologies

Python, TensorFlow / Keras, MobileNetV2, Streamlit, NumPy, Pillow, Google Colab, Kaggle.

## Auteur

Zakaria El Aoufir · [Portfolio](https://zakariaelaoufir.github.io/) · [GitHub](https://github.com/ZakariaElAoufir) · [LinkedIn](https://www.linkedin.com/in/zakaria-el-aoufir-329627282)
