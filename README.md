# 🚀 Analyse de Sentiment avec BERT et PyTorch

Ce projet présente une solution complète de traitement du langage naturel (NLP) pour classifier des textes en trois catégories de sentiments : **Négatif**, **Neutre** et **Positif**. Il intègre l'entraînement d'un modèle de langage pré-entraîné (BERT), son évaluation, ainsi qu'une interface web interactive développée avec Gradio.

---

## 📊 1. Le Jeu de Données

Le modèle a été entraîné sur un jeu de données textuelles annoté de manière supervisée. 
* **Nature des données :** Avis clients, retours utilisateurs et phrases textuelles courtes en français.
* **Format :** Un fichier structuré (CSV) contenant deux colonnes principales : le texte brut et son étiquette (label).
* **Labels cibles (3 classes) :**
  * `0` : 🔴 Négatif
  * `1` : 🟡 Neutre
  * `2` : 🟢 Positif

---

## ⚙️ 2. Choix d'Entraînement et Architecture

Pour obtenir des prédictions précises avec peu de données, nous avons opté pour le **Fine-Tuning** (ajustement fin) d'un modèle transformeur pré-entraîné.

* **Modèle choisi :** `bert-base-multilingual-cased` (ou un modèle spécialisé comme `dbmdz/bert-base-french-europeana-cased`). Ce choix permet de bénéficier d'une excellente compréhension contextuelle de la langue française sans repartir de zéro.
* **Tokenisation :** Utilisation du `BertTokenizer` natif avec une longueur maximale fixée à 128 tokens (`max_length=128`), appliquant une troncature et un rembourrage (*padding*) systématiques pour uniformiser les tenseurs d'entrée.
* **Hyperparamètres :**
  * **Optimiseur :** `AdamW` (adapté pour les Transformers).
  * **Taux d'apprentissage (Learning Rate) :** `2e-5` (une valeur faible pour éviter de détruire les poids pré-entraînés).
  * **Époques :** `3` (suffisant pour converger sans surapprentissage sur de petits volumes).
  * **Taille de lot (Batch Size) :** `2` (adaptable selon la mémoire GPU disponible).

---

## 📈 3. Résultats Obtenus

L'entraînement affiche une baisse constante de la fonction de perte (*Loss*) au fil des époques, ce qui démontre le bon apprentissage du modèle :

* **Époque 1/3 :** Loss initiale élevée (ajustement des poids aux nouvelles classes).
* **Époque 2/3 :** Diminution significative de la Loss, amélioration de la distinction des nuances (notamment le sentiment neutre).
* **Époque 3/3 :** Stabilisation de la Loss. Le modèle est capable de classifier correctement les exemples de test et gère efficacement l'ironie simple ou les formulations contrastées.

Le modèle finalisé et son tokenizer sont sauvegardés localement dans le dossier `./mon_modele_sentiment`.

---

## ⚠️ 4. Difficultés Rencontrées

La mise en œuvre de ce pipeline de Deep Learning a soulevé plusieurs défis techniques :

1. **Déséquilibre des classes :** Les jeux de données réels contiennent souvent beaucoup plus d'avis extrêmes (très positifs ou très négatifs) que d'avis neutres. Le modèle avait initialement du mal à prédire la classe `1` (Neutre).
2. **Ressources matérielles (Calcul) :** L'entraînement de modèles BERT est extrêmement gourmand en ressources. L'utilisation d'un GPU (`cuda`) s'est avérée indispensable pour éviter des temps de calcul prohibitifs sur CPU.
3. **Gestion des longueurs de texte :** Trouver le bon compromis pour le paramètre `max_length`. Un paramètre trop grand sature la mémoire du GPU, tandis qu'un paramètre trop court tronque les avis longs, faisant perdre des informations cruciales situées en fin de texte.

---

## 💻 5. Structure du Projet et Utilisation

### Fichiers du dépôt
* `train_bert.py` : Script de préparation des données et d'entraînement du modèle.
* `demo.py` : Script de lancement de l'interface utilisateur web interactive.
* `README.md` : Documentation du projet.

### Installation des dépendances
```bash
pip install torch transformers gradio text-unidecode pandas
```

### Exécution du projet
1. **Entraîner le modèle :**
   ```bash
   python train_bert.py
   ```
2. **Lancer l'interface web (Gradio) :**
   ```bash
   python demo.py
   ```
   Ouvrez ensuite l'adresse locale `http://127.0.0.1:7860` affichée dans votre terminal pour tester vos propres phrases.
