# TF-IDF : Guide pratique pour la classification de documents

## Introduction

Le TF-IDF est une mesure statistique qui permet d'évaluer l'importance d'un terme dans un document par rapport à une collection de documents (corpus). Elle combine deux composantes :

- TF (Term Frequency) : fréquence d'un terme dans un document
- IDF (Inverse Document Frequency) : inverse de la fréquence du terme dans l'ensemble des documents

## 1. Implémentation avec scikit-learn et spaCy

### Préparation des données

```python
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd

# Chargement du modèle français
nlp = spacy.load('fr_core_news_sm')

# Exemple de corpus
documents = [
    "Le chat noir dort sur le canapé.",
    "Le chien joue avec une balle dans le jardin.",
    "Le chat et le chien mangent leurs croquettes.",
    "La voiture rouge est garée dans le jardin.",
    "Le canapé noir est confortable."
]

# Prétraitement avec spaCy
def pretraiter_texte(texte):
    doc = nlp(texte)
    # Filtrer les stop words et la ponctuation, convertir en minuscules
    tokens = [token.lemma_.lower() for token in doc 
             if not token.is_stop and not token.is_punct]
    return ' '.join(tokens)

# Application du prétraitement
docs_pretraites = [pretraiter_texte(doc) for doc in documents]
```

### Calcul du TF-IDF

```python
# Création et application du vectoriseur TF-IDF
tfidf_vectorizer = TfidfVectorizer(min_df=1, max_df=0.9)
tfidf_matrix = tfidf_vectorizer.fit_transform(docs_pretraites)

# Récupération des noms des features (termes)
features = tfidf_vectorizer.get_feature_names_out()

# Conversion en DataFrame pour une meilleure visualisation
df_tfidf = pd.DataFrame(
    tfidf_matrix.toarray(),
    columns=features
)

print("Matrice TF-IDF :")
print(df_tfidf)
```

## 2. Analyse des résultats TF-IDF

### Visualisation des termes les plus importants

```python
def afficher_termes_importants(doc_index):
    # Trier les termes par score TF-IDF
    scores = list(zip(features, tfidf_matrix.toarray()[doc_index]))
    scores_tries = sorted(scores, key=lambda x: x[1], reverse=True)

    print(f"\nTermes les plus importants du document {doc_index + 1}:")
    for terme, score in scores_tries[:5]:  # Top 5 termes
        if score > 0:
            print(f"- {terme}: {score:.4f}")

# Afficher pour chaque document
for i in range(len(documents)):
    afficher_termes_importants(i)
```

## 3. Classification des documents

### Clustering avec K-means

```python
def classifier_documents(n_clusters=2):
    # Application de K-means
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    clusters = kmeans.fit_predict(tfidf_matrix)

    # Analyse des clusters
    for cluster in range(n_clusters):
        print(f"\nCluster {cluster}:")
        docs_cluster = [documents[i] for i in range(len(documents)) 
                       if clusters[i] == cluster]
        for doc in docs_cluster:
            print(f"- {doc}")

    return clusters, kmeans.cluster_centers_

# Classification des documents
clusters, centres = classifier_documents()
```

### Calcul de similarité entre documents

```python
def calculer_similarites():
    # Calcul de la matrice de similarité cosinus
    sim_matrix = cosine_similarity(tfidf_matrix)

    # Création d'un DataFrame pour une meilleure visualisation
    df_sim = pd.DataFrame(
        sim_matrix,
        index=[f"Doc {i+1}" for i in range(len(documents))],
        columns=[f"Doc {i+1}" for i in range(len(documents))]
    )

    return df_sim

# Affichage des similarités
similarites = calculer_similarites()
print("\nMatrice de similarité entre documents:")
print(similarites)
```

## 4. Application pratique : Système de recommandation

```python
def recommander_documents_similaires(doc_index, n_recommandations=2):
    # Calculer les similarités avec le document de référence
    similarites = cosine_similarity(
        tfidf_matrix[doc_index:doc_index+1], 
        tfidf_matrix
    ).flatten()

    # Trier les indices par similarité décroissante
    indices_tries = similarites.argsort()[::-1]

    print(f"\nRecommandations pour le document: {documents[doc_index]}")

    # Afficher les documents les plus similaires (excluant le document lui-même)
    for i in indices_tries[1:n_recommandations+1]:
        print(f"- Score de similarité {similarites[i]:.4f}: {documents[i]}")

# Exemple d'utilisation
recommander_documents_similaires(0)  # Recommandations pour le premier document
```

## 5. Pipeline complet d'analyse

```python
def analyser_corpus(nouveaux_documents):
    """
    Pipeline complet d'analyse de documents
    """
    # 1. Prétraitement
    docs_pretraites = [pretraiter_texte(doc) for doc in nouveaux_documents]

    # 2. Vectorisation TF-IDF
    tfidf_matrix = tfidf_vectorizer.transform(docs_pretraites)

    # 3. Classification
    clusters = KMeans(n_clusters=2).fit_predict(tfidf_matrix)

    # 4. Analyse des résultats
    resultats = []
    for i, (doc, cluster) in enumerate(zip(nouveaux_documents, clusters)):
        # Trouver les termes les plus importants
        scores = list(zip(features, tfidf_matrix.toarray()[i]))
        top_termes = sorted(scores, key=lambda x: x[1], reverse=True)[:3]

        resultats.append({
            'document': doc,
            'cluster': cluster,
            'termes_importants': [(terme, score) for terme, score in top_termes]
        })

    return resultats

# Exemple d'utilisation du pipeline
nouveaux_docs = [
    "Le chat noir joue dans le jardin.",
    "La voiture rouge démarre dans le garage."
]
resultats_analyse = analyser_corpus(nouveaux_docs)
```

## Bonnes pratiques et considérations

1. **Prétraitement**
   
   - Toujours nettoyer et normaliser les textes
   - Considérer la lemmatisation vs stemming
   - Gérer les stop words et la ponctuation

2. **Paramètres TF-IDF**
   
   - Ajuster `min_df` et `max_df` selon la taille du corpus
   - Considérer la normalisation des vecteurs
   - Évaluer l'utilisation de n-grammes

3. **Classification**
   
   - Choisir le bon nombre de clusters
   - Valider les résultats avec des métriques appropriées
   - Considérer d'autres algorithmes (ex: DBSCAN, Hierarchical Clustering)

## Pour aller plus loin

- Expérimenter avec différents prétraitements
- Tester d'autres algorithmes de classification
- Implémenter une validation croisée
- Ajouter des visualisations (par exemple avec t-SNE ou UMAP)
