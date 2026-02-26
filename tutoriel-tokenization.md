# Guide pratique de la tokenization en NLP

[Les sections précédentes restent identiques jusqu'à "Pour aller plus loin"]

## Tokenization avec spaCy

### Installation et configuration

```python
# Installation de spaCy et du modèle français
# pip install spacy
# python -m spacy download fr_core_news_sm

import spacy

# Chargement du modèle français
nlp = spacy.load('fr_core_news_sm')
```

## Tokenization simple

```python
# Création d'un objet Doc
texte = "spaCy est une excellente bibliothèque pour le NLP!"
doc = nlp(texte)

# Extraction des tokens
tokens = [token.text for token in doc]
print(tokens)
# Résultat: ['spaCy', 'est', 'une', 'excellente', 'bibliothèque', 'pour', 'le', 'NLP', '!']

# Informations détaillées sur chaque token
for token in doc:
    print(f"""
    Token: {token.text}
    Lemme: {token.lemma_}
    POS: {token.pos_}
    Est-ce un stop word?: {token.is_stop}
    """)
```

### Fonctionnalités avancées de spaCy

#### 1. Gestion des entités nommées pendant la tokenization

```python
texte = "Apple a lancé son nouveau produit à Paris."
doc = nlp(texte)

# Tokens avec entités nommées
for token in doc:
    if token.ent_type_:
        print(f"Token: {token.text}, Entité: {token.ent_type_}")
```

#### 2. Analyse des dépendances

```python
texte = "Le chat mange une souris."
doc = nlp(texte)

# Affichage des relations de dépendance
for token in doc:
    print(f"""
    Token: {token.text}
    Dépendance: {token.dep_}
    Parent: {token.head.text}
    """)
```

#### 3. Tokenization personnalisée avec spaCy

```python
from spacy.symbols import ORTH

# Ajout de règles personnalisées
special_case = [{ORTH: "str.strip()"}]
nlp.tokenizer.add_special_case("str.strip()", special_case)

# Utilisation
texte = "La méthode str.strip() retire les espaces."
doc = nlp(texte)
print([token.text for token in doc])
```

### Pipeline complet avec spaCy

```python
def analyser_texte_spacy(texte):
    # Traitement du texte
    doc = nlp(texte)

    # Extraction des informations
    analyse = {
        # Tokens de base
        'tokens': [token.text for token in doc],

        # Tokens sans stop words
        'tokens_significatifs': [token.text for token in doc 
                               if not token.is_stop and not token.is_punct],

        # Lemmes
        'lemmes': [token.lemma_ for token in doc],

        # Entités nommées
        'entites': [(ent.text, ent.label_) for ent in doc.ents],

        # Statistiques
        'stats': {
            'nb_tokens': len(doc),
            'nb_phrases': len(list(doc.sents)),
            'nb_entites': len(doc.ents)
        }
    }

    return analyse

# Exemple d'utilisation
texte = """
SpaCy est une bibliothèque Python développée par Explosion AI.
Elle est très efficace pour le traitement du langage naturel.
"""

resultats = analyser_texte_spacy(texte)
```

### Avantages de spaCy pour la tokenization

1. **Performance**
   
   - Implémentation en Cython pour une exécution rapide
   - Efficace sur de grands volumes de texte

2. **Richesse des informations**
   
   - Part-of-speech tagging intégré
   - Analyse des dépendances
   - Reconnaissance d'entités nommées
   - Lemmatisation

3. **Flexibilité**
   
   - Possibilité d'ajouter des règles personnalisées
   - Pipeline modulaire et extensible
   - Support multilingue

4. **Bonnes pratiques avec spaCy**
   
   ```python
   # 1. Réutilisation de l'objet nlp
   nlp = spacy.load('fr_core_news_sm')
   
   # 2. Traitement par lots pour les grands volumes
   textes = ["Premier texte.", "Deuxième texte.", "Troisième texte."]
   docs = list(nlp.pipe(textes))
   
   # 3. Désactivation des composants non nécessaires
   nlp_light = spacy.load('fr_core_news_sm', 
                         disable=['parser', 'ner'])
   ```

## Pour aller plus loin

- Explorez les différents modèles de langue disponibles dans spaCy
- Créez des composants personnalisés pour le pipeline
- Combinez spaCy avec d'autres bibliothèques NLP
- Utilisez spaCy pour des tâches spécifiques (classification, extraction d'informations, etc.)
