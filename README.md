# Défi 2 – Classification de textes pharmaceutiques

## Contexte
Ce dépôt présente un projet académique de classification automatique de textes dans le cadre d’un défi en analyse pharmaceutique. L’objectif est d’exploiter des commentaires rédigés par des pharmaciens hospitaliers afin de détecter et catégoriser les problèmes liés aux prescriptions médicamenteuses.

## Objectifs
Le projet comporte deux tâches :
1. **Classification binaire** : prédire si une intervention pharmaceutique correspond à une erreur de prescription potentiellement grave.
2. **Classification multiclasse** : prédire la classe principale du problème médicamenteux selon la classification de la Société Française de Pharmacie Clinique (SFPC).

## Données
Les données comprennent :
- le libellé de la molécule prescrite,
- le commentaire du pharmacien,
- la classe de l’intervention pharmaceutique.

## Méthodes
Le projet repose sur des approches de traitement automatique du langage naturel (NLP) appliquées à des textes biomédicaux et pharmaceutiques.  
Parmi les méthodes explorées :
- nettoyage et normalisation du texte,
- tokenisation,
- encodage des séquences textuelles,
- modèle **BiLSTM + Attention**,
- évaluation par **F1-score**, précision, rappel et matrice de confusion.

## Sorties attendues
- prédiction binaire grave / non grave (0/1),
- prédiction de la classe principale SFPC (1 à 11),
- fichier de prédictions sur le jeu de validation.

## Cadre académique
Projet réalisé dans le cadre d’un défi universitaire en science des données appliquée à la pharmacie clinique.

## Auteur
William PALOMBIER
