# Texte court à intégrer au rapport final

## À la fin de la section 3 : protocole complémentaire

À la suite d'une précision des exigences, une comparaison complémentaire de
MobileNetV3 Small, ResNet18 et ShuffleNetV2 est réalisée le 2 décembre 2026,
après le déploiement et l'évaluation initiale. Les trois architectures préentraînées
sur ImageNet utilisent les mêmes 2 944 images d'entraînement et 736 de validation,
sans correction externe. Les extracteurs sont gelés. Leurs caractéristiques sont
calculées sur un recadrage central et son miroir horizontal, puis les classificateurs
apprennent pendant dix époques (Adam, taux 0,001, lots de 64, graine 42).
La sélection minimise la perte de validation. Le test n'est pas réutilisé.

## Dans les résultats : comparaison complémentaire sur validation

| Architecture | Exactitude | F1 macro | Époque | Temps (s) | Taille (Mio) |
| --- | --- | --- | --- | --- | --- |
| MobileNetV3 Small | 99,05 % | 98,91 % | 5 | 292.9 | 5.92 |
| ResNet18 | 98,91 % | 98,75 % | 10 | 211.4 | 42.72 |
| ShuffleNetV2 ×1,0 | 97,69 % | 97,31 % | 10 | 201.8 | 4.96 |

MobileNet classe correctement 729 images sur 736, ResNet18 728 et ShuffleNetV2 719. L’écart entre les deux premiers est donc limité à une image. ResNet18 obtient la perte la plus faible, tandis que MobileNet a le meilleur F1 macro.

Le temps inclut l'extraction et l'apprentissage, hors téléchargement des poids.
Le MobileNet de ce tableau est une nouvelle référence entraînée avec le protocole
commun : ses résultats ne doivent pas être confondus avec ceux du modèle déployé.
Les différences de têtes, une seule graine et l'absence de réglages propres à
chaque architecture limitent les conclusions. L'application conserve son modèle
initial pour préserver l'intégration et l'évaluation déjà réalisées, sans prétendre
que ce choix résulte chronologiquement de cette nouvelle comparaison.

Pour rester sous dix pages, remplacer une partie de l'analyse répétée et du
récit d'exécution par ce tableau ; ne pas l'ajouter automatiquement au PDF actuel.
Ajouter les deux documentations Torchvision aux références si ces architectures
sont décrites dans le rapport. Le PDF utilisateur Rapport.pdf n'est pas modifié
par ce document d'insertion.
