# Comparaison complémentaire de trois architectures — 2 décembre 2026

Cette comparaison a été réalisée **après le développement, le déploiement et
l'évaluation finale initiale**, à la suite d'une précision des exigences du cours.
Elle ne constitue pas une sélection antérieure du modèle déployé. Aucun résultat
historique ni checkpoint de l'application n'est remplacé.

## Protocole commun

Les trois architectures sont MobileNetV3 Small, ResNet18 et ShuffleNetV2 ×1,0.
Chacune est initialisée avec ses poids officiels ImageNet IMAGENET1K_V1. Les
transformations officielles des poids ResNet18 et ShuffleNetV2 sont compatibles
avec le prétraitement existant : RGB, orientation EXIF, petit côté 256, recadrage
central 224 × 224 et moyennes/écarts-types ImageNet.

Les mêmes CSV et étiquettes sont utilisés : **2 944 images d'entraînement** et
**736 de validation**. Les empreintes des partitions sont contrôlées. Aucune
correction humaine externe n'est ajoutée. **Le test n'est ni chargé ni évalué.**
Le contrôle d'intégrité du gel lit uniquement l'empreinte du CSV de test.

L'extracteur et ses statistiques BatchNorm sont gelés. Les caractéristiques sont
calculées une fois pour le recadrage central et sa copie retournée horizontalement
(5 888 vues d'apprentissage), puis gardées en mémoire. La validation utilise une
seule vue centrale par image. La tête apprend pendant **10 époques**, avec Adam,
un taux de 0,001, des lots de 64 et une graine de 42. Le calcul s'effectue sur CPU,
quatre threads ; les expériences sont exécutées successivement. Le checkpoint
est sélectionné par perte de validation minimale.

ResNet18 et ShuffleNetV2 reçoivent une couche linéaire à deux sorties après
agrégation spatiale. MobileNet conserve son bloc classificateur adapté à deux
sorties. Les têtes et leurs nombres de paramètres diffèrent : la comparaison porte
sur ces architectures adaptées, pas sur un effet causal isolé des convolutions.

## Résultats réels — validation uniquement

| Architecture | Exactitude | F1 macro | Époque retenue | Temps apprentissage + validation (s) | Checkpoint (Mio) |
| --- | --- | --- | --- | --- | --- |
| MobileNetV3 Small | 99,05 % | 98,91 % | 5 | 292.9 | 5.92 |
| ResNet18 | 98,91 % | 98,75 % | 10 | 211.4 | 42.72 |
| ShuffleNetV2 ×1,0 | 97,69 % | 97,31 % | 10 | 201.8 | 4.96 |

MobileNet classe correctement **729 images sur 736**, ResNet18 **728** et
ShuffleNetV2 **719**. L'avantage d'exactitude de MobileNet sur ResNet18 ne
représente donc qu'une image. ResNet18 minimise davantage l'entropie croisée
(0,02257 contre 0,02998), alors que MobileNet présente le meilleur F1 macro.
MobileNet est moins volumineux que ResNet18, mais son entraînement mesuré est
plus long dans ce protocole : il n'est pas le plus rapide sur toutes les mesures.

Le temps inclut l'extraction des caractéristiques et l'apprentissage des têtes,
mais exclut le téléchargement initial des poids et la production des figures.
Il dépend de la machine et ne mesure pas la latence dans Streamlit. Le fichier
mesuré est un checkpoint PyTorch complet, pas un format optimisé pour mobile.

Le MobileNet de ce tableau est **une nouvelle référence expérimentale**. Il ne
remplace pas le MobileNet actif refined_feedback_v1. Ce dernier avait un protocole
différent : recadrages aléatoires, trois époques initiales puis trois de poursuite,
un exemple externe et une sélection déjà réalisée. Ses 99,05 % de validation et
98,42 % de test ne doivent pas être mélangés aux résultats du protocole commun.

## Interprétation et limites

Les chiffres décrivent les checkpoints retenus dans cette expérience. Une seule
graine et un budget limité ne permettent pas d'affirmer la supériorité statistique
d'une architecture ni l'optimalité des réglages. Aucune recherche spécifique des
hyperparamètres par architecture n'a été effectuée. Une petite différence peut
correspondre à quelques images ; les prédictions individuelles sont conservées.

La conservation de MobileNetV3 Small dans l'application est un choix de stabilité
et de périmètre : son intégration et son évaluation finale sont déjà établies.
Ce maintien ne signifie pas qu'il gagne nécessairement chaque métrique de cette
comparaison. Le test ayant déjà été consulté avant l'étude complémentaire, il
n'est pas réutilisé pour choisir ou promouvoir un nouveau modèle.

## Reproduction et fichiers

```bash
python scripts/train_resnet18.py
python scripts/train_shufflenet.py
python scripts/train_comparison.py --architecture mobilenet_v3_small
python scripts/compare_architectures.py
python -m unittest discover -s tests -q
```

Les données doivent être installées et le gel initial présent. Le premier appel
peut télécharger les poids officiels. Chaque commande refuse d'écraser une
expérience existante. Les checkpoints sont dans models/comparison_*/best_model.pt.
Les configurations, historiques, courbes, prédictions et métriques sont dans
results/comparisons/architectures_2026_12_02/. Le tableau CSV et son JSON agrégé
incluent les contrôles de protocole, de couverture et d'intégrité.

## Sources

- [ResNet18, documentation officielle Torchvision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).
- [ShuffleNetV2 ×1,0, documentation officielle Torchvision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.shufflenet_v2_x1_0.html).
- Sources expérimentales : comparison.json et summaries de chaque architecture,
  obtenus localement le 2 décembre 2026. Les performances ne sont pas tirées des
  scores ImageNet des documentations.

Vérification finale : **57 tests réussis** ; intégrité du modèle actif et du gel contrôlée.
