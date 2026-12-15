# Que gagne-t-on à standardiser les mesures ?

Le meilleur modèle de cette expérience, un SVM à noyau radial, classe correctement **111 observations sur 114**. Les trois erreurs concernent toutes la classe maligne. Pour comprendre le résultat, il faut distinguer les choix effectués en validation et les performances sur les observations réservées.

## Données et méthode

Le jeu [Wisconsin Diagnostic](https://doi.org/10.24432/C5DW2B) contient 357 observations bénignes et 212 malignes. Chacune décrit dix caractéristiques numériques par leur moyenne, leur erreur standard et une valeur dite « worst ». La classe maligne est recodée en 1 pour calculer le rappel et la précision. Aucun doublon exact ni aucune valeur manquante n’a été détecté.

La séparation stratifiée avec la graine 42 donne 455 lignes d’apprentissage et 114 de test. Dans la première partition, la surface moyenne varie de 143,5 à 2 501 et le lissage moyen de 0,053 à 0,163. Une différence de surface peut ainsi dominer une distance brute. Le rayon et le périmètre apportent aussi des informations très proches. Nous conservons les 30 mesures afin d’isoler l’effet de la standardisation. Les valeurs atypiques sont conservées, car leur amplitude seule ne démontre aucune erreur de mesure.

![Distributions des trois mesures par classe](../results/figures/distributions.png)

## Comparaison sur les mêmes cinq plis stratifiés

Chaque standardisation utilise exclusivement les statistiques des lignes d’apprentissage du pli. Les arbres travaillent directement sur les valeurs initiales. Le F1, moyenne harmonique de la précision et du rappel pour la classe maligne, détermine le classement. Prédire systématiquement la classe majoritaire donne environ 63 % d’exactitude mais ne retrouve aucun cas malin.

| Meilleure configuration de chaque famille | F1 moyen | Rappel moyen |
|---|---:|---:|
| SVM radial, C = 10 | 0,967 | 0,965 |
| Régression logistique, alpha = 1 | 0,964 | 0,953 |
| KNN, 3 voisins | 0,963 | 0,935 |
| Forêt de 150 arbres, profondeur 5 | 0,949 | 0,935 |
| Arbre sans limite de profondeur | 0,896 | 0,894 |
| Classe majoritaire | 0,000 | 0,000 |

**Effet du prétraitement.** À cinq voisins, le F1 du KNN passe de 0,909 à 0,951 après centrage et réduction, soit un gain de 4,2 points. Passer ensuite à trois voisins ajoute 1,2 point.

**Effet du réglage.** Pour le SVM standardisé, passer de C = 1 à C = 10 fait progresser le F1 de 0,961 à 0,967. L’écart de 0,003 avec la régression logistique est faible face à l’écart type de 0,011 du SVM entre plis. Ce classement ne suffit pas à établir une supériorité générale.

## Test final et limites

![Matrice de confusion et courbe ROC du SVM](../results/figures/evaluation.png)

Les 72 observations bénignes sont correctement reconnues. Parmi les 42 malignes, le SVM en retrouve 39. Le rappel atteint **92,86 %**, la précision **100 %**, le F1 **96,30 %**, l’exactitude **97,37 %** et l’aire sous la courbe ROC **0,993**.

Les observations 99, 73 et 205 sont les faux négatifs. Leurs marges respectives sont −0,113, −1,299 et −0,371. La première est proche de la frontière de décision. Ces scores ne sont pas des probabilités. La précision parfaite sur cet échantillon ne garantit donc pas la détection de chaque cas malin.

Une prochaine expérience pourrait fixer un objectif de rappel sur les prédictions hors pli, mesurer le coût en faux positifs puis évaluer le seuil choisi sur une cohorte indépendante. Ce jeu unique et ce test de taille limitée ne permettent aucune conclusion clinique.
