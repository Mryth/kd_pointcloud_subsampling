# Questions probables du jury, avec les réponses

Les chiffres viennent de `results_*.json`. Le détail est dans `assets/results_table.md`.

## Sur la conclusion

**« Alors, la distillation marche ou pas ? »**
Oui, un peu, et seulement dans un cas précis. Avec un teacher PointNet, elle n'apporte rien :
`kd_robust − aug` ≈ 0 à toutes les densités. Avec un teacher CNN 3D qui voit le volume, et la
recette améliorée, elle ajoute +0.011 d'AUC à 1024 points (non significatif) et +0.024 à
16 points (5/5 seeds, IC patients au-dessus de 0). La chute de 1024 à 16 points passe de 0.117
à 0.104 (p = 0.02). Les gros effets viennent des données, pas du teacher.

**« Pourquoi vos chiffres cross-modaux ont-ils changé entre deux runs ? »**
Le GPU n'est pas déterministe, et 310 nodules de test, c'est peu. Sur trois runs de la même
recette, le gain à 1024 points va de +0.015 à +0.039. C'est pour cela que nous avons répliqué,
et que nous ne présentons pas +0.04 comme acquis.

**« Pourquoi le teacher PointNet n'apporte-t-il rien ? »**
La distillation ne transmet que ce que le teacher sait de plus que le student. Avec
1158 nodules d'entraînement, un PointNet 15× plus large ne fait pas mieux : même entraîné sur
des nuages sous-échantillonnés, il reste au niveau du student `aug` (0 seed gagnée sur 5 à
64 points).

## Sur la méthode

**« À quoi sert le témoin `aug` ? »**
`kd_robust` change deux choses par rapport à `scratch` : les entrées sous-échantillonnées et
les cibles du teacher. `aug` n'a que la première. La différence `kd_robust − aug` isole donc le
teacher. Sans ce témoin, nous aurions conclu à tort que la KD marche (+0.03 → +0.08 contre
`scratch`).

**« Vos p-values tiennent-elles compte des patients ? »**
Le t-test sur les seeds, non : les 5 seeds sont testées sur les mêmes 310 nodules. C'est pour
cela que `run_checks.py` et `run_improve.py` ajoutent un bootstrap sur les nodules de test
(2000 tirages, stratifié par classe). Les conclusions principales tiennent avec les deux.

**« Avez-vous choisi la recette sur le test ? »**
Non. La recherche de `run_improve.py` n'utilise que la validation ; le test est évalué une seule
fois, à la fin. Pour être transparents : nous avions vu l'effet de la normalisation fixe sur le
test, dans `run_checks.py`, avant cette recherche. La validation le retrouve indépendamment
(0.814 → 0.871).

**« Et la correction pour comparaisons multiples ? »**
Nous n'en avons pas appliqué. Les gros effets sont gagnés sur 5/5 seeds, et leurs IC sur les
patients sont loin de 0 : normalisation fixe, p ≤ 0.008 ; augmentation, p ≤ 0.02. Ils
résisteraient très probablement à une correction. Les petits effets de la KD (p ≈ 0.02–0.05),
non : nous les présentons comme appuyés, pas établis.

**« Pourquoi T = 2, α = 0.5 ? »**
Ils ont été choisis sur la validation (grille de 9 points), avec l'ancienne normalisation. Les
ré-optimiser avec la recette améliorée est une perspective.

## Sur les données et les modèles

**« Pourquoi la normalisation fixe aide-t-elle autant ? »**
MedMNIST découpe chaque nodule, centré, dans un cube de 28 mm à 1 mm par voxel. Le nuage
remplit presque toujours tout le cube, donc l'échelle varie peu (±15 %). En recentrant chaque
nuage sur sa propre moyenne, on perdait la position des points par rapport au centre du cube,
c'est-à-dire par rapport au nodule. Avec la même transformation pour tous, le modèle sait où est
le nodule dans le nuage.

**« Votre teacher à 0.93 fait mieux que les baselines publiées (0.84–0.91). Fuite de
données ? »**
Aucun volume n'est dupliqué entre train, val et test (vérifié par hash), et le teacher est
choisi sur la validation. Nous n'avons pas expliqué cet écart. Deux pistes : les nodules de
malignité 3 (ambigus) sont exclus du jeu, et un découpage par nodule plutôt que par patient
pourrait laisser un même patient dans deux splits, ce que nous n'avons pas pu vérifier.

**« Pourquoi PointNet et pas DGCNN ou PointNet++ ? »**
Pour l'analyse : un seul max-pool global, c'est simple à interpréter quand on retire des
points. Et pour le budget : il fallait entraîner des dizaines de modèles sur un GPU portable.
Un modèle à voisinages locaux est la suite logique.

**« Pourquoi les flips et rotations ont-ils fait baisser le score ? »**
Nous ne l'avons pas étudié. Une hypothèse : l'orientation du cube CT (axial, coronal, sagittal)
porte de l'information, et le student, plus petit que le CNN 3D, ne peut pas se permettre de
l'ignorer.

**« Pourquoi la balanced accuracy tombe-t-elle à 0.5 ? »**
L'AUC mesure le classement des patients ; la balanced accuracy, la décision au seuil 0.5. La
distribution des scores dépend de la densité, probablement parce que le max-pool donne des
valeurs plus faibles quand il y a moins de points (hypothèse, non testée). Un seuil choisi sur la validation pour chaque densité corrige le
problème : 0.52 → 0.73 pour `aug` à 1024 points.

## Sur la reproductibilité

**« Peut-on reproduire vos résultats ? »**
Oui. `prepare_data.py` reconstruit les nuages à l'identique, et chaque `run_*.py` régénère son
JSON et sa figure. Le GPU n'est pas déterministe : les chiffres bougent de l'ordre d'un
écart-type entre runs, d'où les comparaisons appariées dans un même run.
