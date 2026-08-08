# Daten

Dieses Repository enthält bewusst keine CIFAR-10-Rohdaten oder daraus erzeugte Dataset-Pickles.

## Offizielle Quelle

CIFAR-10 wurde von Alex Krizhevsky, Vinod Nair und Geoffrey Hinton erstellt. Die [offizielle CIFAR-Seite](https://www.cs.toronto.edu/~kriz/cifar.html) beschreibt Datensatz, Downloads, Prüfsummen und die gewünschte Zitation. Das Notebook lädt die Daten über [`tf.keras.datasets.cifar10.load_data()`](https://www.tensorflow.org/api_docs/python/tf/keras/datasets/cifar10/load_data).

Die offizielle Seite weist keine separate Weitergabelizenz für die Bilddateien aus. Deshalb werden weder Datensatzarchive noch Dataset-Pickles oder zeilenweise Bildexporte in diesem Portfolio-Repository weiterverteilt. Im finalen Notebook und unter `results/` bleiben lediglich die für die dokumentierte EDA und Fehleranalyse ausgewählten Beispielgrids erhalten; sie sind fachliche Ergebnisplots und kein Datensatzersatz.

## Schema

| Array | Shape | Datentyp | Bedeutung |
| --- | --- | --- | --- |
| `x_train` | `(50000, 32, 32, 3)` | `uint8` | RGB-Trainingsbilder |
| `y_train` | `(50000, 1)` | `uint8` | Klassen-IDs 0 bis 9 |
| `x_test` | `(10000, 32, 32, 3)` | `uint8` | RGB-Testbilder |
| `y_test` | `(10000, 1)` | `uint8` | Klassen-IDs 0 bis 9 |

Die Klassen sind `airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship` und `truck`. Der dokumentierte Lauf nutzt die ersten 10.000 Trainingsbilder, davon 20 % als Validation Split, sowie alle 10.000 offiziellen Testbilder.

## Download

Nach Installation der Abhängigkeiten lädt Keras den Datensatz beim ersten Aufruf automatisch:

```python
from tensorflow.keras.datasets import cifar10

(x_train, y_train), (x_test, y_test) = cifar10.load_data()
```

Das Notebook erzeugt für Colab optional `cifar10_subset_v1.pkl`. Dieses Zwischenartefakt enthält zeilen- beziehungsweise bildgenaue Rohdaten, ist durch `.gitignore` ausgeschlossen und darf nicht committed werden.

## Zitation

Krizhevsky, A. (2009): *Learning Multiple Layers of Features from Tiny Images*. Technical Report, University of Toronto.
