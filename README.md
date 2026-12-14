# CIFAR-10-Bildklassifikation mit ResNet50

![Tests](https://github.com/MatthiasDiekmann85/cifar10-transfer-learning/actions/workflows/tests.yml/badge.svg)

Dieses Computer-Vision-Projekt klassifiziert 32×32-RGB-Bilder des CIFAR-10-Datensatzes in zehn Objektklassen. Im Mittelpunkt stehen ein nachvollziehbarer Transfer-Learning-Workflow, der direkte Vergleich von eingefrorener Feature-Basis und Fine-Tuning sowie eine klassenbezogene Fehleranalyse.

## Ergebnis

Das ausgewählte Modell verwendet eine mit ImageNet-Gewichten vortrainierte ResNet50-Basis und einen regulierten Klassifikationskopf. Das reine Head-Training mit eingefrorener Basis war im gespeicherten Lauf besser als das anschließende Fine-Tuning der letzten 100 ResNet-Layer.

| Testmetrik | Phase 1: Basis eingefroren | Phase 2: letzte 100 Layer trainierbar |
| --- | ---: | ---: |
| Accuracy | **0,6118** | 0,5693 |
| Loss | **1,1455** | 1,2603 |
| Accuracy-Differenz zu Phase 1 | – | −0,0425 |

Für das ausgewählte Phase-1-Modell ergeben sich bei 10.000 Testbildern 6.118 korrekte und 3.882 falsche Klassifikationen. Der Macro-F1 beträgt 0,607. `ship` ist mit F1 = 0,701 die stärkste, `cat` mit F1 = 0,453 die schwächste Klasse. Häufige Verwechslungen wie `cat → dog`, `dog → cat` und `deer → frog` zeigen den fachlichen Trade-off: Das Modell erkennt mehrere visuell markante Klassen ordentlich, bleibt bei ähnlichen, stark heruntergerechneten Objektformen aber fehleranfällig.

![Confusion Matrix des ausgewählten Phase-1-Modells](results/confusion_matrix_test.png)

Die vollständigen aggregierten Kennzahlen stehen in [metrics.json](results/metrics.json), im [Classification Report](results/classification_report.csv) und im [Modellvergleich](results/model_comparison.csv). Die visuelle Fehleranalyse wird durch den [Klassenpaarvergleich](results/eda_pairwise_comparisons_v1.png) sowie Beispiele für [deer → frog](results/misclf_deer_to_frog_v1.png), [bird → frog](results/misclf_bird_to_frog_v1.png) und [cat → frog](results/misclf_cat_to_frog_v1.png) nachvollziehbar.

## Methodik

1. CIFAR-10 über `tf.keras.datasets.cifar10.load_data()` laden und Shapes, Datentypen sowie Klassenbelegung prüfen.
2. Das Training für den dokumentierten Lauf auf die ersten 10.000 der verfügbaren 50.000 Trainingsbilder begrenzen; das offizielle Testset mit 10.000 Bildern unverändert lassen.
3. Pixel als `float32` verarbeiten, ResNet50-Preprocessing anwenden und mit horizontalem Spiegeln, leichter Translation, Rotation und Zoom augmentieren.
4. ResNet50 ohne ImageNet-Klassifikationskopf verwenden und einen Head aus Global Average Pooling, Dense-Layern mit 128 und 64 Einheiten, Dropout 0,3/0,2 und zehn Softmax-Ausgängen aufbauen.
5. Phase 1 zehn Epochen mit eingefrorener Basis, Adam (`lr=1e-3`), Batchgröße 64 und 20 % Validierungsanteil trainieren.
6. Für Phase 2 die letzten 100 Basis-Layer freigeben und weitere zehn Epochen mit Adam (`lr=1e-5`) trainieren.
7. Beide Modellstände auf demselben vollständigen Testset vergleichen und das bessere Phase-1-Modell per Classification Report, Confusion Matrix und visualisierten Fehlklassifikationen analysieren.

## Modellwahl

Phase 1 bleibt das Hauptmodell, weil sie auf dem unveränderten offiziellen Testset sowohl die höhere Accuracy als auch den niedrigeren Loss erreicht. Das Fine-Tuning verschlechtert die Accuracy um 4,25 Prozentpunkte. Mehr trainierbare Parameter sind hier also kein automatischer Gewinn; bei nur 8.000 effektiven Trainingsbildern nach dem Validation Split überwiegt vermutlich das Risiko einer ungünstigen Anpassung der vortrainierten Merkmale.

## Datenquelle

Verwendet wurde [CIFAR-10 von Alex Krizhevsky, Vinod Nair und Geoffrey Hinton](https://www.cs.toronto.edu/~kriz/cifar.html). Die [TensorFlow-API](https://www.tensorflow.org/api_docs/python/tf/keras/datasets/cifar10/load_data) liefert 50.000 Trainings- und 10.000 Testbilder samt Labels.

Dieses Repository enthält keine CIFAR-10-Datensatzarchive und keine Dataset-Pickles. Die Beispielgrids und Fehlklassifikationsplots im Notebook sind Bestandteil der EDA und Fehleranalyse. Die offizielle CIFAR-Seite bittet um Zitation des technischen Reports, weist aber keine separate Weitergabelizenz aus. Download, Schema und Zitationshinweis sind in [data/README.md](data/README.md) dokumentiert.

Die Veröffentlichung des eigenen Analyse- und Modellcodes ist damit klar von einer Weitergabe der CIFAR-10-Rohbilder getrennt.

## Projektstruktur

```text
.
├── .github/
│   └── workflows/
│       └── tests.yml
├── LICENSE
├── notebooks/
│   └── cifar10_resnet50_classification.ipynb
├── data/
│   └── README.md
├── results/
│   ├── metrics.json
│   ├── classification_report.csv
│   ├── model_comparison.csv
│   ├── top_confusions.csv
│   ├── confusion_matrix_test.png
│   ├── eda_pairwise_comparisons_v1.png
│   ├── misclf_deer_to_frog_v1.png
│   ├── misclf_bird_to_frog_v1.png
│   ├── misclf_cat_to_frog_v1.png
│   ├── training_history_phase1.json
│   ├── training_history_phase2.json
│   ├── preprocessing_config.json
│   └── model_summary.txt
├── tests/
│   └── test_repository_contract.py
├── .python-version
├── pyproject.toml
├── uv.lock
├── .gitignore
└── .gitattributes
```

## Installation und Ausführung

In einer frischen PowerShell im Projektordner wählt dieser Befehl für die Dauer der Sitzung das eigene Interpreterverzeichnis. uv verwendet es für alle folgenden Projektbefehle.

```powershell
$env:UV_PYTHON_INSTALL_DIR = Join-Path (uv python dir) "ds-computervision-projekt"
```

Zur Ersteinrichtung den Interpreter bereitstellen, die Projektumgebung synchronisieren, die gespeicherten Ergebnisse prüfen und den Kernel für Jupyter oder VS Code registrieren.

```powershell
uv python install 3.12.12 --no-bin --no-registry
uv sync --locked
uv run --locked python -B -m unittest discover -s tests -v
uv run --locked python -m ipykernel install --user --name ds-computervision-projekt --display-name "DS_ComputerVision_Projekt (Python 3.12.12)"
```

| Komponente | Version | Herkunft |
| --- | --- | --- |
| Python | 3.12.12 | belegt, Versionsausgabe im Notebook |
| TensorFlow | 2.19.0 | belegt, Versionsausgabe im Notebook |
| NumPy | 2.0.2 | Näherung |
| pandas | 2.2.2 | Näherung |
| Matplotlib | 3.10.0 | Näherung |
| scikit-learn | 1.6.1 | Näherung |
| ipykernel (Entwicklung) | 6.17.1 | Näherung |
| nbclient (Entwicklung) | 0.10.4 | Näherung |

Die Näherungen stammen aus der [Paketliste der Colab-Laufzeit 2026.01](https://github.com/googlecolab/backend-info/blob/bd8aaa4580401a7fbf96a52fab5a7acf96f50b73/pip-freeze.txt), deren Python- und TensorFlow-Versionen dem dokumentierten Lauf entsprechen.

Für einen erneuten Lauf eine Kopie des Notebooks verwenden. Die erste Codezelle importiert `google.colab.files`. Weitere Zellen lesen und schreiben unter `/content`. Der vollständige Ablauf setzt Google Colab voraus. Keras lädt CIFAR-10 beim ersten Datenzugriff herunter. Gespeicherte Modellgewichte sind wegen ihrer Größe nicht Teil des Repositorys.

## Grenzen und nächste Schritte

- Der dokumentierte Lauf verwendet nur 10.000 von 50.000 Trainingsbildern und genau einen Seed.
- ResNet50 ist für deutlich größere Bilder vortrainiert; die Übertragung auf 32×32-Bilder verliert feine Merkmale.
- Die Wahl zwischen Phase 1 und Phase 2 erfolgte anhand der Testmetriken; das berichtete Testergebnis ist daher leicht optimistisch. Künftig sollte die Auswahl auf Validierungsdaten erfolgen und das Testset nur einmal ausgewertet werden.
- Sinnvolle nächste Experimente sind das vollständige Trainingsset, CIFAR-spezifischere Architekturen, systematische Unfreeze-Strategien, wiederholte Läufe und Kalibrierungsanalysen.
