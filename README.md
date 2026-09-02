# CIFAR-10-Bildklassifikation mit ResNet50

![Tests](https://github.com/MatthiasDiekmann85/cifar10-transfer-learning/actions/workflows/tests.yml/badge.svg)

Dieses Computer-Vision-Projekt klassifiziert 32×32-RGB-Bilder des CIFAR-10-Datensatzes in zehn Objektklassen. Im Mittelpunkt stehen ein nachvollziehbarer Transfer-Learning-Workflow, der direkte Vergleich von eingefrorener Feature-Basis und Fine-Tuning sowie eine klassenbezogene Fehleranalyse.

Das Projekt entstand als eigenständige Projektarbeit im Rahmen einer Data-Science-Fortbildung. Der Portfolioumfang enthält die vollständige finale Projektarbeit, ihre fachlichen Notebook-Ausgaben sowie ausgewählte Ergebnis- und Analyseplots; Kursnotebooks, Übungen, Bewertungsfeedback und interne Arbeitsunterlagen sind nicht Teil dieses Repositorys.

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

Dieses Repository enthält keine CIFAR-10-Datensatzarchive und keine Dataset-Pickles. Die im finalen Notebook gespeicherten Beispielgrids und die ausgewählten Fehlklassifikationsplots bleiben als fachliche Bestandteile der EDA und Fehleranalyse erhalten; sie bilden nur eine kleine visualisierte Auswahl und keinen Ersatz oder zeilenweisen Export des Datensatzes. Die offizielle CIFAR-Seite bittet um Zitation des technischen Reports, weist aber keine separate Weitergabelizenz aus. Download, Schema und Zitationshinweis sind in [data/README.md](data/README.md) dokumentiert.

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
├── requirements.txt
├── .gitignore
└── .gitattributes
```

## Installation und Ausführung

Die Referenzausführung nutzte Python 3.12.12 und TensorFlow 2.19.0. Die Kernabhängigkeiten lassen sich lokal installieren:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Für die vollständige erneute Ausführung wird Google Colab mit GPU empfohlen. Das Notebook nutzt Colab-Dateidialoge und den dortigen Arbeitsordner `/content`; bei einem Lauf von oben lädt Keras CIFAR-10 automatisch. Gespeicherte Modellgewichte sind wegen ihrer Größe nicht Teil des Repositorys. Das Notebook wurde für die Veröffentlichung nicht neu ausgeführt.

## Grenzen und nächste Schritte

- Der dokumentierte Lauf verwendet nur 10.000 von 50.000 Trainingsbildern und genau einen Seed.
- ResNet50 ist für deutlich größere Bilder vortrainiert; die Übertragung auf 32×32-Bilder verliert feine Merkmale.
- Die Wahl zwischen Phase 1 und Phase 2 erfolgt anhand der Testmetriken. Damit ist das Ergebnis kein strikt einmaliger, postselektiver Testschätzer; künftige Läufe sollten die Phasen auf Validierungsdaten wählen und das Testset erst danach genau einmal auswerten.
- Weder Modellgewichte noch ein produktiver Inferenzdienst sind enthalten.
- Sinnvolle nächste Experimente sind das vollständige Trainingsset, CIFAR-spezifischere Architekturen, systematische Unfreeze-Strategien, wiederholte Läufe und Kalibrierungsanalysen.

## Veröffentlichungskopie

Die Portfolio-Kopie bewahrt alle 229 Zellquellen, sämtliche 68 Codequellen, deren Ausführungszähler und alle fachlichen Notebook-Ausgaben des finalen Originals. Dazu gehören ausdrücklich Beispielgrids, Pairwise-Klassenvergleiche und visualisierte Fehlklassifikationen. Entfernt wurden ausschließlich persönliche Google-Colab-Laufzeitmetadaten (`executionInfo.user`); Analyse, Code und Ergebnisse blieben unverändert. Der Codequellen- und der Output-Hash entsprechen dem finalen Originalnotebook.
