# egeniouss-loc

Visuelle Lokalisierung von Smartphone-Fotos in einem aus der Luft aufgenommenen
3D-Stadtmodell: Aus einem Foto und einer groben GNSS-Position wird die 6-DoF-Pose
der Kamera geschätzt. Datengrundlage ist
[egenioussBench](https://github.com/fratopa/egenioussBench) (Braunschweig).

## Verfahren

1. **Retrieval:** Rund um die GNSS-Positionen werden Ansichten des Meshes gerendert
   (4-m-Raster, 8 Blickrichtungen). Pro Foto werden die Ansichten im 12-m-Umkreis
   nach [CosPlace](https://github.com/gmberton/CosPlace)-Ähnlichkeit sortiert.
2. **Matching + PnP:** [RoMa](https://github.com/Parskatt/RoMa) matcht das Foto gegen
   die fünf besten Ansichten. Die Matches werden über die gerenderte Tiefe zu
   2D-3D-Paaren, daraus schätzt [PoseLib](https://github.com/PoseLib/PoseLib) die Pose.
3. **Render-and-Compare:** Neues Rendering aus dieser Pose, erneutes Matching und PnP.
   Das Ergebnis wird nur bei genug Inliern und kleinem Sprung übernommen.

Gerendert wird per Raycasting mit Open3D, also ohne OpenGL und auch auf dem Mac.

## Ergebnisse

60 gleichmäßig verteilte der 412 Validation-Bilder, ausgewertet mit dem offiziellen
`eval.py`:

| | 0,5 m / 2° | 2 m / 5° | 5 m / 10° | Median |
|---|---|---|---|---|
| nach Stufe 1 | 0,0 % | 0,0 % | 1,7 % | 6,21 m / 23,4° |
| nach Stufe 2 | **48,3 %** | **95,0 %** | **96,7 %** | **0,50 m** / 0,64° |
| nach Stufe 3 | 31,7 % | 93,3 % | **96,7 %** | 0,64 m / **0,55°** |

Zur Einordnung: Das [Paper](https://arxiv.org/abs/2605.05351) nennt für seine beste
Methode 19,1 / 69,1 / 78,6 % und 0,89 m / 0,56°, aber auf den 42 **Testbildern**.
Die Zahlen sind daher nicht direkt vergleichbar: Die Validation-Bilder sind eine
zusammenhängende Aufnahmefolge mit fast einheitlicher Blickrichtung. Für den
Test-Split ist die Ground Truth nicht öffentlich, ein Test-Ergebnis liegt nicht vor.

### Beobachtungen

- **Stufe 3 verschlechtert die Position.** Die Endposen liegen im Median 0,42 m links
  der Ground Truth. Auch Renderings aus den GT-Posen selbst sind gegenüber den Fotos
  seitlich versetzt (`scripts/check_gt_alignment.py`). Vermutlich folgt die
  Verfeinerung also dem Mesh samt Versatz. Dessen Ursache ist offen; korrigiert wird
  er nicht.
- **Bäume** sind im Mesh massive Körper. Bei etwa 16 % der Validation-Bilder verdecken
  nahe Flächen (< 2,5 m) mehr als die Hälfte der oberen Bildhälfte.
- **Ausfälle:** Bei 2 der 60 Bilder ist die Blickrichtung um mehr als 150° falsch.

## Setup

```bash
git clone --recurse-submodules https://github.com/BenBeckschaefer/egeniouss-loc.git
cd egeniouss-loc
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps romatch==0.1.2   # die Abhängigkeiten ließen sich mit pip nicht auflösen
pip install -e .
```

Daten ablegen wie in [data/README.md](data/README.md) beschrieben. Die Modellgewichte
(ca. 1,8 GB) werden beim ersten Lauf geladen. Meldet Python auf macOS dabei fehlende
Zertifikate, hilft `export SSL_CERT_FILE=$(python -m certifi)`.

## Benutzung

Alles vom Repo-Root aus:

```bash
python -m pytest tests                              # Geometrie, ohne Datensatz
python scripts/check_gt_alignment.py --num 12       # Mesh über Fotos legen
python scripts/run_pipeline.py --split val --num 60
python external/egenioussBench/scripts/eval.py --config configs/eval_val.yaml
python scripts/run_pipeline.py --split test
```

Die Pipeline schreibt nach `outputs/` je eine Posendatei pro Stufe
(`*_pred_stage1.csv`, `*_pred_stage2.csv`, `*_pred.csv`). Abgebrochene Läufe werden
fortgesetzt. Auf einem M1 Pro dauert ein Bild etwa 20–30 s.

`eval.py` wertet nur Bilder aus, die in beiden Dateien stehen. Fehlende Vorhersagen
zählen also nicht als Fehler.

## Struktur

```
src/egeniouss_loc/
  data.py        Kamera, Posen, Bilder, Koordinatenkonventionen
  scene.py       Mesh laden und rendern
  retrieval.py   Stufe 1
  localize.py    Stufe 2 und 3
scripts/         ausführbare Skripte
tests/           Geometrie-Tests
configs/         Pfade und Evaluations-Konfiguration
external/        offizielles Benchmark-Repo (Submodule)
```
