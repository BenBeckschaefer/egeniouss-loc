# egeniouss-loc

Eigene Arbeit zur visuellen Lokalisierung auf dem
[egenioussBench](https://github.com/fratopa/egenioussBench)-Datensatz.

## Struktur

```
external/egenioussBench/   offizielles Benchmark-Repo (git submodule, nicht editieren)
data/                      Datensatz von Zenodo (gitignored, siehe data/README.md)
src/egeniouss_loc/         eigener Python-Code (als Paket installiert)
configs/                   Pfade & Experiment-Konfigurationen
scripts/                   ausführbare Skripte (Pipeline, Export, ...)
notebooks/                 Exploration
outputs/                   Vorhersagen, Ergebnisse, Plots (gitignored)
```

## Setup

```bash
git clone --recurse-submodules <dein-remote> egeniouss-loc   # bzw. nach normalem Clone:
git submodule update --init

python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .          # macht `import egeniouss_loc` überall verfügbar
```

## Evaluation (Validation-Split)

`eval.py` nimmt nur `--config`; Pfade zu Vorhersage/GT stehen in der YAML
(`configs/eval_val.yaml`, Kopie der Upstream-Config mit lokalen Pfaden).
Vom Repo-Root aus ausführen:

```bash
python external/egenioussBench/scripts/eval.py --config configs/eval_val.yaml
```

Pose-Format: `IMAGE_NAME qw qx qy qz UTMx UTMy alt`

## Submodule aktualisieren

```bash
git submodule update --remote external/egenioussBench
git add external/egenioussBench && git commit -m "Update egenioussBench"
```
