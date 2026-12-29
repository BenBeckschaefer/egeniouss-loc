# Daten

Den Datensatz von Zenodo herunterladen: https://zenodo.org/records/17644019
und hier entpacken, sodass folgende Struktur entsteht:

```
data/
├── lod2/
├── mesh/
├── metadata/
│   └── camera_parameters.txt
└── query_images/
    ├── test/
    ├── test_android_poses.csv
    ├── val/
    ├── val_android_poses.csv
    └── val_gt_poses.txt
```

Alles in `data/` außer dieser Datei ist per `.gitignore` von git ausgeschlossen.

Im Archiv heißt der Mesh-Ordner `meshes`, hier wird `mesh` erwartet. Statt zu
kopieren reichen Links, z. B. `ln -s <pfad>/egenioussBench/meshes data/mesh`.
