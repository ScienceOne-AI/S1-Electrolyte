# Third-party baselines

The paper evaluates F-GCN, MolSets, SMI-TED-FT, GeoMix, and Bamboo on the same five-property task. `upstream/` contains source-only snapshots, while `adapters/` contains the five-property task adaptations developed for this work. Adapters consume `data/splits/formula_split_seed42.json`; they do not create a record-level random split.

Upstream pretrained weights, datasets, and source archives are not redistributed here. Obtain them from the respective official repositories and follow their licenses. Record the exact revision and asset checksums before publishing a reproduced result.

| Baseline | Local implementation | External asset requirement |
|---|---|---|
| F-GCN | `adapters/fgcn.py` | optional upstream molecular checkpoint |
| MolSets | `adapters/molsets.py` | optional upstream encoder checkpoint |
| SMI-TED-FT | `adapters/smi_ted_5ft.py` | official SMI-TED checkpoint |
| GeoMix | `adapters/geomix.py` | upstream 3D component structures |
| Bamboo | `adapters/bamboo.py` | official Bamboo embeddings/checkpoints |

GeoMix and Bamboo share the executable five-property training entry point `python -m baselines.adapters.train_geomix_bamboo`. F-GCN, MolSets, and SMI-TED-FT use their correspondingly named adapter modules.

The exact snapshot inventory, source references, license status, and content-tree checksums are recorded in `THIRD_PARTY_MANIFEST.json`. F-GCN and SMI-TED require license verification before public redistribution because no license file was present in the supplied snapshots.

All neural baselines use a maximum of 600 epochs and patience 50. Their original internal optimization details are retained where required by the reproduced architecture; split membership and final metrics remain shared with TIDE.
