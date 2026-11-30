# Data

## ASSIST 6:4

Both backbones read the bundled train/test responses from [data/ASSIST](../../data/ASSIST) by default. Its `graph/` directory also contains the exercise–concept mapping and both concept-relation files used by RCD.

The student–exercise graph uses only the training responses. RCD's fixed concept map was derived from consecutive correct responses in the full corrected, collapsed Skill Builder 2009–2010 CSV. [ASSISTments data release](https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010)

### Optional reconstruction

To regenerate the concept map from the raw CSV, preserve its original row order and run from the repository root.

```sh
python ascd/data/prepare_assist.py /path/to/skill_builder_data_corrected_collapsed.csv
```

The script verifies both generated files against the archived hashes and writes a copy of the split to `ascd/data/ASSIST/64/`. To use that copy, pass `--data-dir ascd/data/ASSIST/64` to `train` or `eval`.

## Other processed splits

Place a processed split in `ascd/data/<dataset directory>/<split>/`, or point `--data-dir` directly at it. Split names `55`, `64`, `73` and `82` denote per-student train/test ratios of 5:5, 6:4, 7:3 and 8:2. Both commands use the same directory.

| CLI dataset | Dataset directory | Raw data source |
| --- | --- | --- |
| `assist` | `ASSIST` | [ASSISTments Skill Builder](https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010) |
| `junyi` | `junyi` | [Junyi Academy on DataShop](https://pslcdatashop.web.cmu.edu/DatasetInfo?datasetId=1198) |
| `ednet` | `EdNet` | [EdNet-KT1](https://github.com/riiid/ednet) |
| `nips` | `NIPS` | [NeurIPS 2020 Education Challenge, Tasks 3 and 4](https://www.eedischool.com/projects/neurips-education-challenge) |

The bundled fixed split is ASSIST 6:4. Supply the corresponding processed files for other settings. The available archived configurations for EdNet and NIPS cover LightGCN. To use RCD on either dataset, supply the three relation files below in the same ID space. The release uses the embedding dimension as its RCD degree cap for these two datasets.

| Input | Format |
| --- | --- |
| `train_set.json` | A JSON array with one object per training response, as shown below. Repeated interactions are retained. |
| `test_set.json` | A JSON array grouped by student, with the response objects under `logs`. |
| `graph/k_from_e.txt` | RCD input, one zero-based exercise ID and concept ID per line. |
| `graph/K_Directed.txt` | RCD input, one zero-based source and destination concept ID per line. |
| `graph/K_Undirected.txt` | RCD input, one pair per reciprocal concept relation in the original file ordering. The archived graph builder consumes this list in reverse column order. |

All graph edge files are whitespace-delimited. In the response JSON, student, exercise and concept IDs are **one-based**. Each response needs at least one knowledge concept and a binary score. Vocabulary capacities, including unused IDs in the original mappings, are stored in the [dataset configuration](../configs/datasets.json).

**Training record**

```json
{"user_id": 1, "exer_id": 7, "knowledge_code": [2, 5], "score": 1}
```

**Test group**

```json
{"user_id": 1, "logs": [{"exer_id": 12, "knowledge_code": [2], "score": 0}]}
```
