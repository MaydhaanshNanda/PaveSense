# PaveSense — Cross-Country Transfer Learning for Indian Road Damage Detection

**Live Demo:** [pavesense.streamlit.app](https://pavesense.streamlit.app)  
**Research Question:** *How many labelled Indian road images does a Japan-pretrained object detector need to adapt to Indian road damage on RDD2022?*

PaveSense is a controlled computer vision transfer-learning study and deployed web application using **YOLO26 nano (`yolo26n.pt`)** on the **RDD2022** (Road Damage Dataset 2022) India and Japan subsets. It measures cross-domain adaptation across **10 controlled experiments**, enforces **zero-leakage near-duplicate-grouped splits**, evaluates strictly on a locked 1,542-image Indian test set, and serves the winning model live at ~57 ms/image on free CPU hosting.

---

## Key Findings

1. **Zero-shot domain shift is severe:** A detector trained only on 9,456 Japanese road images (`E1_japan`) scores just **0.1059** 3-class mAP@0.5 (**0.0795** 4-class mAP@0.5) on Indian roads — confirming substantial visual shift (dusty shoulders, harsher lighting, patched tarmac, and 58.2% background frames vs. 24.8% in Japan).
2. **500 Indian images recover 61.6% of the full India-only baseline:** Fine-tuning the Japan checkpoint on just **500 labelled Indian images** (`E3_india_500`, <10% of the full 5,394-image Indian training set) jumps to **0.2822 ± 0.0122** 3-class mAP@0.5 across 3 seeds.
3. **7.6× rare-class transfer boost on `D10` (Transverse Crack):** India has only **68** `D10` instances total (44 train / 6 val / 18 test), whereas Japan has **3,979**. Training on India from scratch (`E0_india_full`) collapses on `D10` (**0.0262** AP50), while Japan-to-India transfer (`E5_india_full_s42`) reaches **0.1997** AP50 — a **7.6× improvement**, driving the highest overall **4-class mAP@0.5 (0.3878 vs. 0.3503)** and **mAP@0.5:0.95 (0.1789 vs. 0.1530)**.
4. **Honest trade-off on common classes:** With all 5,394 Indian training images available, training from scratch (`E0_india_full`) slightly edges out transfer learning (`E5_india_full_s42`) on 3-class mAP@0.5 (**0.4583** vs. **0.4505**), while `E5` still leads on stricter 3-class localization (**mAP@0.5:0.95: 0.2039 vs. 0.2017**) and `D20` AP50 (**0.6712 vs. 0.6484**).

---

## Transfer-Learning Curve

![PaveSense Transfer Learning Curve: Japan to India](outputs/figures/learning_curve.png)

---

## Locked India Test-Set Results (1,542 Images, 1,141 Boxes)

Because `D10` has only **18** test instances in India, results are reported on both the **3-class primary metric** (`D00`, `D20`, `D40`) and the **4-class metric** (including `D10`). All fine-tuned models (`E2`–`E5`) were trained with `val=False` and evaluated strictly via `weights/last.pt` so there is zero validation-set peeking.

| Experiment | Indian Train Images | 3-Class mAP@0.5 | 3-Class mAP@0.5:0.95 | 4-Class mAP@0.5 | 4-Class mAP@0.5:0.95 | `D00` AP50 | `D10` AP50 | `D20` AP50 | `D40` AP50 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E1_japan` (zero-shot) | 0 | 0.1059 | 0.0454 | 0.0795 | 0.0341 | 0.0389 | 0.0004 | 0.1410 | 0.1378 |
| `E2_india_100_s42` | 100 | 0.1586 | 0.0540 | 0.1196 | 0.0407 | 0.0684 | 0.0029 | 0.2482 | 0.1590 |
| `E2_india_100_s101` | 100 | 0.1975 | 0.0749 | 0.1520 | 0.0578 | 0.0534 | 0.0154 | 0.3070 | 0.2321 |
| `E2_india_100_s202` | 100 | 0.1860 | 0.0739 | 0.1422 | 0.0560 | 0.0971 | 0.0107 | 0.2817 | 0.1792 |
| `E3_india_500_s42` | 500 | 0.2754 | 0.1051 | 0.2278 | 0.0898 | 0.1218 | 0.0850 | 0.4263 | 0.2781 |
| `E3_india_500_s101` | 500 | 0.2749 | 0.1050 | 0.2404 | 0.0895 | 0.1172 | 0.1366 | 0.4312 | 0.2764 |
| `E3_india_500_s202` | 500 | 0.2963 | 0.1216 | 0.2381 | 0.0969 | 0.1649 | 0.0633 | 0.4510 | 0.2730 |
| `E4_india_1000_s42` | 1,000 | 0.3117 | 0.1300 | 0.2527 | 0.1046 | 0.1411 | 0.0755 | 0.4973 | 0.2968 |
| `E0_india_full` (scratch) | 5,394 | **0.4583** | 0.2017 | 0.3503 | 0.1530 | **0.2867** | 0.0262 | 0.6484 | **0.4397** |
| **`E5_india_full_s42` (deployed)** | **5,394** | 0.4505 | **0.2039** | **0.3878** | **0.1789** | 0.2742 | **0.1997** | **0.6712** | 0.4061 |

### Multi-Seed Stability (Seeds `42`, `101`, `202`)

| Group | 3-Class mAP@0.5 | 3-Class mAP@0.5:0.95 | 4-Class mAP@0.5 | 4-Class mAP@0.5:0.95 |
| :--- | ---: | ---: | ---: | ---: |
| `E2_india_100` (mean ± std) | 0.1807 ± 0.0200 | 0.0676 ± 0.0118 | 0.1379 ± 0.0166 | 0.0515 ± 0.0094 |
| `E3_india_500` (mean ± std) | 0.2822 ± 0.0122 | 0.1106 ± 0.0096 | 0.2354 ± 0.0067 | 0.0921 ± 0.0042 |

---

## Dataset Engineering & Leakage Prevention

Data is downloaded selectively via the official Figshare API + `remotezip` (pulling only `India.zip` [502 MB] and `Japan.zip` [1,023 MB] instead of the full multi-country archive).

- **Integrity Verified:** 7,706 India (`720×720`) + 10,506 Japan (mostly `600×600`) Pascal VOC XMLs, **0** corrupt files.
- **Background Imbalance:** India is **58.18%** background (no target damage) vs. Japan **24.80%**.
- **Near-Duplicate Leakage Prevention:** Perceptual hashing (**dHash**, Hamming distance ≤ 4) identified **190 near-duplicate clusters (660 images)** in the Indian training set. All clusters are kept strictly intact inside a single split so identical road frames never leak across train/val/test.
- **Nested Subsets:** `india_100 ⊂ india_500 ⊂ india_1000 ⊂ india_train_full` (`s42`) and `india_100 ⊂ india_500` (`s101`, `s202`), committed in `configs/splits/`.

| Split | Images | Background % | `D00` | `D10` | `D20` | `D40` | Total Boxes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `japan_train` | 9,456 | 24.8% | 3,634 | 3,547 | 5,580 | 2,004 | 14,765 |
| `japan_val` | 1,050 | 24.8% | 415 | 432 | 618 | 239 | 1,704 |
| `india_train_full` | 5,394 | 57.2% | 1,152 | 44 | 1,458 | 2,322 | 4,976 |
| `india_val` | 770 | 56.9% | 175 | 6 | 207 | 326 | 714 |
| `india_test` (locked) | 1,542 | 62.1% | 228 | 18 | 356 | 539 | 1,141 |

---

## Controlled Training Setup

- **Architecture:** Ultralytics `YOLO26n` (2.39M params, 5.4 GFLOPs, `imgsz=640`, `ultralytics 8.4.264`).
- **Optimizer & Schedule:** `SGD`, `cos_lr=True`, `patience=0`, `lr0=0.01` for from-scratch runs (`E0`, `E1`), `lr0=0.002` for fine-tuning (`E2`–`E5`).
- **Compute:** All 10 experiments trained end-to-end on Kaggle GPU (`T4 x2`) via `notebooks/kaggle_train_roadml.ipynb`.

---

## Failure Analysis (`E5_india_full_s42`)

24 side-by-side ground-truth vs. prediction failure cases were exported (`outputs/failure_cases/failure_taxonomy.md`). Visual inspection surfaces three dominant error modes:

1. **Low-contrast / off-tarmac false negatives:** Hairline longitudinal cracks (`D00`) on dusty asphalt (`India_000038`) and shallow potholes on unpaved sandy shoulders (`India_000105`) blend into background texture at `640px`.
2. **Dataset annotation noise (unlabelled damage):** Several "false positives" on background-labelled Indian frames (`India_000226`, `India_000642`) actually detect genuine eroded shoulders, longitudinal seams, or heavily worn patched asphalt missing from the ground-truth XML.
3. **Inter-class `D20`/`D40` & lane-marking confusion:** Heavily degraded Indian road patches blur the boundary between alligator cracking (`D20`) and pothole clusters (`D40`) (`India_000823`), while faded diagonal lane markings can trigger `D00` predictions (`India_000759`).

---

## Reproducibility & Local Demo

```bash
# 1. Install dependencies
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Download India & Japan RDD2022 splits and recreate exact leakage-free splits
python scripts/download_data.py
python scripts/convert_and_split.py --from-manifests

# 3. Train all 10 experiments (recommended on Kaggle GPU via notebooks/kaggle_train_roadml.ipynb)
#    Or evaluate downloaded weights locally:
python scripts/evaluate_all.py
python scripts/plot_learning_curve.py
python scripts/error_analysis.py

# 4. Run the Streamlit web app locally
streamlit run streamlit_app.py
```

---

## Dataset Citation & License

This project uses the **RDD2022** dataset under **CC BY 4.0**:

> Arya, D., Maeda, H., Ghosh, S. K., Toshniwal, D., & Sekimoto, Y. (2022). *RDD2022: A multi-national image dataset for automatic Road Damage Detection.* Figshare. DOI: `10.6084/m9.figshare.21431547`.
