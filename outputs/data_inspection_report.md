# RDD2022 Data Inspection Report

Automated summary of the extracted `India` and `Japan` datasets (unlabelled official `test/` folders are counted for reference and excluded from all training stats).

## (a) Folder Structure

### India
```text
India/
├── test/
│   └── images/ (1959 files)
│       └── (1959 files)
└── train/
    ├── annotations/
    │   └── xmls/ (7706 files)
    └── images/ (7706 files)
        └── (7706 files)
```

### Japan
```text
Japan/
├── test/
│   └── images/ (2627 files)
│       └── (2627 files)
└── train/
    ├── annotations/
    │   └── xmls/ (10506 files)
    └── images/ (10506 files)
        └── (10506 files)
```

## (b) Total Labelled Training vs. Unlabelled Test Images

| Country | Labelled Train Images | Official Unlabelled Test Images |
| --- | ---: | ---: |
| India | 7,706 | 1,959 |
| Japan | 10,506 | 2,627 |

## (c) Annotation Format & File Integrity

Annotations are verified to use **Pascal VOC XML** (`<annotation>` root tag).

| Country | Valid VOC XMLs | Missing XMLs | Corrupt XMLs | Corrupt Images | Orphan XMLs |
| --- | ---: | ---: | ---: | ---: | ---: |
| India | 7,706 | 0 | 0 | 0 | 0 |
| Japan | 10,506 | 0 | 0 | 0 | 0 |

## (d) Class Instance Counts

### Target Classes

| Class | Description | India | Japan |
| --- | --- | ---: | ---: |
| D00 | Longitudinal crack | 1,555 | 4,049 |
| D10 | Transverse crack | 68 | 3,979 |
| D20 | Alligator crack | 2,021 | 6,199 |
| D40 | Pothole | 3,187 | 2,243 |

### Other Labels Found (Ignored in Target Classes)

| Label | India | Japan |
| --- | ---: | ---: |
| D01 | 179 | 0 |
| D0w0 | 1 | 0 |
| D11 | 45 | 0 |
| D43 | 57 | 736 |
| D44 | 1,062 | 3,995 |
| D50 | 28 | 3,553 |

## (e) Zero Target-Class Images (Background / No-Damage)

| Country | Background Images | Total Train Images | Percentage |
| --- | ---: | ---: | ---: |
| India | 4,483 | 7,706 | 58.18% |
| Japan | 2,606 | 10,506 | 24.80% |

## (f) Top 5 Image Resolutions (`width x height`)

### India
| Resolution | Count |
| --- | ---: |
| 720x720 | 7,706 |

### Japan
| Resolution | Count |
| --- | ---: |
| 600x600 | 10,187 |
| 1024x1024 | 147 |
| 540x540 | 124 |
| 1080x1080 | 48 |

## (g) Duplicate Check (India Training Set)

| Check | Duplicate Groups (2+ images) | Total Images in Groups |
| --- | ---: | ---: |
| Exact duplicates (MD5) | 0 | 0 |
| Near-duplicates (dHash, Hamming ≤ 4) | 190 | 660 |
