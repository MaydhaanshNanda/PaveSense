# RoadML Error Analysis — Failure Taxonomy

- Weights: `/Users/maydhaanshnanda/Projects/RoadML/outputs/runs/E5_india_full_s42/weights/last.pt`
- Confidence threshold: `0.25`
- Total exported cases: **24**

| Image | Error Type | GT Classes | Predicted Classes | Hypothesized Cause (for visual review) |
|---|---|---|---|---|
| `false_negative_India_000038.png` | `false_negative` | D00 | None |  |
| `false_negative_India_000043.png` | `false_negative` | D20, D40 | D20 (0.69), D40 (0.42), D40 (0.39) |  |
| `false_negative_India_000067.png` | `false_negative` | D20, D40 | D20 (0.42) |  |
| `false_negative_India_000102.png` | `false_negative` | D00 | None |  |
| `false_negative_India_000105.png` | `false_negative` | D40 | None |  |
| `false_negative_India_000126.png` | `false_negative` | D20, D40 | D20 (0.79) |  |
| `false_negative_India_000127.png` | `false_negative` | D20, D40 | D40 (0.47) |  |
| `false_negative_India_000174.png` | `false_negative` | D40 | D40 (0.50), D40 (0.43) |  |
| `false_positive_India_000226.png` | `false_positive` | None (bg) | D20 (0.76), D00 (0.47) |  |
| `false_positive_India_000426.png` | `false_positive` | None (bg) | D20 (0.50) |  |
| `false_positive_India_000543.png` | `false_positive` | None (bg) | D00 (0.41) |  |
| `false_positive_India_000642.png` | `false_positive` | None (bg) | D20 (0.58), D40 (0.36) |  |
| `false_positive_India_000937.png` | `false_positive` | None (bg) | D20 (0.29) |  |
| `false_positive_India_001189.png` | `false_positive` | None (bg) | D00 (0.50) |  |
| `false_positive_India_001386.png` | `false_positive` | None (bg) | D40 (0.29) |  |
| `false_positive_India_002003.png` | `false_positive` | None (bg) | D40 (0.45) |  |
| `confusion_or_loc_India_000014.png` | `confusion_or_loc` | D20 | D20 (0.32), D20 (0.29) |  |
| `confusion_or_loc_India_000184.png` | `confusion_or_loc` | D20 | D20 (0.29) |  |
| `confusion_or_loc_India_000292.png` | `confusion_or_loc` | D00, D20 | D20 (0.49), D00 (0.26) |  |
| `confusion_or_loc_India_000759.png` | `confusion_or_loc` | D20, D40 | D00 (0.45) |  |
| `confusion_or_loc_India_000823.png` | `confusion_or_loc` | D40 | D20 (0.41) |  |
| `confusion_or_loc_India_000862.png` | `confusion_or_loc` | D00, D10, D40 | D00 (0.42), D00 (0.30) |  |
| `confusion_or_loc_India_000932.png` | `confusion_or_loc` | D20 | D20 (0.44) |  |
| `confusion_or_loc_India_000981.png` | `confusion_or_loc` | D00, D40 | D00 (0.36) |  |
