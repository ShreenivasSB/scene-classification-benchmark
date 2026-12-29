# Test report

## Automated checks

Executed the full test suite on Windows 11 using Python 3.12.4, PyTorch 2.15.0+cpu, torchvision 0.29.2+cpu and pytest 7.4.4.

Command:

```powershell
python -m pytest -v tests
```

**Result: 8 passed in 17.09 seconds.** No failures or skips.

| Test | Result |
|---|---|
| RGB conversion, resizing, normalization, deterministic evaluation | PASS |
| Custom CNN six-class logits | PASS |
| ResNet18 six-class logits | PASS |
| Cached frozen ResNet18 features reproduce full forward logits | PASS |
| Single-image inference with a temporary checkpoint | PASS |
| Split source and hash disjointness | PASS |
| Saved CNN checkpoint inference | PASS |
| Saved ResNet18 checkpoint inference | PASS |

The raw pytest output was retained locally. The test suite is included for reproduction.

## CLI smoke tests

Both prediction commands were executed successfully against the preserved sample `test.jpg`.

| Checkpoint | Predicted class | Softmax score |
|---|---|---:|
| CNN | mountain | 84.15% |
| ResNet18 | mountain | 88.35% |

The original image has no verified ground truth in the project. These are successful inference checks. Actual per-class performance is documented in the evaluation report.


## Additional verified checks

- All 17,034 original source images were decoded successfully during dataset preparation.
- The audit found 18 SHA-256 duplicate groups, including 3 cross-source groups and 13 conflicting-label groups.
- Both PyTorch training jobs ran through eight epochs and saved validation-selected weights.
- Both checkpoints completed full benchmark evaluation on 2,997 test records.
- The historical Keras model loaded and reproduced its original accuracy and macro F1 on 3,000 records.

## Scope

Tests cover the main local training and inference workflow, frozen-feature equivalence and leakage prevention at the exact-file level. They do not establish repeatability across hardware, near-duplicate detection, robustness, or out-of-distribution performance.

## Final verification

A second independent artifact check recomputed both PyTorch classification reports and confusion matrices directly from the saved predictions and confirmed exact agreement with the recorded metrics. It also confirmed that every test prediction matches the held-out manifest, all split hashes are disjoint, both checkpoint epochs minimize recorded validation loss, checkpoint parameter counts and sizes match their reports, and every generated PNG decodes successfully.

A final rerun of the automated suite completed with **8 passed in 11.71 seconds**, with zero failures or skips. No final-test predictions were regenerated or used to adjust training.
