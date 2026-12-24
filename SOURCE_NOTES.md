# Source notes

This independent tool expands the following concepts from the original public engineering projects:
- [Normal calibration / source-disjoint splits](https://github.com/carrotreef/ai-algorithms-infra-portfolio/blob/main/anomaly.py), source blob `588818678f2d6ca9afc7160c7d6275ae8dc01392`.
- [Image/pixel ranking and defect-category evaluation](https://github.com/carrotreef/ai-algorithms-infra-portfolio/blob/main/industrial-ad/evaluate.py), source blob `f52a820714a30e6888144469efc6e96d3e7e3e4d`.

The evaluator is a new standard-library implementation with a generalized input contract and explicit calibration/gate logic. It retains the [original contributors' MIT license](https://github.com/carrotreef/ai-algorithms-infra-portfolio/blob/main/LICENSE) (blob `65811e5955ef10f46caa14f579c38f052e482a89`). AI-assisted implementation and tests. The linked experiments' external dataset/model restrictions remain in their [third-party notices](https://github.com/carrotreef/ai-algorithms-infra-portfolio/blob/main/THIRD_PARTY_NOTICES.md).

This repository distributes no external model, dataset, benchmark image, masks from a real dataset, weights, or benchmark-derived results. The demo generates numbers and small masks from a fixed Python pseudorandom seed; those results demonstrate the evaluation pipeline only. All samples in `examples/` are synthetic. No runtime dependency beyond Python's standard library.


## Metric references

- Bergmann et al., *The MVTec Anomaly Detection Dataset: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, IJCV 2021, [DOI: 10.1007/s11263-020-01400-4](https://doi.org/10.1007/s11263-020-01400-4): equal weighting of anomalous regions, integrating PRO over pixel FPR. The exact connected-component, all-distinct-score sweep, tie, cutoff interpolation and normalization contract in this implementation is documented in README.
- [scikit-learn average_precision_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html): weighted sum of precision by recall increments. The standard-library implementation was independently checked against the metric, not copied from its implementation.

These references identify the metrics; no benchmark artifacts or third-party code are included. For a fair comparison, check implementation conventions and evaluation split.
