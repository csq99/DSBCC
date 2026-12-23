# Reproducibility notes

The checked-in result files are aggregate evidence, not replacement datasets. Every reported model prediction was generated offline from local checkpoints. The repository excludes raw programs, model weights, credentials, and large intermediate token arrays.

The scripts retain the original experiment logic while using relative artifact roots where possible. Before running them, inspect the path constants at the top of each entry point and set them to local copies of the official datasets. Keep generated files outside version control unless they are small aggregate summaries.

For statistical comparisons, preserve the unit of analysis. CodeNet primary accuracy is averaged equally over represented problems. BigCloneBench pairs share function endpoints, so endpoint-aware resampling is required. The three training seeds are fixed checkpoints and are not independent observations for bootstrap purposes.
