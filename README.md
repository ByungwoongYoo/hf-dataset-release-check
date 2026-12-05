# HF Dataset Release Check

Check a local Hugging Face Parquet dataset before you upload it. The report shows which local files match each declared split, the row count in each file, and where files within a split disagree on column names or types. Give it your previous release folder to see which split paths or files changed.

```sh
python -m pip install "git+https://github.com/ByungwoongYoo/hf-dataset-release-check.git@v0.1.0"
hf-dataset-release-check ./candidate --baseline ./previous
hf-dataset-release-check ./candidate --json
```

Python 3.12 or newer is required. The check reads the local card and Parquet metadata. It needs no Hugging Face account and does not upload or modify the dataset.

## Quick example

Put this metadata at the top of the dataset's `README.md`.

```yaml
---
configs:
  - config_name: default
    data_files:
      - split: train
        path: "data/train-*.parquet"
      - split: test
        path: "data/test-*.parquet"
---
```

If one training file stores `answer` as a list and another stores it as a string, the report identifies the column, both types and the files in each group. The command exits with `1` so a release job can stop before uploading.

## Checks and scope

- Input is local Parquet with explicit `configs` and `data_files` in the [Hugging Face card format](https://huggingface.co/docs/hub/datasets-data-files-configuration#manual-splits-and-subsets-configuration). Paths and globs are relative to the README. Specify each split once and use a list under `path` for multiple patterns.
- A split with no matched files, a missing literal path, an unreadable file or a scalar/container type conflict fails the check. If the card lists features, a Parquet column that the card does not declare is an error. A declared column absent from a file produces a warning. The check compares top-level feature names. An unmatched glob within a populated split and other type differences also produce warnings.
- The baseline report compares patterns, file paths, row counts and schemas. Changes to row values with the same schema and row count are outside the comparison. Changes may be intentional and do not fail the command by themselves.
- Exit status is `0` for a report with no errors, `1` for errors in either checked inventory, and `2` for invalid input, configuration or usage. Compare the results with the Hub Viewer or `datasets-cli test` when you need Hugging Face's actual load behavior or checks that read data rows. Automatic split discovery, remote paths and other formats are outside this release's scope.

Developers can run the test suite with `python -m unittest discover -s tests`.
