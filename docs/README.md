# Documentation

[Українська](README.uk.md) · [Project README](../README.md)

Documentation of `ires-screen`, the entry of team Donbas Solutions in the YP Biotech task *Finding New IRES
Elements for Circular RNA* of the KSE Winter Omics Hackathon 2026.

## Pages

| Page                                  | Contents                                                                         | When to read                                       |
| ------------------------------------- | -------------------------------------------------------------------------------- | -------------------------------------------------- |
| [usage.md](usage.md)                  | Commands, options, input and output formats, files the commands create           | Before running anything                            |
| [configuration.md](configuration.md)  | Every key of `configs/default.yaml` with its default and meaning                 | Before changing a hyper-parameter                  |
| [method.md](method.md)                | The kernel/pool stack: features, spectrum kernel, pool model, level 2, calibration | To understand the first model                    |
| [ensemble.md](ensemble.md)            | Tree heads, the blend, its calibration, the evidence and caveats                 | To understand the submitted model                  |
| [validation.md](validation.md)        | Scoring formulas, the split, results per model, cell type and fold, limitations  | Before quoting or comparing a score                |
| [eda_findings.md](eda_findings.md)    | What the training table shows: the assay pools, the hepatocyte regime            | To see why the model is built as it is             |
| [bonus.md](bonus.md)                  | The hepatocyte bonus: the specialist, the comparison, the CSV layout             | Before producing the bonus file                    |
| [development.md](development.md)      | Environment, tests, lint, repository guard, CI, conventions, submission steps    | Before changing code                               |

## Other material

| Path                                          | Contents                                                      |
| --------------------------------------------- | ------------------------------------------------------------- |
| [presentation.uk.html](presentation.uk.html)  | Slides of the presentation, in Ukrainian. Open in a browser   |
| [internal/roadmap.md](internal/roadmap.md)    | Team plan, open ideas and questions for the organizers        |
| [../data/README.md](../data/README.md)        | Where the organizer data goes and which columns the code reads |
| [../warmup/README.md](../warmup/README.md)    | Deliverables of the Warm-up stage                             |
| [../reports/](../reports/)                    | Cross-validation reports. `cv_ensemble.json` is the current one |

## Conventions

* Pages are written in English and have a Ukrainian twin with the suffix `.uk.md`.
* Scores are points out of 75 from the nested cluster cross-validation, unless a page says otherwise.
* Numbers come from `reports/cv_ensemble.json`. Figures in `assets/` are drawn by `scripts/figures.py` from the
  same data and come in a light and a dark variant.
* Relative links work on GitHub and in a local checkout.
