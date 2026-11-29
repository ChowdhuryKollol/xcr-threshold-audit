# XCR: threshold loss and ranking failure of histopathology classifiers under cross-site shift

Code and result tables for the paper

> **When the threshold moves and when ranking breaks: a multi-dataset audit of histopathology classifiers under cross-site shift.**
> Chowdhury Mohammad Mehedi and Mohammad Shamsul Arefin. Department of CSE, Chittagong University of Engineering and Technology (CUET). Manuscript submitted to *Computers in Biology and Medicine*.

This study measures how much balanced accuracy frozen-feature classifiers lose at the default decision threshold when the test data come from another hospital, laboratory or collection. It separates that loss from loss of ranking (AUROC), tests whether a robustness index computed from the embeddings predicts it, and compares label-free and few-label threshold rules. It covers 17 image encoders (12 pathology, 5 general) plus a colour baseline on Camelyon17-WILDS, BreaKHis/BACH, NCT-CRC-HE-100K/CRC-VAL-HE-7K and three oral cancer collections.

## Repository layout

```
notebooks/   XCR01 ... XCR23 Colab notebooks (each runs end to end with "Run all")
results/     final result tables for each notebook (CSV/JSON/XLSX, figures)
paper/       figures used in the manuscript
scripts/     encoder-lineage and taxonomy cut-off sensitivity (runs on results/XCR-19)
```

`results/XCR-17_oral_cross_collection/confirmatory_prereg_20261118_031627/` is the confirmatory oral analysis (12 encoders) that was fixed before the five gated foundation models were added. The 17-encoder oral results in the same folder are exploratory.

## Notebooks

| ID | Purpose |
| --- | --- |
| XCR01 | Download the public datasets to Google Drive |
| XCR02-05 | Pilot on BreaKHis/BACH, feature extraction, diagnosis of patient leakage |
| XCR06-08 | Camelyon17 features, cross-hospital experiments, threshold study |
| XCR09 | Feature extraction for the additional and gated encoders |
| XCR10 | Cross-encoder analysis: failure taxonomy, robustness index vs threshold gap |
| XCR11 | Label-free threshold rules under prevalence shift |
| XCR12 | Few-label threshold rules (label budget) |
| XCR13-15 | Colorectal features, stain shift, harder tasks |
| XCR16-18 | Oral collections: inventory and duplicate audit, cross-collection transfer, shortcut audit |
| XCR19 | Cross-dataset synthesis and figures |
| XCR20-21 | Fine-tuned networks (ResNet-50, Phikon) for comparison |
| XCR22 | Bootstrap confidence intervals for all main tables |
| XCR23 | Published recalibration baselines (UPA-style alignment, prevalence-aware variant) |
| XCR25 | Few-label threshold rules with labelled and scored patches from different patients |
| XCR24 | Review sensitivity analyses: held-out few-label rules and more baselines, cross-fitted oracle, Brier and reliability, class weighting, oral data flow, colorectal overlap |

## How to reproduce

1. Open the notebooks in Google Colab (an A100 was used; smaller GPUs work with the automatic batch halving).
2. Run XCR01 to download the datasets into Google Drive. Kaggle credentials are needed for some datasets.
3. For the gated encoders (UNI, UNI2-h, Virchow2, Prov-GigaPath, H-optimus-0), request access on Hugging Face and add your own token to **Colab Secrets** under the name `HF_TOKEN`. Never paste a token into a cell.
4. Run the notebooks in numerical order. Each notebook writes a timestamped folder plus a `latest/` copy under `results/` in Drive and reuses earlier outputs from there.

Install the Python requirements with `pip install -r requirements.txt` (Colab already has most of them).

## Model weights and features

No model weights or extracted feature files are distributed here. UNI, UNI2-h and Virchow2 are released under CC-BY-NC-ND 4.0 and must be obtained from their authors under those terms. Each notebook downloads the weights it needs from the original source.

## Data

All datasets are public and de-identified. Obtain them from their original sources and follow their licences: Camelyon17-WILDS, BreaKHis, BACH, NCT-CRC-HE-100K and CRC-VAL-HE-7K, the oral histopathology collection of Rahman et al., NDB-UFES, OCDC and SinaiU-OMP. No images are redistributed here.

## Citation

```
@article{mehedi2026xcr,
  title  = {When the threshold moves and when ranking breaks: a multi-dataset audit of histopathology classifiers under cross-site shift},
  author = {Mehedi, Chowdhury Mohammad and Arefin, Mohammad Shamsul},
  journal= {Computers in Biology and Medicine},
  year   = {2026},
  note   = {Under review}
}
```

## Licence

Code: MIT (see `LICENSE`). Result tables: CC BY 4.0.
