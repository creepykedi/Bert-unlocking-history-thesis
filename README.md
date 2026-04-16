# Unlocking History: State-of-the-Art Language Models Evaluating on Historical Data

Master's thesis project that evaluates how well modern BERT-family language models understand historical texts across centuries. The core idea: mask tokens in texts from different time periods and measure prediction accuracy — older language should be harder for models trained on modern corpora.

## Setup

### Requirements

```bash
pip install -r requirements.txt
```

A CUDA-capable GPU is **strongly recommended**. The analysis pipeline runs on CPU as well, but significantly slower (expect hours instead of minutes for large datasets).

### Dataset

The dataset is provided as `datasets.zip`. **Unpack it before running:**

```bash
unzip datasets.zip
```

This creates the `datasets/` directory with the expected folder structure:

```
datasets/
├── english/
│   ├── bulk gutenberg/   # large collection of Project Gutenberg texts
│   ├── use/              # sampled subset for experiments
│   ├── old english/      # Middle English texts (1100–1500)
│   └── test/
└── russian/
    ├── old russian/
    └── literature/
        └── all/
```

in case nested dir /datasets/datasets is created, please remove one level so its just /datasets

## Main Notebook

The primary notebook is **`prediction_bert.ipynb`**.

## Other books
- data_visualization.ipynb is legacy file initially used for visualizing some of the data. most of this is available in primary notebook
- bert_embeddings.ipynb contains the code for embedding similarity and some other tests, it is not cleaned currently and is a bit chaotic (sorry)
- legacy_prediction_bert.ipynb is legacy book with some older implementations/runs, present just in case any data was accidentally lost in cleaned up primary book

### Configuration

At the top of the notebook:
- Select a model from the `models` list (BERT Large, mBERT, ruBERT - these were used in the paper, BASE was for earlier comparisons and tests)
- All result CSV paths are defined as constants (e.g. `ENGLISH_BERT_LARGE_RESULTS`, `RUSSIAN_MBERT_RESULTS`) — change these if you rename output files
- `DATA_DIR` points to the `datasets/` folder

### Core Functions

| Function | Purpose |
|---|---|
| `process_files_v2(directory, ...)` | **Main result-generation function.** Iterates over text files in a directory, extracts sentences, runs masked token prediction via `process_text_v2`, and saves per-file accuracy to CSV. |
| `process_text_v2(text)` | Chunks text into BERT-compatible token sequences, masks a portion, and measures prediction accuracy. |
| `load_results(csv_path)` | Loads any result CSV, auto-detects headers, normalizes columns, and fills missing years from `books_by_year.json`. |

### Visualization Functions

| Function | Purpose |
|---|---|
| `plot_boxplot(df, model_name)` | Boxplot of accuracy by century with automatic model labelling. |
| `plot_barplot(df, model_name)` | Bar chart of accuracy by century with standard deviation error bars. |
| `compare_english_models(csv1, csv2, ...)` | Side-by-side comparison of two English model results, prints diff stats. |
| `analyze_russian(mbert_csv, rubert_csv)` | Compares mBERT vs ruBERT on Russian data (old vs modern), produces a grouped bar chart. |
| `plot_russian_scatter(csv_path, model_label)` | Scatter plot of per-book Russian accuracy, colored by old/modern era. |

### Results
- Results used in the notebook specifically are inside /predictions folder. 
- Most other results (may include data used in thesis) is split between /results and /archived_results. These include csv tables, raw texts and visualizations of embeddings.

### Typical Workflow

```python
# 1. Run predictions on a dataset
process_files_v2(str(english_test / "*.txt"), add=False, suffix="english_test")

# 2. Load and visualize
df = add_century(load_results(ENGLISH_BERT_LARGE_RESULTS))
plot_boxplot(df, model_name="bert-large-uncased-whole-word-masking")
```

## Notes

- **Folder structure matters.** The code handles file naming automatically, but pay attention to the folder structure and result CSV names before running visualization cells — mismatches will cause load errors.
- **Results were generated sequentially** over a period of time by selecting different models and datasets. They are reproducible, but with some error margin(due to not setting the seed on documented results): change the `bert` variable at the top, re-run on the desired dataset, and the pipeline produces results.
- **`bulk_downloader.py`** was used to download a large portion of the English dataset from Project Gutenberg (open source). The downloaded texts were later refined and filtered manually. It is also responsible for extracting publishing year from the books and generating books_by_year.json. It was manually verified for some of the files to fix errors.
