# Solar–Bird Comment: Reproduction Materials

Reproduction materials for the Comment on **“China's solar expansion policy reduces bird diversity”** (*Science* 393, 831).

This repository contains the Python script, the two figures, and the two supplementary tables accompanying the Comment. It does **not** redistribute the original article's data. The script reads the original authors' public `.dta` files directly.

## Repository contents

| File | Description |
|---|---|
| `Reproduce_code.py` | Reproduces Fig. 1 and Fig. 2 and prints the underlying sample counts, standardized mean differences, TWFE estimates, and R² decompositions. |
| `fig_1_abcd.png` | Fig. 1: county-type composition, sequential R² decomposition, standardized covariate differences, and TWFE coefficients under alternative treatment of missing PSI. |
| `fig_2_abcd.png` | Fig. 2: annual distributions for PSI, PV area, Shannon diversity, and Simpson diversity among PSI-covered counties, 2014–2023. |
| `Table S1.xlsx` | County-level classification of 2,344 counties, including zero-imputation group and municipal-district labels. |
| `Table S2.xlsx` | Matched whole-county rooftop PV pilot list with county identifiers and group classifications. |

## Requirements

- Python 3.10 or later
- Packages listed in `requirements.txt`
- The original replication data from [jianke22/China-s-solar-expansion-policy-reduces-bird-diversity](https://github.com/jianke22/China-s-solar-expansion-policy-reduces-bird-diversity)

## Reproduction steps

### 1. Clone this repository

```bash
git clone https://github.com/tianlijun2022-wq/solar-bird-comment-replication.git
cd solar-bird-comment-replication
```

### 2. Obtain and extract the original data

From this repository's root, clone the **original authors'** repository into the expected subdirectory:

```bash
git clone https://github.com/jianke22/China-s-solar-expansion-policy-reduces-bird-diversity.git bird_repo/China-s-solar-expansion-policy-reduces-bird-diversity-main
```

The original repository stores the datasets in `DATA.rar`; cloning alone does not create the `.dta` files. Extract that archive into the original repository directory. The recommended resulting layout is:

```text
bird_repo/China-s-solar-expansion-policy-reduces-bird-diversity-main/DATA/Bird.dta
bird_repo/China-s-solar-expansion-policy-reduces-bird-diversity-main/DATA/BTN.dta
bird_repo/China-s-solar-expansion-policy-reduces-bird-diversity-main/DATA/PI.dta
```

The data directory should also contain `Climate.dta`, `PD.dta`, `air.dta`, `TD.dta`, and `baseline.dta`.

Some extraction settings create an additional nested directory. The script therefore accepts either of these layouts:

```text
.../DATA/Bird.dta                 # recommended
.../DATA/DATA/Bird.dta            # also accepted
```

If neither layout contains `Bird.dta`, the script stops with a descriptive `FileNotFoundError` instead of silently using an incorrect path.

The `bird_repo/` directory is excluded by `.gitignore`, so the original data will not accidentally be committed to this repository.

### 3. Create an environment and install dependencies

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

macOS or Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 4. Run the reproduction script

```bash
python Reproduce_code.py
```

The script prints the sample construction and numerical results to the console and writes these files to the repository root:

- `fig_1_abcd.png` (2,000 dpi)
- `fig_2_abcd.png` (1,000 dpi)

The script uses Matplotlib's non-interactive `Agg` backend and therefore does not require a graphical desktop.

## Analytical distinction

The code preserves two sample treatments:

- **Original sample:** missing PSI values are set to zero.
- **PSI-covered sample:** counties without PSI records are excluded rather than assigned zero values.

This distinction is central to the Comment. The code and tables are provided so that readers can inspect how the classification affects the reported estimates.

## Data credit

All original `.dta` data remain the work of the authors of the original article and are obtained from their public repository linked above. This repository provides only the Comment's analysis script, figures, and supplementary classifications.
