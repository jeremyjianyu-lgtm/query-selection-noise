# Outcome Noise and Behavioral Agreement in Synthetic Query-Selection Program Search

[Jianyu Wang](https://orcid.org/0009-0008-5605-3917) · JY Future Tech · JY-RH-002 · v1.0

[Read the Zenodo preprint](https://doi.org/10.5281/zenodo.25591706) · [Data dictionary](DATA.md) · [Licenses](RIGHTS.md)

The DOI identifies the paper. This repository supplies its synthetic observations, code and verification tests. The preprint has not been peer reviewed.

Three synthetic studies ask how the training score changes the effect of searching 128 instead of 32 candidate programs. In the internal confirmation, the expected-minus-realized shift in agreement was +2.842 percentage points for independent tables and +2.831 for affine tables. Adjusted intervals for the paired and null families include zero. These are controlled simulations. The broader CSCC hypothesis remains unverified.

## Reproduce locally

Use Python 3.12 and an isolated environment. The only nonstandard runtime dependency is NumPy. In the repository root, run the following commands with your chosen interpreter. The first command requires an available NumPy wheel or package index if the dependency is missing. All subsequent steps work offline.

```sh
python -m pip install -r requirements.txt
python test_reproduction.py -v
python analyse.py --out tables
python simulate.py regenerated
python analyse.py --data regenerated --out tables-from-scratch
```

Choose fresh names for output folders on each run. The scripts refuse existing directories. They never evaluate text from CSVs. The simulation compares regenerated rows against the archive in order. It checks program strings, keys and all scores within an absolute tolerance of 1e-12. Wall-clock time is excluded. On a different platform numerical ties can change a winner. Keep any mismatches and the environment report.

## How to read the output

| Study | Seeds | Stored rows | Estimate |
| --- | --- | ---: | --- |
| Exploration | 93000–93039 | 4,320 + 46,080 trace | Agreement and utility, eight contrasts |
| Matched | 180000–180099 | 4,800 | Twelve agreement contrasts plus an exploratory utility family |
| Confirmation | 810000–810099 | 4,800 | Twelve agreement contrasts on fresh seeds |

- `tables/exploration.csv` gives Table 1. Multiply agreement means and differences by 100, leaving utility unchanged.
- `tables/matched.csv` and `tables/confirmation.csv` give Table 2. Multiply by 100 for percentage points. Figure 1 uses the four confirmation interactions.
- `reference/utility_historical.csv` and `tables/utility.csv` give Table 3. Multiply by one million. The historical utility resampling program and seed are unavailable. A separate calculation with seed 20261224 supplies the final column.
- `validation.json` reports discrepancies against reference summaries. The 16 recomputed utility interval endpoints are reported separately. They are excluded from the 120 aligned summary numbers.
- The six tests include direct enumeration of the eight target rows and two observations for each query, a null control, a feature scaling check, invalid and duplicate input checks, a confirmation decision check and a training trace check.

## Scope and provenance

The data and historical summaries are byte-preserving copies of the three study exports. The archived protocol is reproduced for context. It records an internal plan. Its text and hashes cannot independently establish timing, public preregistration or external replication. The original account mentions two setup corrections before a successful confirmation. An additional noise sweep lacked a documented generator and is excluded from these estimates.

The simulation was refactored from the study implementation, preserving the random draw order. The analysis uses explicit factorial cells and whole-block resampling. The original run used Python 3.13.5, NumPy 2.3.5 and pandas 2.2.3. The refactored code was checked on Python 3.12.16 and NumPy 2.3.5. There are no model calls or network services. Generative AI assisted in study design, implementation, writing and review. See [data definitions](DATA.md), [citation metadata](CITATION.cff) and [licensing terms](RIGHTS.md).
