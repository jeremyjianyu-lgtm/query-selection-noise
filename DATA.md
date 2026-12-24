# Data and estimands

All observations are synthetic. The CSV label `null` is a literal test family. Disable automatic missing-value conversion if importing into a spreadsheet or another parser. No row describes a person.

| File | Unit | Fields |
| --- | --- | --- |
| data/exploration.csv | One pair of grammars in one condition | seed, train, world, budget, a, b, agreement, gain_a, gain_b |
| data/trace.csv | A generated expression within a fit | seed, train, grammar, candidate, program, score, best, elapsed_s |
| data/matched.csv and data/confirmation.csv | One condition averaged over three grammars and their pairs | seed, train, world, mode, budget, agreement, gain |
| reference/exploration.csv | One world and metric | mean32, mean128, delta, lo, hi |
| reference/matched.csv and reference/confirmation.csv | One world and contrast | delta, lo, hi |
| reference/utility_historical.csv | One world and mode in the retrospective matched study | gain_delta, lo, hi |

Seed indices start at zero. Add the study offset listed in the README. Training families are iid, paired and affine. Test families also include null. The mode is 0 for realized outcomes and 1 for conditional expectation. Budgets are nested prefixes. Only exploration includes budget 1. Grammar IDs 0, 1, 2 follow the order of operation sets in the paper. A program leaf is a feature index 0 through 3. Each tuple is an operator index followed by left and right subtrees. Treat these strings as records only. Candidate numbers start at one. The score is the candidate's mean training gain. Best is the running maximum. Elapsed seconds are historical timing observations.

Agreement is the fraction of equal action indices. Utility subtracts the mean over eight actions from the chosen action's gain. The exploratory pair endpoint gains average across both endpoints and the three pairs. The matched studies use conditional expected test gains for both training rules. Within each seed and test family, average over the training families before contrasting budgets. Delta is 128 minus 32. Interaction subtracts the realized delta from the expected delta.

The bootstrap samples complete paired seeds with replacement, sharing the index matrix across contrasts within each study. Exploration uses 20,000 draws with seed 246 and 8 contrasts. Each matched study uses 10,000 draws with seed 55 and 12 contrasts. The utility reanalysis uses 20,000 draws with seed 20261224 and 8 contrasts. The lower and upper quantiles are 0.025 divided by the family size and its complement, using linear interpolation. Intervals are approximate. No equivalence margin was specified.
