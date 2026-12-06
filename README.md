# Paired reranking

Compute how often one ranker loses or gains a top-*k* hit when two rankers evaluate the same candidates sampled without replacement. The library takes paired scores or outranking counts from any pair of rankers. It calculates exact hit and loss probabilities, design variance, conditional estimates after a pilot, and survey intervals.

## Setup

Use Linux with Python 3.10 or newer, GNU Make, and a C++17 compiler with OpenMP.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
make
make test
```

## Example

Each input row represents the same candidate for both rankers. Relevant candidates are retained in each draw. Higher scores rank first, and ties with the best relevant score favor the relevant candidate.

```python
from paired_reranking import METRICS, design_variance, exact_rates, outranking_counts

labels, counts = outranking_counts(
    old_scores=[0.8, 0.9, 0.8, 0.2, 0.1],
    new_scores=[0.7, 0.9, 0.8, 0.3, 0.1],
    relevant=[True, False, False, False, False],
    strata=[4, 4, 4, 9, 9],
)
deploy = (1, 1)
survey = (2, 2)
cutoffs = (1, 2)

print(labels)
print(METRICS)
print(exact_rates(counts, deploy, cutoffs))
loss, variance = design_variance(counts, deploy, survey, cutoffs)
```

Each row of `counts` has four counts for nonrelevant candidates that outrank the best relevant candidate under neither ranker, the new ranker only, the old ranker only, or both rankers. Quotas follow the order of the returned stratum labels. The kernel supports up to 512 nonrelevant candidates per stratum. General top-*k* calculations allocate state arrays that grow with the draw sizes.

`moments` accepts one or more such count arrays, with shape `(..., strata, 4)`. With sampled counts and the population sizes as `reference`, it returns the estimated loss and the joint moment. The quantity `loss**2 - joint` is the signed design variance estimate. `draw` samples counts without replacement, `conditional` evaluates the pilot and follow-up design, and `intervals` takes a matrix of per-query estimates and signed variances.

## License

MIT. See [LICENSE](LICENSE).
