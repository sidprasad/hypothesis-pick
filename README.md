# hypothesis-pick

An add-on to [Hypothesis](https://hypothesis.readthedocs.io/) for comparing multiple boolean predicates.

## Features

- **Find disagreements**: Discover inputs where predicates produce different results
- **Disagreement generator**: Build a Hypothesis strategy that generates only disagreement inputs
- **Infer implications**: Determine if one predicate implies another (p_i ⇒ p_j)
- **Find equivalence classes**: Group predicates that always produce the same results
- **Stronger/weaker relations**: Find which predicates are strictly stronger or weaker than others

## Installation

```bash
pip install hypothesis-pick
```

## Quick Start

```python
from hypothesis import strategies as st
from hypothesis_pick import (
    find_disagreements,
    disagreement_generator,
    infer_implications,
    find_equivalence_classes,
    find_stronger_weaker,
)

# Define predicates with the same signature
def is_positive(x: int) -> bool:
    return x > 0

def is_non_negative(x: int) -> bool:
    return x >= 0

def is_greater_than_100(x: int) -> bool:
    return x > 100

predicates = [is_positive, is_non_negative, is_greater_than_100]

# Find inputs where predicates disagree
disagreements = find_disagreements(
    predicates,
    st.integers(min_value=-200, max_value=200),
    max_examples=1000,
)
for d in disagreements[:5]:
    print(f"Input: {d.input_value}, Results: {d.results}")

# Build a generator for disagreement inputs
gen = disagreement_generator(predicates, st.integers(min_value=-200, max_value=200))

# Infer implication relationships
impl = infer_implications(
    predicates,
    st.integers(min_value=-200, max_value=200),
    max_examples=1000,
)
# is_greater_than_100 => is_positive => is_non_negative
print(f"is_positive => is_non_negative: {impl.implies('is_positive', 'is_non_negative')}")
print(f"is_greater_than_100 => is_positive: {impl.implies('is_greater_than_100', 'is_positive')}")

# Find equivalence classes
classes = find_equivalence_classes(predicates, st.integers(min_value=-200, max_value=200))
print(f"Equivalence classes: {classes}")

# Find stronger/weaker relationships
relations = find_stronger_weaker(predicates, st.integers(min_value=-200, max_value=200))
print(f"Relations: {relations}")
```

## API Reference

### `find_disagreements(predicates, strategy, max_examples=1000, predicate_names=None)`

Find inputs where predicates disagree.

**Parameters:**
- `predicates`: List of boolean predicates with the same signature
- `strategy`: Hypothesis strategy to generate inputs
- `max_examples`: Maximum number of examples to test (default: 1000)
- `predicate_names`: Optional list of names for the predicates

**Returns:** List of `PredicateResult` objects for inputs where predicates disagree.

### `disagreement_generator(predicates, strategy, predicate_names=None)`

Build a Hypothesis strategy that generates inputs where predicates disagree.

**Parameters:**
- `predicates`: List of boolean predicates with the same signature
- `strategy`: Base Hypothesis strategy to generate inputs
- `predicate_names`: Optional list of names for the predicates

**Returns:** A Hypothesis strategy that only generates disagreement inputs.

### `infer_implications(predicates, strategy, max_examples=1000, predicate_names=None, collect_counterexamples=True, max_counterexamples=5)`

Infer implication relationships between predicates.

**Parameters:**
- `predicates`: List of boolean predicates with the same signature
- `strategy`: Hypothesis strategy to generate inputs
- `max_examples`: Maximum number of examples to test (default: 1000)
- `predicate_names`: Optional list of names for the predicates
- `collect_counterexamples`: Whether to collect counterexamples (default: True)
- `max_counterexamples`: Maximum counterexamples per implication (default: 5)

**Returns:** `ImplicationResult` with inferred implications and counterexamples.

### `find_equivalence_classes(predicates, strategy, max_examples=1000, predicate_names=None)`

Find equivalence classes of predicates.

**Parameters:**
- `predicates`: List of boolean predicates with the same signature
- `strategy`: Hypothesis strategy to generate inputs
- `max_examples`: Maximum number of examples to test (default: 1000)
- `predicate_names`: Optional list of names for the predicates

**Returns:** List of sets, where each set contains names of equivalent predicates.

### `find_stronger_weaker(predicates, strategy, max_examples=1000, predicate_names=None)`

Find stronger and weaker relationships between predicates.

**Parameters:**
- `predicates`: List of boolean predicates with the same signature
- `strategy`: Hypothesis strategy to generate inputs
- `max_examples`: Maximum number of examples to test (default: 1000)
- `predicate_names`: Optional list of names for the predicates

**Returns:** Dictionary mapping predicate names to their stronger and weaker relations.

## Data Classes

### `PredicateResult`

Result of predicate evaluation on an input.

- `input_value`: The input that was tested
- `results`: Dictionary mapping predicate names to their boolean results
- `has_disagreement()`: Check if any predicates disagree
- `disagreement_pairs()`: Return pairs of predicates that disagree

### `ImplicationResult`

Result of implication inference.

- `implications`: Dictionary mapping predicate names to sets of predicates they imply
- `independent`: List of predicate pairs with no implication in either direction
- `counterexamples`: Dictionary of counterexamples for implications that don't hold
- `implies(p_i, p_j)`: Check if p_i ⇒ p_j
- `equivalent(p_i, p_j)`: Check if p_i ⇔ p_j
- `stronger_than(p_i, p_j)`: Check if p_i is strictly stronger than p_j
- `weaker_than(p_i, p_j)`: Check if p_i is strictly weaker than p_j

## License

MIT