"""Tests for hypothesis_pick module."""

import pytest
from hypothesis import strategies as st

from hypothesis_pick import (
    find_disagreements,
    disagreement_generator,
    infer_implications,
    find_equivalence_classes,
    find_stronger_weaker,
    PredicateResult,
    ImplicationResult,
)


# Test predicates
def is_positive(x: int) -> bool:
    return x > 0


def is_non_negative(x: int) -> bool:
    return x >= 0


def is_even(x: int) -> bool:
    return x % 2 == 0


def is_odd(x: int) -> bool:
    return x % 2 != 0


def always_true(x: int) -> bool:
    return True


def always_false(x: int) -> bool:
    return False


def is_greater_than_10(x: int) -> bool:
    return x > 10


def is_greater_than_100(x: int) -> bool:
    return x > 100


class TestPredicateResult:
    def test_has_disagreement_true(self):
        result = PredicateResult(
            input_value=5,
            results={"pred1": True, "pred2": False}
        )
        assert result.has_disagreement() is True

    def test_has_disagreement_false(self):
        result = PredicateResult(
            input_value=5,
            results={"pred1": True, "pred2": True}
        )
        assert result.has_disagreement() is False

    def test_disagreement_pairs(self):
        result = PredicateResult(
            input_value=5,
            results={"pred1": True, "pred2": False, "pred3": True}
        )
        pairs = result.disagreement_pairs()
        assert ("pred1", "pred2") in pairs
        assert ("pred2", "pred3") in pairs
        assert ("pred1", "pred3") not in pairs


class TestImplicationResult:
    def test_implies(self):
        result = ImplicationResult(
            implications={"p1": {"p2", "p3"}, "p2": set()},
        )
        assert result.implies("p1", "p2") is True
        assert result.implies("p1", "p3") is True
        assert result.implies("p2", "p1") is False

    def test_equivalent(self):
        result = ImplicationResult(
            implications={"p1": {"p2"}, "p2": {"p1"}},
        )
        assert result.equivalent("p1", "p2") is True
        assert result.equivalent("p2", "p1") is True

    def test_stronger_than(self):
        result = ImplicationResult(
            implications={"p1": {"p2"}, "p2": set()},
        )
        assert result.stronger_than("p1", "p2") is True
        assert result.stronger_than("p2", "p1") is False

    def test_weaker_than(self):
        result = ImplicationResult(
            implications={"p1": {"p2"}, "p2": set()},
        )
        assert result.weaker_than("p2", "p1") is True
        assert result.weaker_than("p1", "p2") is False


class TestFindDisagreements:
    def test_finds_disagreements(self):
        predicates = [is_positive, is_non_negative]
        disagreements = find_disagreements(
            predicates,
            st.integers(min_value=-10, max_value=10),
            max_examples=500,
        )
        # Should find disagreements at x=0
        assert len(disagreements) > 0
        # Check that at least one disagreement is at x=0
        zero_disagreements = [d for d in disagreements if d.input_value == 0]
        assert len(zero_disagreements) > 0

    def test_with_named_predicates(self):
        predicates = [is_even, is_odd]
        disagreements = find_disagreements(
            predicates,
            st.integers(min_value=-10, max_value=10),
            max_examples=500,
            predicate_names=["even", "odd"],
        )
        assert len(disagreements) > 0
        for d in disagreements:
            assert "even" in d.results
            assert "odd" in d.results

    def test_no_disagreements(self):
        # Two identical predicates
        predicates = [is_positive, is_positive]
        disagreements = find_disagreements(
            predicates,
            st.integers(min_value=-10, max_value=10),
            max_examples=100,
        )
        assert len(disagreements) == 0

    def test_requires_at_least_two_predicates(self):
        with pytest.raises(ValueError, match="At least two predicates"):
            find_disagreements([is_positive], st.integers())


class TestDisagreementGenerator:
    def test_generates_disagreements(self):
        predicates = [is_positive, is_non_negative]
        gen = disagreement_generator(
            predicates,
            st.integers(min_value=-10, max_value=10),
        )
        
        # Generate some examples and verify they all disagree
        from hypothesis import given, settings
        
        count = [0]
        
        @given(gen)
        @settings(max_examples=50)
        def check_disagreement(x):
            count[0] += 1
            # x should be a disagreement point
            p1 = is_positive(x)
            p2 = is_non_negative(x)
            assert p1 != p2  # They must disagree
        
        check_disagreement()
        # The test should have run successfully
        assert count[0] > 0

    def test_requires_at_least_two_predicates(self):
        with pytest.raises(ValueError, match="At least two predicates"):
            disagreement_generator([is_positive], st.integers())


class TestInferImplications:
    def test_infers_implication(self):
        # is_positive => is_non_negative (if x > 0, then x >= 0)
        # But NOT is_non_negative => is_positive (x=0 is counterexample)
        predicates = [is_positive, is_non_negative]
        result = infer_implications(
            predicates,
            st.integers(min_value=-100, max_value=100),
            max_examples=500,
            predicate_names=["positive", "non_negative"],
        )
        
        assert result.implies("positive", "non_negative")
        assert not result.implies("non_negative", "positive")

    def test_infers_stronger_than(self):
        # is_greater_than_100 => is_greater_than_10
        predicates = [is_greater_than_10, is_greater_than_100]
        result = infer_implications(
            predicates,
            st.integers(min_value=-200, max_value=200),
            max_examples=500,
            predicate_names=["gt_10", "gt_100"],
        )
        
        assert result.implies("gt_100", "gt_10")
        assert not result.implies("gt_10", "gt_100")
        assert result.stronger_than("gt_100", "gt_10")

    def test_collects_counterexamples(self):
        predicates = [is_positive, is_non_negative]
        result = infer_implications(
            predicates,
            st.integers(min_value=-100, max_value=100),
            max_examples=500,
            predicate_names=["positive", "non_negative"],
            collect_counterexamples=True,
        )
        
        # There should be a counterexample for non_negative => positive
        key = ("non_negative", "positive")
        assert key in result.counterexamples
        # The counterexample should be 0 (non_negative but not positive)
        for ce in result.counterexamples[key]:
            assert ce == 0

    def test_requires_at_least_two_predicates(self):
        with pytest.raises(ValueError, match="At least two predicates"):
            infer_implications([is_positive], st.integers())


class TestFindEquivalenceClasses:
    def test_finds_equivalent_predicates(self):
        # These two predicates are equivalent
        def pred1(x: int) -> bool:
            return x > 0
        
        def pred2(x: int) -> bool:
            return x >= 1
        
        predicates = [pred1, pred2, is_even]
        classes = find_equivalence_classes(
            predicates,
            st.integers(min_value=-100, max_value=100),
            max_examples=500,
            predicate_names=["positive", "at_least_one", "even"],
        )
        
        # positive and at_least_one should be in the same class
        # even should be in a separate class
        assert len(classes) >= 1
        
        # Find the class containing "positive"
        positive_class = None
        for c in classes:
            if "positive" in c:
                positive_class = c
                break
        
        assert positive_class is not None
        assert "at_least_one" in positive_class

    def test_separate_classes_for_different_predicates(self):
        predicates = [is_even, is_odd]
        classes = find_equivalence_classes(
            predicates,
            st.integers(min_value=-100, max_value=100),
            max_examples=500,
            predicate_names=["even", "odd"],
        )
        
        # is_even and is_odd should NOT be in the same class
        for c in classes:
            assert not ("even" in c and "odd" in c)

    def test_requires_at_least_two_predicates(self):
        with pytest.raises(ValueError, match="At least two predicates"):
            find_equivalence_classes([is_positive], st.integers())


class TestFindStrongerWeaker:
    def test_finds_stronger_weaker_relationships(self):
        predicates = [is_greater_than_10, is_greater_than_100]
        result = find_stronger_weaker(
            predicates,
            st.integers(min_value=-200, max_value=200),
            max_examples=500,
            predicate_names=["gt_10", "gt_100"],
        )
        
        # gt_100 is stronger than gt_10
        assert "gt_10" in result["gt_100"]["stronger_than"]
        # gt_10 is weaker than gt_100
        assert "gt_100" in result["gt_10"]["weaker_than"]

    def test_finds_chain_of_strength(self):
        def gt_5(x: int) -> bool:
            return x > 5
        
        def gt_50(x: int) -> bool:
            return x > 50
        
        def gt_500(x: int) -> bool:
            return x > 500
        
        predicates = [gt_5, gt_50, gt_500]
        result = find_stronger_weaker(
            predicates,
            st.integers(min_value=-1000, max_value=1000),
            max_examples=500,
            predicate_names=["gt_5", "gt_50", "gt_500"],
        )
        
        # gt_500 is strongest
        assert "gt_50" in result["gt_500"]["stronger_than"]
        assert "gt_5" in result["gt_500"]["stronger_than"]
        
        # gt_5 is weakest
        assert "gt_50" in result["gt_5"]["weaker_than"]
        assert "gt_500" in result["gt_5"]["weaker_than"]

    def test_requires_at_least_two_predicates(self):
        with pytest.raises(ValueError, match="At least two predicates"):
            find_stronger_weaker([is_positive], st.integers())


class TestEdgeCases:
    def test_lambda_predicates(self):
        predicates = [
            lambda x: x > 0,
            lambda x: x < 0,
        ]
        disagreements = find_disagreements(
            predicates,
            st.integers(min_value=-10, max_value=10),
            max_examples=100,
        )
        # Should work with lambda predicates
        assert len(disagreements) > 0

    def test_predicate_raises_exception(self):
        def safe_pred(x: int) -> bool:
            return x > 0
        
        def unsafe_pred(x: int) -> bool:
            if x == 0:
                raise ValueError("Cannot handle zero")
            return x > 0
        
        predicates = [safe_pred, unsafe_pred]
        # Should not raise, exception is caught and treated as False
        disagreements = find_disagreements(
            predicates,
            st.integers(min_value=-10, max_value=10),
            max_examples=100,
        )
        assert isinstance(disagreements, list)

    def test_mismatched_predicate_names(self):
        def is_negative(x: int) -> bool:
            return x < 0
        
        predicates = [is_positive, is_negative]
        with pytest.raises(ValueError, match="predicate_names must match"):
            find_disagreements(
                predicates,
                st.integers(),
                predicate_names=["only_one_name"],
            )
