# MIT License
#
# Copyright (c) 2023 Playtika Ltd.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Tests for transfer learning functionality."""

import copy
import inspect
import json
import random
import warnings
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Type, Union

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st
from pytest import MonkeyPatch

from pybandits.actions_manager import ActionsManager, CmabActionsManager, SmabActionsManager
from pybandits.base import ActionId
from pybandits.base_model import BaseModelMO, BaseModelSO
from pybandits.cmab import (
    BaseCmabBernoulli,
    CmabBernoulli,
    CmabBernoulliBAI,
    CmabBernoulliCC,
    CmabBernoulliDP,
    CmabBernoulliMO,
    CmabBernoulliMOCC,
    CmabGaussian,
)
from pybandits.mab import BaseMab
from pybandits.meta_model import BaseMetaModel, CmabMetaModel, SmabMetaModel
from pybandits.model import (
    BaseBayesianNeuralNetwork,
    BaseBeta,
    BayesianNeuralNetworkCC,
    BayesianNeuralNetworkDP,
    BetaCC,
    BetaDP,
    GaussianBayesianNeuralNetwork,
    PosteriorInflationScope,
)
from pybandits.model.bnn.backbone import MLPBackbone
from pybandits.quantitative_model import (
    BaseQuantitativeBayesianNeuralNetwork,
    BaseZooming,
    QuantitativeBayesianNeuralNetwork,
    QuantitativeBayesianNeuralNetworkCC,
    QuantitativeBayesianNeuralNetworkDP,
    QuantitativeModel,
    ZoomingCC,
    ZoomingDP,
)
from pybandits.smab import (
    SmabBernoulli,
    SmabBernoulliBAI,
    SmabBernoulliCC,
    SmabBernoulliDP,
    SmabBernoulliMO,
    SmabBernoulliMOCC,
)
from pybandits.strategy import (
    ClassicBandit,
    CostControlBandit,
    MultiObjectiveBandit,
)
from pybandits.transfer import (
    _expand_with_template_weights,
    _merge_mabs,
    edit_model_on_the_fly,
)

CalibrationCmab = Union[CmabBernoulli, CmabGaussian, CmabBernoulliMO]

# ---------------------------------------------------------------------------
# Module-level constants shared across tests
# ---------------------------------------------------------------------------
_N_FEATURES = 5
_ACTION_ID = "a1"

# Contrasting value pairs for each structural key — both must produce valid CmabBernoulli models.
# Keyed by the attribute name as it appears in transfer_structural_keys AND in cold_start kwargs.
_BNN_STRUCTURAL_KEY_VALUES: Dict[str, Tuple[Any, Any]] = {
    "activation": ("relu", "tanh"),
    "use_residual_connections": (False, True),
}

# Contrasting value pairs for each extendable key (currently none — the BNN is VI-only).
_BNN_EXTENDABLE_KEY_VALUES: Dict[str, Tuple[Any, Any]] = {}

# Guard: these dicts must stay in sync with the actual ClassVar declarations.
assert set(_BNN_STRUCTURAL_KEY_VALUES) == set(BaseBayesianNeuralNetwork.transfer_structural_keys), (
    "_BNN_STRUCTURAL_KEY_VALUES must cover exactly BaseBayesianNeuralNetwork.transfer_structural_keys. "
    f"Missing: {set(BaseBayesianNeuralNetwork.transfer_structural_keys) - set(_BNN_STRUCTURAL_KEY_VALUES)}, "
    f"Extra: {set(_BNN_STRUCTURAL_KEY_VALUES) - set(BaseBayesianNeuralNetwork.transfer_structural_keys)}"
)
assert set(_BNN_EXTENDABLE_KEY_VALUES) == set(BaseBayesianNeuralNetwork.transfer_extendable_keys), (
    "_BNN_EXTENDABLE_KEY_VALUES must cover exactly BaseBayesianNeuralNetwork.transfer_extendable_keys. "
    f"Missing: {set(BaseBayesianNeuralNetwork.transfer_extendable_keys) - set(_BNN_EXTENDABLE_KEY_VALUES)}, "
    f"Extra: {set(_BNN_EXTENDABLE_KEY_VALUES) - set(BaseBayesianNeuralNetwork.transfer_extendable_keys)}"
)

# Hypothesis strategies for test data generation
single_action_id_strategy = st.text(
    min_size=1, max_size=10, alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"))
)
action_ids_strategy = st.lists(
    single_action_id_strategy,
    min_size=1,
    max_size=5,
    unique=True,
).map(set)
n_features_strategy = st.integers(min_value=2, max_value=10)
n_objectives_strategy = st.integers(min_value=2, max_value=4)
epsilon_strategy = st.floats(min_value=0.0, max_value=0.5)
subsidy_factor_strategy = st.floats(min_value=0.1, max_value=1.0)
cost_strategy = st.floats(min_value=0.1, max_value=10.0)


class TestMergeMABs:
    """Test suite for _merge_mabs function."""

    @given(
        action_ids1=action_ids_strategy,
        action_ids2=action_ids_strategy,
    )
    def test_merge_compatible_smabs(self, action_ids1: set, action_ids2: set) -> None:
        """Test merging two compatible SmabBernoulli instances uses mab2 as template."""
        # Ensure no overlap
        action_ids2 = {f"b_{aid}" for aid in action_ids2}

        mab1 = SmabBernoulli.cold_start(action_ids=action_ids1, strategy=ClassicBandit())
        mab2 = SmabBernoulli.cold_start(action_ids=action_ids2, strategy=ClassicBandit())

        merged = _merge_mabs(mab1, mab2)

        # Result should only have actions from mab2 (template)
        assert len(merged.actions) == len(action_ids2)
        assert set(merged.actions.keys()) == action_ids2
        assert isinstance(merged, SmabBernoulli)
        assert isinstance(merged.strategy, ClassicBandit)

    @given(
        action_ids1=action_ids_strategy,
        action_ids2=action_ids_strategy,
        n_features=n_features_strategy,
    )
    def test_merge_compatible_cmabs(self, action_ids1: set, action_ids2: set, n_features: int) -> None:
        """Test merging two compatible CmabBernoulli instances uses mab2 as template."""
        # Ensure no overlap
        action_ids2 = {f"b_{aid}" for aid in action_ids2}

        mab1 = CmabBernoulli.cold_start(action_ids=action_ids1, n_features=n_features, strategy=ClassicBandit())
        mab2 = CmabBernoulli.cold_start(action_ids=action_ids2, n_features=n_features, strategy=ClassicBandit())

        merged = _merge_mabs(mab1, mab2)

        # Result should only have actions from mab2 (template)
        assert len(merged.actions) == len(action_ids2)
        assert set(merged.actions.keys()) == action_ids2
        assert isinstance(merged, CmabBernoulli)

    @given(
        common_actions=action_ids_strategy,
        unique_actions1=action_ids_strategy,
        unique_actions2=action_ids_strategy,
    )
    def test_merge_with_overlapping_actions(
        self, common_actions: set, unique_actions1: set, unique_actions2: set
    ) -> None:
        """Test that merge uses mab2 as template and transfers learned state for overlapping actions."""
        # Ensure we have at least one common action
        if not common_actions:
            pytest.skip("Need at least one common action")

        # Create distinct action sets with overlap
        action_ids1 = common_actions.union({f"a_{aid}" for aid in unique_actions1})
        action_ids2 = common_actions.union({f"b_{aid}" for aid in unique_actions2})

        mab1 = SmabBernoulli.cold_start(action_ids=action_ids1, strategy=ClassicBandit())
        mab2 = SmabBernoulli.cold_start(action_ids=action_ids2, strategy=ClassicBandit())

        # Train overlapping actions in mab1
        common_action = next(iter(common_actions))
        mab1.update(actions=[common_action], rewards=[1])

        # Merge: should use mab2 as template
        merged = _merge_mabs(mab1, mab2)

        # Result should only have actions from mab2
        assert set(merged.actions.keys()) == action_ids2

        # Overlapping action should have learned state from mab1
        assert merged.actions[common_action].n_successes == 2  # 1 (cold start) + 1 (update)

    @given(
        action_id1=single_action_id_strategy,
        action_id2=single_action_id_strategy,
        n_features=n_features_strategy,
    )
    def test_merge_incompatible_types_raises(self, action_id1: str, action_id2: str, n_features: int) -> None:
        """Test that merging different MAB types raises TypeError."""
        mab1 = SmabBernoulli.cold_start(action_ids={action_id1}, strategy=ClassicBandit())
        mab2 = CmabBernoulli.cold_start(action_ids={action_id2}, n_features=n_features, strategy=ClassicBandit())

        with pytest.raises(TypeError, match="Cannot merge MABs"):
            _merge_mabs(mab1, mab2)

    @given(
        action_id1=single_action_id_strategy,
        action_id2=single_action_id_strategy,
        cost=cost_strategy,
        subsidy_factor=subsidy_factor_strategy,
    )
    def test_merge_cc_and_noncc_is_allowed(
        self, action_id1: str, action_id2: str, cost: float, subsidy_factor: float
    ) -> None:
        """Test that merging CC and non-CC MABs is allowed (CC is a config, not a structural constraint)."""
        mab1 = SmabBernoulli.cold_start(action_ids={action_id1}, strategy=ClassicBandit())
        mab2 = SmabBernoulliCC.cold_start(
            action_ids_cost={action_id2: cost}, strategy=CostControlBandit(subsidy_factor=subsidy_factor)
        )

        # CC ↔ non-CC merging is allowed: result has mab2's type (template)
        merged = _merge_mabs(mab1, mab2)
        assert isinstance(merged, SmabBernoulliCC)
        merged_rev = _merge_mabs(mab2, mab1)
        assert isinstance(merged_rev, SmabBernoulli)

    @given(
        action_ids1=action_ids_strategy,
        action_ids2=action_ids_strategy,
    )
    def test_merge_strategy_from_first_mab(self, action_ids1: set, action_ids2: set) -> None:
        """Test that merged MAB uses strategy from first MAB."""
        # Ensure no overlap
        action_ids2 = {f"b_{aid}" for aid in action_ids2}

        mab1 = SmabBernoulli.cold_start(action_ids=action_ids1, strategy=ClassicBandit())
        mab2 = SmabBernoulli.cold_start(action_ids=action_ids2, strategy=ClassicBandit())

        merged = _merge_mabs(mab1, mab2)

        assert isinstance(merged.strategy, ClassicBandit)

    @given(
        action_ids1=action_ids_strategy,
        action_ids2=action_ids_strategy,
        epsilon1=epsilon_strategy,
        epsilon2=epsilon_strategy,
    )
    def test_merge_epsilon_from_first_mab(
        self, action_ids1: set, action_ids2: set, epsilon1: float, epsilon2: float
    ) -> None:
        """Test that merged MAB uses epsilon from second MAB (template)."""
        # Ensure no overlap
        action_ids2 = {f"b_{aid}" for aid in action_ids2}

        mab1 = SmabBernoulli.cold_start(action_ids=action_ids1, strategy=ClassicBandit(), epsilon=epsilon1)
        mab2 = SmabBernoulli.cold_start(action_ids=action_ids2, strategy=ClassicBandit(), epsilon=epsilon2)

        merged = _merge_mabs(mab1, mab2)

        assert merged.epsilon == epsilon2

    @given(
        action_ids1=action_ids_strategy,
        action_ids2=action_ids_strategy,
        n_objectives=n_objectives_strategy,
    )
    def test_merge_mo_mabs(self, action_ids1: set, action_ids2: set, n_objectives: int) -> None:
        """Test merging multi-objective MABs uses mab2 as template."""
        # Ensure no overlap
        action_ids2 = {f"b_{aid}" for aid in action_ids2}

        mab1 = SmabBernoulliMO.cold_start(
            action_ids=action_ids1, n_objectives=n_objectives, strategy=MultiObjectiveBandit()
        )
        mab2 = SmabBernoulliMO.cold_start(
            action_ids=action_ids2, n_objectives=n_objectives, strategy=MultiObjectiveBandit()
        )

        merged = _merge_mabs(mab1, mab2)

        # Result should only have actions from mab2 (template)
        assert len(merged.actions) == len(action_ids2)
        assert isinstance(merged, SmabBernoulliMO)

    @given(
        action_ids1=action_ids_strategy,
        action_ids2=action_ids_strategy,
        subsidy_factor=subsidy_factor_strategy,
    )
    def test_merge_cc_mabs(
        self, action_ids1: set, action_ids2: set, subsidy_factor: float, rng: np.random.Generator
    ) -> None:
        """Test merging cost-control MABs uses mab2 as template."""
        # Ensure no overlap
        action_ids2 = {f"b_{aid}" for aid in action_ids2}

        # Generate random costs for each action
        action_ids_cost1 = {aid: rng.uniform(0.5, 5.0) for aid in action_ids1}
        action_ids_cost2 = {aid: rng.uniform(0.5, 5.0) for aid in action_ids2}

        mab1 = SmabBernoulliCC.cold_start(
            action_ids_cost=action_ids_cost1, strategy=CostControlBandit(subsidy_factor=subsidy_factor)
        )
        mab2 = SmabBernoulliCC.cold_start(
            action_ids_cost=action_ids_cost2, strategy=CostControlBandit(subsidy_factor=subsidy_factor)
        )

        merged = _merge_mabs(mab1, mab2)

        # Result should only have actions from mab2 (template)
        assert len(merged.actions) == len(action_ids2)
        assert isinstance(merged, SmabBernoulliCC)

    @given(
        action_id1=single_action_id_strategy,
        action_id2=single_action_id_strategy,
        n_updates1=st.integers(min_value=1, max_value=10),
        n_updates2=st.integers(min_value=1, max_value=10),
        rewards1=st.lists(st.integers(min_value=0, max_value=1), min_size=1, max_size=5),
        rewards2=st.lists(st.integers(min_value=0, max_value=1), min_size=1, max_size=5),
    )
    def test_merge_preserves_learned_state(
        self,
        action_id1: str,
        action_id2: str,
        n_updates1: int,
        n_updates2: int,
        rewards1: list,
        rewards2: list,
    ) -> None:
        """Test that merge uses mab2 as template and preserves learned state for overlapping actions."""
        # Create MABs with overlapping actions
        mab1 = SmabBernoulli.cold_start(action_ids={action_id1, action_id2}, strategy=ClassicBandit())
        mab2 = SmabBernoulli.cold_start(action_ids={action_id2}, strategy=ClassicBandit())

        # Train both MABs (use limited updates to match rewards list size)
        n_updates1 = min(n_updates1, len(rewards1))
        n_updates2 = min(n_updates2, len(rewards2))

        mab1.update(actions=[action_id2] * n_updates1, rewards=rewards1[:n_updates1])
        mab2.update(actions=[action_id2] * n_updates2, rewards=rewards2[:n_updates2])

        merged = _merge_mabs(mab1, mab2)

        # Result should only have actions from mab2 (template)
        assert set(merged.actions.keys()) == {action_id2}
        # action_id2 should have learned state from mab1 (not mab2)
        assert merged.actions[action_id2].n_successes == 1 + sum(rewards1[:n_updates1])
        assert merged.actions[action_id2].n_failures == 1 + n_updates1 - sum(rewards1[:n_updates1])


class TestEditModelOnTheFly:
    """Test suite for edit_model_on_the_fly function."""

    @given(
        action_ids1=action_ids_strategy,
        action_ids2=action_ids_strategy,
    )
    def test_edit_uses_new_as_template(self, action_ids1: set, action_ids2: set) -> None:
        """Test that edit_model_on_the_fly uses new_mab as template."""
        # Ensure no overlap
        action_ids2 = {f"b_{aid}" for aid in action_ids2}

        current = SmabBernoulli.cold_start(action_ids=action_ids1, strategy=ClassicBandit())
        new = SmabBernoulli.cold_start(action_ids=action_ids2, strategy=ClassicBandit())

        merged = edit_model_on_the_fly(current, new)

        # Result should only have actions from new_mab (template)
        assert len(merged.actions) == len(action_ids2)
        assert set(merged.actions.keys()) == action_ids2

    @given(
        action_ids1=action_ids_strategy,
        action_ids2=action_ids_strategy,
        n_features=n_features_strategy,
        n_iterations=st.integers(min_value=1, max_value=10),
    )
    def test_edit_uses_new_config(self, action_ids1: set, action_ids2: set, n_features: int, n_iterations: int) -> None:
        """Test that edit_model_on_the_fly uses new_mab's configuration."""
        # Ensure no overlap
        action_ids2 = {f"b_{aid}" for aid in action_ids2}

        current = CmabBernoulli.cold_start(
            action_ids=action_ids1,
            n_features=n_features,
            strategy=ClassicBandit(),
            update_kwargs={"num_steps": n_iterations},
        )
        new = CmabBernoulli.cold_start(
            action_ids=action_ids2,
            n_features=n_features,
            strategy=ClassicBandit(),
            update_kwargs={"num_steps": n_iterations},
        )

        merged = edit_model_on_the_fly(current, new)

        # Result should only have actions from new_mab with their configuration
        assert set(merged.actions.keys()) == action_ids2
        for action_id in action_ids2:
            assert merged.actions[action_id].update_kwargs.num_steps == n_iterations

    @given(
        action_ids1=action_ids_strategy,
        action_ids2=action_ids_strategy,
    )
    def test_edit_uses_new_as_template_simple(self, action_ids1: set, action_ids2: set) -> None:
        """Test that edit_model_on_the_fly uses new_mab as template."""
        # Ensure no overlap
        action_ids2 = {f"b_{aid}" for aid in action_ids2}

        current = SmabBernoulli.cold_start(action_ids=action_ids1, strategy=ClassicBandit())
        new = SmabBernoulli.cold_start(action_ids=action_ids2, strategy=ClassicBandit())

        merged = edit_model_on_the_fly(current, new)

        # Result should only have actions from new_mab (template)
        assert len(merged.actions) == len(action_ids2)
        assert set(merged.actions.keys()) == action_ids2

    @given(
        action_id1=single_action_id_strategy,
        action_id2=single_action_id_strategy,
        n_updates=st.integers(min_value=1, max_value=10),
        rewards=st.lists(st.integers(min_value=0, max_value=1), min_size=1, max_size=5),
    )
    def test_edit_preserves_learned_state(
        self, action_id1: str, action_id2: str, n_updates: int, rewards: list
    ) -> None:
        """Test that learned state is preserved during edit for overlapping actions."""
        # Ensure distinct action IDs
        if action_id1 == action_id2:
            action_id2 = f"b_{action_id2}"

        # Create MABs with one overlapping action
        current = SmabBernoulli.cold_start(action_ids={action_id1, action_id2}, strategy=ClassicBandit())
        new = SmabBernoulli.cold_start(action_ids={action_id1}, strategy=ClassicBandit())

        # Train current (use limited updates to match rewards list size)
        n_updates = min(n_updates, len(rewards))
        current.update(actions=[action_id1] * n_updates, rewards=rewards[:n_updates])

        merged = edit_model_on_the_fly(current, new)

        # Result should only have actions from new (template)
        assert set(merged.actions.keys()) == {action_id1}
        # action_id1 should have learned state from current
        assert merged.actions[action_id1].n_successes == 1 + sum(rewards[:n_updates])
        assert merged.actions[action_id1].n_failures == 1 + n_updates - sum(rewards[:n_updates])

    @given(
        action_id1=single_action_id_strategy,
        action_id2=single_action_id_strategy,
        n_features=n_features_strategy,
    )
    def test_edit_incompatible_raises(self, action_id1: str, action_id2: str, n_features: int) -> None:
        """Test that editing incompatible MABs raises error."""
        current = SmabBernoulli.cold_start(action_ids={action_id1}, strategy=ClassicBandit())
        new = CmabBernoulli.cold_start(action_ids={action_id2}, n_features=n_features, strategy=ClassicBandit())

        with pytest.raises(TypeError, match="Cannot merge MABs"):
            edit_model_on_the_fly(current, new)

    @given(
        action_id1=single_action_id_strategy,
        action_id2=single_action_id_strategy,
        cost=cost_strategy,
        subsidy_factor=subsidy_factor_strategy,
    )
    def test_edit_cc_to_standard_allowed(
        self, action_id1: str, action_id2: str, cost: float, subsidy_factor: float
    ) -> None:
        """Test that changing CC model to standard (non-CC) and vice versa is allowed."""
        current_cc = SmabBernoulliCC.cold_start(
            action_ids_cost={action_id1: cost}, strategy=CostControlBandit(subsidy_factor=subsidy_factor)
        )
        current_std = SmabBernoulli.cold_start(action_ids={action_id2}, strategy=ClassicBandit())

        # CC → non-CC: result is SmabBernoulli (new_mab is the template)
        result = edit_model_on_the_fly(current_cc, current_std)
        assert isinstance(result, SmabBernoulli)

        # non-CC → CC: result is SmabBernoulliCC (new_mab is the template)
        result_rev = edit_model_on_the_fly(current_std, current_cc)
        assert isinstance(result_rev, SmabBernoulliCC)


class TestIntegration:
    """Integration tests for transfer learning workflows."""

    @given(
        old_action=single_action_id_strategy,
        new_action=single_action_id_strategy,
        n_updates=st.integers(min_value=1, max_value=10),
        rewards=st.lists(st.integers(min_value=0, max_value=1), min_size=5, max_size=30),
    )
    def test_transfer_learning_workflow(self, old_action: str, new_action: str, n_updates: int, rewards: list) -> None:
        """Test a complete transfer learning workflow with overlapping action."""
        # Ensure distinct action IDs
        if old_action == new_action:
            new_action = f"new_{new_action}"

        # Create source MAB and train it
        source = SmabBernoulli.cold_start(action_ids={old_action, new_action}, strategy=ClassicBandit())
        n_updates = min(n_updates, len(rewards))
        source.update(actions=[old_action] * n_updates, rewards=rewards[:n_updates])

        # Create target MAB with overlapping action and one new action
        target = SmabBernoulli.cold_start(action_ids={old_action}, strategy=ClassicBandit())

        # Merge using target as template
        combined = _merge_mabs(source, target)

        # Result should only have actions from target (template)
        assert set(combined.actions.keys()) == {old_action}
        # old_action should have learned state from source
        assert combined.actions[old_action].n_successes == 1 + sum(rewards[:n_updates])
        assert combined.actions[old_action].n_failures == 1 + n_updates - sum(rewards[:n_updates])

    @given(
        action_ids=action_ids_strategy.filter(lambda x: len(x) >= 2),
        n_features=n_features_strategy,
        n_initial=st.integers(min_value=1, max_value=10),
        n_updated=st.integers(min_value=11, max_value=20),
        learning_rate=st.floats(min_value=0.0001, max_value=0.01),
    )
    def test_hyperparameter_tuning_workflow(
        self,
        action_ids: set,
        n_features: int,
        n_initial: int,
        n_updated: int,
        learning_rate: float,
    ) -> None:
        """Test using transfer learning for hyperparameter tuning."""
        # Create MAB with initial hyperparameters
        mab = CmabBernoulli.cold_start(
            action_ids=action_ids,
            n_features=n_features,
            strategy=ClassicBandit(),
            update_kwargs={"num_steps": n_initial},
        )

        # Create new MAB with updated hyperparameters
        new_mab = CmabBernoulli.cold_start(
            action_ids=action_ids,
            n_features=n_features,
            strategy=ClassicBandit(),
            update_kwargs={"num_steps": n_updated, "optimizer_kwargs": {"step_size": learning_rate}},
        )

        # Use edit_model_on_the_fly to merge (preserves learned state, updates config)
        tuned_mab = edit_model_on_the_fly(mab, new_mab)

        # Verify hyperparameters updated
        for action in tuned_mab.actions.values():
            assert action.update_kwargs.num_steps == n_updated
            assert action.update_kwargs.optimizer_kwargs["step_size"] == learning_rate

    @given(
        n_actions_per_exp=st.lists(st.integers(min_value=1, max_value=3), min_size=3, max_size=3),
    )
    def test_model_consolidation_workflow(self, n_actions_per_exp: list) -> None:
        """Test updating action set while preserving learned state."""
        # Create an initial experiment with some actions
        initial_actions = {f"exp1_a{i}" for i in range(n_actions_per_exp[0])}

        current = SmabBernoulli.cold_start(action_ids=initial_actions, strategy=ClassicBandit())

        # Train one action
        if initial_actions:
            trained_action = next(iter(initial_actions))
            current.update(actions=[trained_action], rewards=[1])

        # Create new template with some overlapping and some new actions
        new_actions = {f"exp1_a{i}" for i in range(min(1, n_actions_per_exp[0]))}  # Keep at least one
        new_actions.update({f"exp2_a{i}" for i in range(n_actions_per_exp[1])})  # Add new ones

        new_template = SmabBernoulli.cold_start(action_ids=new_actions, strategy=ClassicBandit())

        # Update action set using new template
        updated = _merge_mabs(current, new_template)

        # Result should only have actions from new_template
        assert set(updated.actions.keys()) == new_actions

        # If there was overlap, learned state should be preserved
        overlap = initial_actions & new_actions
        if overlap and trained_action in overlap:
            assert updated.actions[trained_action].n_successes == 2  # 1 (cold start) + 1 (update)


class TestModelCompatibilityValidation:
    """Test suite for model compatibility validation during transfer learning."""

    @pytest.mark.parametrize(
        "key,val1,val2",
        [(k, v[0], v[1]) for k, v in _BNN_STRUCTURAL_KEY_VALUES.items()],
    )
    @pytest.mark.parametrize("kind", ["bernoulli", "quantitative"])
    def test_transfer_structural_key_mismatch_raises_error(
        self,
        key: str,
        val1: Any,
        val2: Any,
        kind: str,
        make_calibrating_cmab: Callable[..., CalibrationCmab],
        action_id: str = _ACTION_ID,
        n_features: int = _N_FEATURES,
    ) -> None:
        """Structural mismatches in standard and nested quantitative BNNs prevent weight transfer."""
        current, template = [
            make_calibrating_cmab(kind, action_ids={action_id}, n_features=n_features, **{key: value})
            for value in (val1, val2)
        ]
        with pytest.raises(ValueError, match=key):
            edit_model_on_the_fly(current, template)

    # No extendable keys remain (the BNN is VI-only), so there is no extendable-key-change case to test.

    def test_transfer_dist_type_change_allowed(self) -> None:
        """Test that changing distribution type (StudentT vs Normal) is allowed."""
        current = CmabBernoulli.cold_start(
            action_ids={_ACTION_ID}, n_features=_N_FEATURES, dist_type="studentt", strategy=ClassicBandit()
        )
        template = CmabBernoulli.cold_start(
            action_ids={_ACTION_ID}, n_features=_N_FEATURES, dist_type="normal", strategy=ClassicBandit()
        )
        result = edit_model_on_the_fly(current, template)
        assert set(result.actions.keys()) == {_ACTION_ID}

    def test_transfer_hidden_dims_change_allowed(self) -> None:
        """Test that changing hidden layer dimensions is allowed (shape is not a structural constraint)."""
        current = CmabBernoulli.cold_start(
            action_ids={_ACTION_ID}, n_features=_N_FEATURES, hidden_dim_list=[16], strategy=ClassicBandit()
        )
        template = CmabBernoulli.cold_start(
            action_ids={_ACTION_ID}, n_features=_N_FEATURES, hidden_dim_list=[32], strategy=ClassicBandit()
        )
        result = edit_model_on_the_fly(current, template)
        assert _ACTION_ID in result.actions

    def test_transfer_valid_same_structure_succeeds(self) -> None:
        """Test that transfer with same structure succeeds without error."""
        action_ids = {_ACTION_ID, "a2"}
        shared_kwargs = dict(n_features=_N_FEATURES, activation="relu", hidden_dim_list=[16], strategy=ClassicBandit())
        current = CmabBernoulli.cold_start(action_ids=action_ids, **shared_kwargs)
        template = CmabBernoulli.cold_start(action_ids=action_ids, **shared_kwargs)
        result = edit_model_on_the_fly(current, template)
        assert action_ids.issubset(result.actions)

    @pytest.mark.parametrize("kind", ["bernoulli", "quantitative"])
    def test_transfer_update_kwargs_change_allowed(
        self,
        kind: str,
        make_calibrating_cmab: Callable[..., CalibrationCmab],
        action_id: str = _ACTION_ID,
        n_initial: int = 50,
        n_updated: int = 200,
    ) -> None:
        """Standard and nested quantitative BNNs adopt the template's training settings without changing the source."""
        current = make_calibrating_cmab(kind, update_kwargs=dict(num_steps=n_initial))
        template = make_calibrating_cmab(kind, update_kwargs=dict(num_steps=n_updated))
        result = edit_model_on_the_fly(current, template)
        assert all(model.update_kwargs.num_steps == n_updated for model in _calibration_models(result, action_id))
        assert all(model.update_kwargs.num_steps == n_initial for model in _calibration_models(current, action_id))

    def test_quantitative_dimension_mismatch_prevents_expansion(self) -> None:
        """Quantity columns must stay aligned when adding context features."""
        current = CmabBernoulli(
            actions={_ACTION_ID: QuantitativeBayesianNeuralNetwork.cold_start(dimension=1, n_features=2)}
        )
        template = CmabBernoulli(
            actions={_ACTION_ID: QuantitativeBayesianNeuralNetwork.cold_start(dimension=2, n_features=3)}
        )
        with pytest.raises(ValueError, match="quantity dimension mismatch"):
            edit_model_on_the_fly(current, template)

    def test_quantitative_model_type_mismatch_prevents_expansion(self) -> None:
        """The expansion helper checks target types before unwrapping its BNN."""
        current = CmabBernoulli(actions={_ACTION_ID: QuantitativeBayesianNeuralNetwork.cold_start(n_features=2)})
        template = CmabBernoulli.cold_start(action_ids={_ACTION_ID}, n_features=3)
        with pytest.raises(TypeError, match="model type mismatch"):
            _expand_with_template_weights(current, template)

    @pytest.mark.parametrize("mab_kind", ["smab", "cmab"])
    @pytest.mark.parametrize(
        "src_spec,tgt_spec",
        [
            (("q1",), ("q1", "a1")),
            (("q1", "a1"), ("q1",)),
            (("a1",), ("a1", "q1")),
            (("q1",), ("a1",)),
        ],
    )
    def test_mixed_quantitative_and_standard_arm_transitions(
        self,
        mab_kind: str,
        src_spec: Tuple[str, ...],
        tgt_spec: Tuple[str, ...],
    ) -> None:
        """Adding, removing, or replacing standard/quantitative arms succeeds when overlapping arms keep their type."""

        def _make_mab(spec: Tuple[str, ...], n_features: int, seed: int) -> BaseMab:
            std_ids = {a for a in spec if a.startswith("a")}
            quant_ids = {a for a in spec if a.startswith("q")}
            kwargs: Dict[str, Any] = {"action_ids": std_ids, "quantitative_action_ids": quant_ids}
            if quant_ids:
                kwargs["dimension"] = 1
            if mab_kind == "smab":
                return SmabBernoulli.cold_start(**kwargs)
            kwargs["n_features"] = n_features
            kwargs["random_seed"] = seed
            if std_ids:
                kwargs["update_kwargs"] = {"num_steps": 1}
            if quant_ids:
                kwargs["base_model_cold_start_kwargs"] = {"update_kwargs": {"num_steps": 1}}
            return CmabBernoulli.cold_start(**kwargs)

        src_std = {a for a in src_spec if a.startswith("a")}
        src_quant = {a for a in src_spec if a.startswith("q")}
        tgt_std = {a for a in tgt_spec if a.startswith("a")}
        tgt_quant = {a for a in tgt_spec if a.startswith("q")}

        current = _make_mab(src_spec, n_features=2, seed=0)
        if mab_kind == "smab":
            if "q1" in src_quant:
                current.update(actions=["q1"], rewards=[1], quantities=[[0.5]])
            if "a1" in src_std:
                current.update(actions=["a1"], rewards=[1], quantities=[None])
        else:
            if "q1" in src_quant:
                current.update(context=np.ones((1, 2)), actions=["q1"], rewards=[1], quantities=[[0.5]])
            if "a1" in src_std:
                current.update(context=np.ones((1, 2)), actions=["a1"], rewards=[1], quantities=[None])
        # Also exercise feature growth on CMAB while changing the quantitative/standard arm mix.
        template = _make_mab(tgt_spec, n_features=3, seed=1)

        merged = edit_model_on_the_fly(current, template)
        assert set(merged.actions.keys()) == set(tgt_spec)
        for aid in tgt_quant:
            assert isinstance(merged.actions[aid], QuantitativeModel)
        for aid in tgt_std:
            assert not isinstance(merged.actions[aid], QuantitativeModel)
        if mab_kind == "smab" and "a1" in src_std and "a1" in tgt_std:
            assert merged.actions["a1"].n_successes == 2
        if mab_kind == "cmab" and "q1" in src_quant and "q1" in tgt_quant:
            assert merged.actions["q1"].bnn.feature_config.n_features == 4  # 3 context + 1 quantity

    @pytest.mark.parametrize("mab_kind", ["smab", "cmab"])
    @pytest.mark.parametrize("src_is_quant", [True, False])
    def test_overlapping_quantitative_standard_mismatch_raises(self, mab_kind: str, src_is_quant: bool) -> None:
        """Changing an overlapping arm between quantitative and standard raises TypeError in both directions."""

        def _make_single(is_quant: bool, n_features: int) -> BaseMab:
            kwargs: Dict[str, Any] = (
                {"quantitative_action_ids": {_ACTION_ID}, "dimension": 1} if is_quant else {"action_ids": {_ACTION_ID}}
            )
            if mab_kind == "smab":
                return SmabBernoulli.cold_start(**kwargs)
            return CmabBernoulli.cold_start(n_features=n_features, **kwargs)

        current = _make_single(src_is_quant, n_features=2)
        template = _make_single(not src_is_quant, n_features=3)
        with pytest.raises(TypeError, match="model type mismatch"):
            edit_model_on_the_fly(current, template)

    def test_transfer_beta_models_no_validation(self) -> None:
        """Test that Beta models skip structural validation."""
        current = SmabBernoulli.cold_start(action_ids={_ACTION_ID, "a2"}, strategy=ClassicBandit())
        current.update(actions=[_ACTION_ID], rewards=[1])
        template = SmabBernoulli.cold_start(action_ids={_ACTION_ID, "a3"}, strategy=ClassicBandit())
        result = edit_model_on_the_fly(current, template)
        assert set(result.actions.keys()) == {_ACTION_ID, "a3"}
        assert result.actions[_ACTION_ID].n_successes == 2

    def test_transfer_mo_validates_all_objectives(self) -> None:
        """Test that multi-objective models validate each objective separately."""
        val1, val2 = _BNN_STRUCTURAL_KEY_VALUES["activation"]
        current = CmabBernoulliMO.cold_start(
            action_ids={_ACTION_ID},
            n_features=_N_FEATURES,
            n_objectives=2,
            activation=val1,
            strategy=MultiObjectiveBandit(),
        )
        template = CmabBernoulliMO.cold_start(
            action_ids={_ACTION_ID},
            n_features=_N_FEATURES,
            n_objectives=2,
            activation=val2,
            strategy=MultiObjectiveBandit(),
        )
        with pytest.raises(ValueError, match="activation"):
            edit_model_on_the_fly(current, template)

    def test_transfer_mo_objective_count_mismatch_raises_error(self) -> None:
        """Test that changing number of objectives raises ValueError."""
        shared_kwargs = dict(n_features=_N_FEATURES, strategy=MultiObjectiveBandit())
        current = CmabBernoulliMO.cold_start(action_ids={_ACTION_ID}, n_objectives=2, **shared_kwargs)
        template = CmabBernoulliMO.cold_start(action_ids={_ACTION_ID}, n_objectives=3, **shared_kwargs)
        with pytest.raises(ValueError, match="number of objectives mismatch"):
            edit_model_on_the_fly(current, template)

    @given(n_objectives_current=n_objectives_strategy, n_objectives_template=n_objectives_strategy)
    def test_smab_mo_objective_count_mismatch_raises_error(
        self, n_objectives_current: int, n_objectives_template: int
    ) -> None:
        """Test that merging SmabBernoulliMO with different number of objectives raises ValueError."""
        assume(n_objectives_current != n_objectives_template)
        current = SmabBernoulliMO.cold_start(
            action_ids={_ACTION_ID}, n_objectives=n_objectives_current, strategy=MultiObjectiveBandit()
        )
        template = SmabBernoulliMO.cold_start(
            action_ids={_ACTION_ID}, n_objectives=n_objectives_template, strategy=MultiObjectiveBandit()
        )
        with pytest.raises(ValueError, match="number of objectives mismatch"):
            edit_model_on_the_fly(current, template)

    def test_transfer_multiple_actions_validates_each(self) -> None:
        """Test that validation applies to each overlapping action independently."""
        val1, val2 = _BNN_STRUCTURAL_KEY_VALUES["activation"]
        action_ids = {_ACTION_ID, "a2"}
        current = CmabBernoulli.cold_start(
            action_ids=action_ids, n_features=_N_FEATURES, activation=val1, strategy=ClassicBandit()
        )
        template = CmabBernoulli.cold_start(
            action_ids=action_ids, n_features=_N_FEATURES, activation=val2, strategy=ClassicBandit()
        )
        with pytest.raises(ValueError, match="activation"):
            edit_model_on_the_fly(current, template)

    def test_transfer_non_overlapping_actions_no_validation(self) -> None:
        """Test that non-overlapping actions don't trigger validation."""
        val1, val2 = _BNN_STRUCTURAL_KEY_VALUES["activation"]
        current = CmabBernoulli.cold_start(
            action_ids={_ACTION_ID}, n_features=_N_FEATURES, activation=val1, strategy=ClassicBandit()
        )
        template = CmabBernoulli.cold_start(
            action_ids={"a2"}, n_features=_N_FEATURES, activation=val2, strategy=ClassicBandit()
        )
        result = edit_model_on_the_fly(current, template)
        assert set(result.actions.keys()) == {"a2"}


# ---------------------------------------------------------------------------
# Strategies for hidden dim expansion tests
# ---------------------------------------------------------------------------
_hidden_dims_strategy = st.lists(st.integers(min_value=2, max_value=4), min_size=1, max_size=3)
_hidden_dim_multiplier_strategy = st.integers(min_value=2, max_value=4)
_extra_features_strategy = st.integers(min_value=1, max_value=4)


def _scaled_hidden(dims: List[int], factor: int) -> List[int]:
    """Return each dimension multiplied by factor."""
    return [d * factor for d in dims]


class TestHiddenDimExpansion:
    """Tests for expanding hidden layer dimensions via edit_model_on_the_fly."""

    # ------------------------------------------------------------------
    # Hidden dims only — no feature change
    # ------------------------------------------------------------------

    @given(
        current_hidden=_hidden_dims_strategy,
        factor=_hidden_dim_multiplier_strategy,
        action_id=single_action_id_strategy,
        n_features=n_features_strategy,
    )
    def test_hidden_dim_increase_only_so(
        self, current_hidden: List[int], factor: int, action_id: str, n_features: int
    ) -> None:
        """Increasing hidden dims with unchanged input features succeeds for SO CMAB."""
        new_hidden = _scaled_hidden(current_hidden, factor)
        current = CmabBernoulli.cold_start(
            action_ids={action_id}, n_features=n_features, hidden_dim_list=current_hidden, strategy=ClassicBandit()
        )
        template = CmabBernoulli.cold_start(
            action_ids={action_id}, n_features=n_features, hidden_dim_list=new_hidden, strategy=ClassicBandit()
        )
        result = edit_model_on_the_fly(current, template)
        assert result.actions[action_id].hidden_dim_list == new_hidden
        assert result.actions[action_id].input_dim == n_features

    @given(
        current_hidden=_hidden_dims_strategy,
        factor=_hidden_dim_multiplier_strategy,
        n_objectives=n_objectives_strategy,
        action_id=single_action_id_strategy,
        n_features=n_features_strategy,
    )
    def test_hidden_dim_increase_only_mo(
        self, current_hidden: List[int], factor: int, n_objectives: int, action_id: str, n_features: int
    ) -> None:
        """Increasing hidden dims with unchanged input features succeeds for MO CMAB."""
        new_hidden = _scaled_hidden(current_hidden, factor)
        current = CmabBernoulliMO.cold_start(
            action_ids={action_id},
            n_features=n_features,
            n_objectives=n_objectives,
            hidden_dim_list=current_hidden,
            strategy=MultiObjectiveBandit(),
        )
        template = CmabBernoulliMO.cold_start(
            action_ids={action_id},
            n_features=n_features,
            n_objectives=n_objectives,
            hidden_dim_list=new_hidden,
            strategy=MultiObjectiveBandit(),
        )
        result = edit_model_on_the_fly(current, template)
        for obj_model in result.actions[action_id].models:
            assert obj_model.hidden_dim_list == new_hidden
            assert obj_model.input_dim == n_features

    # ------------------------------------------------------------------
    # Features + hidden dims — combined expansion
    # ------------------------------------------------------------------

    @given(
        current_hidden=_hidden_dims_strategy,
        factor=_hidden_dim_multiplier_strategy,
        n_features=n_features_strategy,
        extra_features=_extra_features_strategy,
        action_id=single_action_id_strategy,
    )
    def test_features_and_hidden_dim_increase_combined_so(
        self,
        current_hidden: List[int],
        factor: int,
        n_features: int,
        extra_features: int,
        action_id: str,
    ) -> None:
        """Increasing both input features and hidden dims in a single pass succeeds for SO CMAB."""
        new_hidden = _scaled_hidden(current_hidden, factor)
        new_features = n_features + extra_features
        current = CmabBernoulli.cold_start(
            action_ids={action_id}, n_features=n_features, hidden_dim_list=current_hidden, strategy=ClassicBandit()
        )
        template = CmabBernoulli.cold_start(
            action_ids={action_id}, n_features=new_features, hidden_dim_list=new_hidden, strategy=ClassicBandit()
        )
        result = edit_model_on_the_fly(current, template)
        assert result.actions[action_id].hidden_dim_list == new_hidden
        assert result.actions[action_id].input_dim == new_features

    @given(
        current_hidden=_hidden_dims_strategy,
        factor=_hidden_dim_multiplier_strategy,
        n_features=n_features_strategy,
        extra_features=_extra_features_strategy,
        n_objectives=n_objectives_strategy,
        action_id=single_action_id_strategy,
    )
    def test_features_and_hidden_dim_increase_combined_mo(
        self,
        current_hidden: List[int],
        factor: int,
        n_features: int,
        extra_features: int,
        n_objectives: int,
        action_id: str,
    ) -> None:
        """Increasing both input features and hidden dims in a single pass succeeds for MO CMAB."""
        new_hidden = _scaled_hidden(current_hidden, factor)
        new_features = n_features + extra_features
        current = CmabBernoulliMO.cold_start(
            action_ids={action_id},
            n_features=n_features,
            n_objectives=n_objectives,
            hidden_dim_list=current_hidden,
            strategy=MultiObjectiveBandit(),
        )
        template = CmabBernoulliMO.cold_start(
            action_ids={action_id},
            n_features=new_features,
            n_objectives=n_objectives,
            hidden_dim_list=new_hidden,
            strategy=MultiObjectiveBandit(),
        )
        result = edit_model_on_the_fly(current, template)
        for obj_model in result.actions[action_id].models:
            assert obj_model.hidden_dim_list == new_hidden
            assert obj_model.input_dim == new_features

    # ------------------------------------------------------------------
    # Weight block preservation
    # ------------------------------------------------------------------

    @pytest.mark.parametrize(
        "current_hidden,new_hidden,n_features,extra_features",
        [
            ([8], [16], 4, 0),  # hidden only
            ([8], [16], 4, 3),  # both
            ([4, 4], [8, 8], 3, 2),  # multi-layer, both
        ],
    )
    def test_learned_weight_block_preserved_after_expansion(
        self,
        current_hidden: List[int],
        new_hidden: List[int],
        n_features: int,
        extra_features: int,
    ) -> None:
        """After expansion the top-left block of each layer's weight is unchanged."""
        new_features = n_features + extra_features
        current = CmabBernoulli.cold_start(
            action_ids={_ACTION_ID}, n_features=n_features, hidden_dim_list=current_hidden, strategy=ClassicBandit()
        )
        template = CmabBernoulli.cold_start(
            action_ids={_ACTION_ID}, n_features=new_features, hidden_dim_list=new_hidden, strategy=ClassicBandit()
        )
        result = edit_model_on_the_fly(current, template)

        current_state = json.loads(current.get_state()[1])
        result_state = json.loads(result.get_state()[1])
        current_layers = current_state["actions_manager"]["meta_model"]["actions"][_ACTION_ID]["model_params"][
            "bnn_layer_params"
        ]
        result_layers = result_state["actions_manager"]["meta_model"]["actions"][_ACTION_ID]["model_params"][
            "bnn_layer_params"
        ]

        assert len(current_layers) == len(result_layers), (
            f"Layer count changed after expansion: {len(current_layers)} -> {len(result_layers)}"
        )
        for layer_idx, (c_layer, r_layer) in enumerate(zip(current_layers, result_layers)):
            # Weight: top-left block [0:current_rows, 0:current_cols] must be unchanged
            for field_name, c_vals in c_layer["weight"].items():
                if isinstance(c_vals, list) and c_vals and isinstance(c_vals[0], list):
                    current_cols = len(c_vals[0])
                    r_vals = r_layer["weight"][field_name]
                    for row_idx, c_row in enumerate(c_vals):
                        assert r_vals[row_idx][:current_cols] == c_row, (
                            f"Layer {layer_idx} weight field '{field_name}' row {row_idx} "
                            "top-left block was modified during expansion"
                        )
            # Bias: first current_out elements must be unchanged
            for field_name, c_vals in c_layer["bias"].items():
                if isinstance(c_vals, list) and not (c_vals and isinstance(c_vals[0], list)):
                    r_vals = r_layer["bias"][field_name]
                    assert r_vals[: len(c_vals)] == c_vals, (
                        f"Layer {layer_idx} bias field '{field_name}' existing values were modified during expansion"
                    )

    # ------------------------------------------------------------------
    # Error cases
    # ------------------------------------------------------------------

    @pytest.mark.parametrize(
        "current_hidden,new_hidden",
        [
            ([32], [16]),
            ([16, 16], [8, 16]),
            ([16, 16], [16, 8]),
            ([64], [32]),
        ],
    )
    def test_hidden_dim_decrease_raises(self, current_hidden: List[int], new_hidden: List[int]) -> None:
        """Reducing any hidden layer dimension raises ValueError."""
        current = CmabBernoulli.cold_start(
            action_ids={_ACTION_ID}, n_features=_N_FEATURES, hidden_dim_list=current_hidden, strategy=ClassicBandit()
        )
        template = CmabBernoulli.cold_start(
            action_ids={_ACTION_ID}, n_features=_N_FEATURES, hidden_dim_list=new_hidden, strategy=ClassicBandit()
        )
        with pytest.raises(ValueError, match="Cannot reduce"):
            edit_model_on_the_fly(current, template)

    @pytest.mark.parametrize(
        "current_hidden,new_hidden",
        [
            ([8], [8, 8]),
            ([8, 8], [8]),
            ([8], [8, 8, 8]),
        ],
    )
    def test_different_layer_count_raises(self, current_hidden: List[int], new_hidden: List[int]) -> None:
        """Changing the number of hidden layers raises ValueError."""
        current = CmabBernoulli.cold_start(
            action_ids={_ACTION_ID}, n_features=_N_FEATURES, hidden_dim_list=current_hidden, strategy=ClassicBandit()
        )
        template = CmabBernoulli.cold_start(
            action_ids={_ACTION_ID}, n_features=_N_FEATURES, hidden_dim_list=new_hidden, strategy=ClassicBandit()
        )
        with pytest.raises(ValueError, match="number of hidden layers"):
            edit_model_on_the_fly(current, template)

    @pytest.mark.parametrize(
        "current_hidden,new_hidden",
        [
            ([32], [16]),
            ([16, 8], [8, 4]),
        ],
    )
    def test_hidden_dim_decrease_mo_raises(self, current_hidden: List[int], new_hidden: List[int]) -> None:
        """Reducing hidden dims in a MO CMAB raises ValueError."""
        current = CmabBernoulliMO.cold_start(
            action_ids={_ACTION_ID},
            n_features=_N_FEATURES,
            n_objectives=2,
            hidden_dim_list=current_hidden,
            strategy=MultiObjectiveBandit(),
        )
        template = CmabBernoulliMO.cold_start(
            action_ids={_ACTION_ID},
            n_features=_N_FEATURES,
            n_objectives=2,
            hidden_dim_list=new_hidden,
            strategy=MultiObjectiveBandit(),
        )
        with pytest.raises(ValueError, match="Cannot reduce"):
            edit_model_on_the_fly(current, template)

    # ------------------------------------------------------------------
    # Non-overlapping actions: no validation triggered
    # ------------------------------------------------------------------

    @pytest.mark.parametrize(
        "current_hidden,new_hidden",
        [
            ([32], [16]),
            ([8], [8, 8]),
        ],
    )
    def test_incompatible_hidden_dims_non_overlapping_no_error(
        self, current_hidden: List[int], new_hidden: List[int]
    ) -> None:
        """Incompatible hidden dims on non-overlapping actions do not raise errors."""
        current = CmabBernoulli.cold_start(
            action_ids={_ACTION_ID}, n_features=_N_FEATURES, hidden_dim_list=current_hidden, strategy=ClassicBandit()
        )
        template = CmabBernoulli.cold_start(
            action_ids={"a2"}, n_features=_N_FEATURES, hidden_dim_list=new_hidden, strategy=ClassicBandit()
        )
        result = edit_model_on_the_fly(current, template)
        assert set(result.actions.keys()) == {"a2"}


def _cardinality_bands(stop: int = 25) -> Dict[int, List[int]]:
    """Cardinalities grouped by the embedding width ``cold_start`` assigns them.

    Derived from the rule rather than restating it: transfer refuses to change ``embedding_dim``, so
    growing a cardinality within one band is a transferable edit and crossing bands is not. Starts at 2
    because a one-level "categorical" is degenerate, and drawing it would spend a share of the growth
    examples on ``1 -> 2``; ``stop`` is far enough past several band boundaries to give distinct widths
    to cross.
    """
    bands: Dict[int, List[int]] = {}
    for cardinality in range(2, stop):
        bands.setdefault(BaseBayesianNeuralNetwork.default_categorical_embedding_dim(cardinality), []).append(
            cardinality
        )
    return bands


def _growable_dims(bands: Dict[int, List[int]]) -> List[int]:
    """The bands wide enough to draw a distinct (old < new) cardinality pair from.

    A plain function rather than a comprehension in the class body, which cannot see class-level names.
    """
    return [dim for dim in sorted(bands) if len(bands[dim]) >= 2]


class TestCategoricalFeatureExpansion:
    """Tests for categorical feature embedding expansion via edit_model_on_the_fly."""

    _cat_dim_bands = _cardinality_bands()
    _cat_growable_dims = _growable_dims(_cat_dim_bands)
    _cat_column = 2  # a valid column index given _N_FEATURES = 5
    _cat_old_cardinality = _cat_dim_bands[_cat_growable_dims[0]][0]
    # Sits in a different embedding_dim band from _cat_old_cardinality, so transfer must refuse it.
    _cat_incompatible_cardinality = _cat_dim_bands[_cat_growable_dims[-1]][-1]

    @st.composite
    def _compatible_grow_scenario(draw: st.DrawFn) -> Tuple[str, int, int, int, int]:
        """Draw (action_id, n_features, cat_col, old_cardinality, new_cardinality) with same embedding_dim."""
        action_id = draw(single_action_id_strategy)
        n_features = draw(st.integers(min_value=2, max_value=6))
        cat_col = draw(st.integers(min_value=0, max_value=n_features - 1))
        # Draw old < new from one embedding_dim band, so the width is preserved and transfer is allowed.
        bands = TestCategoricalFeatureExpansion._cat_dim_bands
        band = draw(st.sampled_from([bands[dim] for dim in TestCategoricalFeatureExpansion._cat_growable_dims]))
        old_index = draw(st.integers(min_value=0, max_value=len(band) - 2))
        new_index = draw(st.integers(min_value=old_index + 1, max_value=len(band) - 1))
        return action_id, n_features, cat_col, band[old_index], band[new_index]

    @st.composite
    def _add_cat_scenario(draw: st.DrawFn) -> Tuple[str, int, int, int]:
        """Draw (action_id, n_features, new_cat_col, new_cat_cardinality) for adding a new categorical."""
        action_id = draw(single_action_id_strategy)
        n_features = draw(st.integers(min_value=2, max_value=6))
        new_cat_col = draw(st.integers(min_value=0, max_value=n_features - 1))
        new_cat_cardinality = draw(st.integers(min_value=1, max_value=12))
        return action_id, n_features, new_cat_col, new_cat_cardinality

    @st.composite
    def _incompatible_cardinality_scenario(draw: st.DrawFn) -> Tuple[str, int, int, int, int]:
        """Draw (action_id, n_features, cat_col, old_cardinality, new_cardinality) with DIFFERENT embedding_dims."""
        action_id = draw(single_action_id_strategy)
        n_features = draw(st.integers(min_value=2, max_value=6))
        cat_col = draw(st.integers(min_value=0, max_value=n_features - 1))
        bands = TestCategoricalFeatureExpansion._cat_dim_bands
        dims = sorted(bands)
        dim_old = draw(st.sampled_from(dims))
        dim_new = draw(st.sampled_from(dims).filter(lambda d: d != dim_old))
        old_cardinality = draw(st.sampled_from(bands[dim_old]))
        new_cardinality = draw(st.sampled_from(bands[dim_new]))
        return action_id, n_features, cat_col, old_cardinality, new_cardinality

    # ------------------------------------------------------------------
    # Grow cardinality — same embedding_dim
    # ------------------------------------------------------------------

    @given(scenario=_compatible_grow_scenario())
    def test_grow_cardinality_embedding_shape_correct_so(self, scenario: Tuple[str, int, int, int, int]) -> None:
        """Grown cardinality produces an embedding of the correct shape for SO CMAB."""
        action_id, n_features, cat_col, old_cardinality, new_cardinality = scenario
        current = CmabBernoulli.cold_start(
            action_ids={action_id},
            n_features=n_features,
            categorical_features={cat_col: old_cardinality},
            strategy=ClassicBandit(),
        )
        template = CmabBernoulli.cold_start(
            action_ids={action_id},
            n_features=n_features,
            categorical_features={cat_col: new_cardinality},
            strategy=ClassicBandit(),
        )
        result = edit_model_on_the_fly(current, template)
        result_emb = result.actions[action_id].model_params.embedding_params.embeddings[0]
        expected_dim = BaseBayesianNeuralNetwork.default_categorical_embedding_dim(new_cardinality)
        assert result_emb.shape == (new_cardinality, expected_dim)

    @given(scenario=_compatible_grow_scenario(), n_objectives=n_objectives_strategy)
    def test_grow_cardinality_embedding_shape_correct_mo(
        self, scenario: Tuple[str, int, int, int, int], n_objectives: int
    ) -> None:
        """Grown cardinality produces an embedding of the correct shape for MO CMAB."""
        action_id, n_features, cat_col, old_cardinality, new_cardinality = scenario
        current = CmabBernoulliMO.cold_start(
            action_ids={action_id},
            n_features=n_features,
            n_objectives=n_objectives,
            categorical_features={cat_col: old_cardinality},
            strategy=MultiObjectiveBandit(),
        )
        template = CmabBernoulliMO.cold_start(
            action_ids={action_id},
            n_features=n_features,
            n_objectives=n_objectives,
            categorical_features={cat_col: new_cardinality},
            strategy=MultiObjectiveBandit(),
        )
        result = edit_model_on_the_fly(current, template)
        expected_dim = BaseBayesianNeuralNetwork.default_categorical_embedding_dim(new_cardinality)
        for obj_model in result.actions[action_id].models:
            result_emb = obj_model.model_params.embedding_params.embeddings[0]
            assert result_emb.shape == (new_cardinality, expected_dim)

    @given(scenario=_compatible_grow_scenario())
    def test_grow_cardinality_preserves_existing_rows(self, scenario: Tuple[str, int, int, int, int]) -> None:
        """Embedding rows for existing categories are preserved unchanged after cardinality grows."""
        action_id, n_features, cat_col, old_cardinality, new_cardinality = scenario
        current = CmabBernoulli.cold_start(
            action_ids={action_id},
            n_features=n_features,
            categorical_features={cat_col: old_cardinality},
            strategy=ClassicBandit(),
        )
        template = CmabBernoulli.cold_start(
            action_ids={action_id},
            n_features=n_features,
            categorical_features={cat_col: new_cardinality},
            strategy=ClassicBandit(),
        )
        current_emb = current.actions[action_id].model_params.embedding_params.embeddings[0]
        result = edit_model_on_the_fly(current, template)
        result_emb = result.actions[action_id].model_params.embedding_params.embeddings[0]
        assert result_emb.mu[:old_cardinality] == current_emb.mu
        assert result_emb.sigma[:old_cardinality] == current_emb.sigma

    @given(scenario=_compatible_grow_scenario())
    def test_grow_cardinality_new_rows_from_template(self, scenario: Tuple[str, int, int, int, int]) -> None:
        """Rows for new categories come from the template embedding."""
        action_id, n_features, cat_col, old_cardinality, new_cardinality = scenario
        current = CmabBernoulli.cold_start(
            action_ids={action_id},
            n_features=n_features,
            categorical_features={cat_col: old_cardinality},
            strategy=ClassicBandit(),
        )
        template = CmabBernoulli.cold_start(
            action_ids={action_id},
            n_features=n_features,
            categorical_features={cat_col: new_cardinality},
            strategy=ClassicBandit(),
        )
        template_emb = template.actions[action_id].model_params.embedding_params.embeddings[0]
        result = edit_model_on_the_fly(current, template)
        result_emb = result.actions[action_id].model_params.embedding_params.embeddings[0]
        assert result_emb.mu[old_cardinality:] == template_emb.mu[old_cardinality:]
        assert result_emb.sigma[old_cardinality:] == template_emb.sigma[old_cardinality:]

    @given(scenario=_compatible_grow_scenario())
    def test_grow_cardinality_feature_config_updated(self, scenario: Tuple[str, int, int, int, int]) -> None:
        """feature_config cardinality reflects the template's new cardinality."""
        action_id, n_features, cat_col, old_cardinality, new_cardinality = scenario
        current = CmabBernoulli.cold_start(
            action_ids={action_id},
            n_features=n_features,
            categorical_features={cat_col: old_cardinality},
            strategy=ClassicBandit(),
        )
        template = CmabBernoulli.cold_start(
            action_ids={action_id},
            n_features=n_features,
            categorical_features={cat_col: new_cardinality},
            strategy=ClassicBandit(),
        )
        result = edit_model_on_the_fly(current, template)
        cat_cfg = result.actions[action_id].feature_config.categorical_features_configs[0]
        assert cat_cfg.cardinality == new_cardinality
        assert cat_cfg.column_index == cat_col

    # ------------------------------------------------------------------
    # Add new categorical feature
    # ------------------------------------------------------------------

    @given(scenario=_add_cat_scenario())
    def test_add_new_categorical_embedding_created_so(self, scenario: Tuple[str, int, int, int]) -> None:
        """Adding a new categorical feature creates embedding_params where there were none for SO."""
        action_id, n_features, new_cat_col, new_cat_cardinality = scenario
        current = CmabBernoulli.cold_start(
            action_ids={action_id},
            n_features=n_features,
            strategy=ClassicBandit(),
        )
        template = CmabBernoulli.cold_start(
            action_ids={action_id},
            n_features=n_features,
            categorical_features={new_cat_col: new_cat_cardinality},
            strategy=ClassicBandit(),
        )
        assert current.actions[action_id].model_params.embedding_params is None
        result = edit_model_on_the_fly(current, template)
        assert result.actions[action_id].model_params.embedding_params is not None
        assert len(result.actions[action_id].model_params.embedding_params.embeddings) == 1

    @given(scenario=_add_cat_scenario(), n_objectives=n_objectives_strategy)
    def test_add_new_categorical_embedding_created_mo(
        self, scenario: Tuple[str, int, int, int], n_objectives: int
    ) -> None:
        """Adding a new categorical feature creates embedding_params for each objective in MO."""
        action_id, n_features, new_cat_col, new_cat_cardinality = scenario
        current = CmabBernoulliMO.cold_start(
            action_ids={action_id},
            n_features=n_features,
            n_objectives=n_objectives,
            strategy=MultiObjectiveBandit(),
        )
        template = CmabBernoulliMO.cold_start(
            action_ids={action_id},
            n_features=n_features,
            n_objectives=n_objectives,
            categorical_features={new_cat_col: new_cat_cardinality},
            strategy=MultiObjectiveBandit(),
        )
        for obj_model in current.actions[action_id].models:
            assert obj_model.model_params.embedding_params is None
        result = edit_model_on_the_fly(current, template)
        for obj_model in result.actions[action_id].models:
            assert obj_model.model_params.embedding_params is not None
            assert len(obj_model.model_params.embedding_params.embeddings) == 1

    @given(scenario=_add_cat_scenario())
    def test_add_new_categorical_embedding_values_from_template(self, scenario: Tuple[str, int, int, int]) -> None:
        """New categorical feature embedding values are copied exactly from the template."""
        action_id, n_features, new_cat_col, new_cat_cardinality = scenario
        current = CmabBernoulli.cold_start(
            action_ids={action_id},
            n_features=n_features,
            strategy=ClassicBandit(),
        )
        template = CmabBernoulli.cold_start(
            action_ids={action_id},
            n_features=n_features,
            categorical_features={new_cat_col: new_cat_cardinality},
            strategy=ClassicBandit(),
        )
        template_emb = template.actions[action_id].model_params.embedding_params.embeddings[0]
        result = edit_model_on_the_fly(current, template)
        result_emb = result.actions[action_id].model_params.embedding_params.embeddings[0]
        assert result_emb.mu == template_emb.mu
        assert result_emb.sigma == template_emb.sigma

    @given(scenario=_add_cat_scenario())
    def test_add_new_categorical_embedding_shape_correct(self, scenario: Tuple[str, int, int, int]) -> None:
        """New categorical embedding has shape (cardinality, embedding_dim)."""
        action_id, n_features, new_cat_col, new_cat_cardinality = scenario
        current = CmabBernoulli.cold_start(
            action_ids={action_id},
            n_features=n_features,
            strategy=ClassicBandit(),
        )
        template = CmabBernoulli.cold_start(
            action_ids={action_id},
            n_features=n_features,
            categorical_features={new_cat_col: new_cat_cardinality},
            strategy=ClassicBandit(),
        )
        result = edit_model_on_the_fly(current, template)
        result_emb = result.actions[action_id].model_params.embedding_params.embeddings[0]
        expected_dim = BaseBayesianNeuralNetwork.default_categorical_embedding_dim(new_cat_cardinality)
        assert result_emb.shape == (new_cat_cardinality, expected_dim)

    @given(
        action_id=single_action_id_strategy,
        n_features=n_features_strategy,
        new_cat_cardinality=st.integers(min_value=1, max_value=12),
        extra_features=st.integers(min_value=1, max_value=4),
    )
    def test_add_new_categorical_with_extra_n_features(
        self, action_id: str, n_features: int, new_cat_cardinality: int, extra_features: int
    ) -> None:
        """Adding a categorical when n_features also grows works: weight and embedding both expand."""
        new_n_features = n_features + extra_features
        new_cat_col = n_features  # first new column, valid index in the larger feature set
        current = CmabBernoulli.cold_start(
            action_ids={action_id},
            n_features=n_features,
            strategy=ClassicBandit(),
        )
        template = CmabBernoulli.cold_start(
            action_ids={action_id},
            n_features=new_n_features,
            categorical_features={new_cat_col: new_cat_cardinality},
            strategy=ClassicBandit(),
        )
        result = edit_model_on_the_fly(current, template)
        assert result.actions[action_id].input_dim == new_n_features
        assert result.actions[action_id].model_params.embedding_params is not None
        result_emb = result.actions[action_id].model_params.embedding_params.embeddings[0]
        expected_dim = BaseBayesianNeuralNetwork.default_categorical_embedding_dim(new_cat_cardinality)
        assert result_emb.shape == (new_cat_cardinality, expected_dim)

    # ------------------------------------------------------------------
    # Error cases
    # ------------------------------------------------------------------

    @given(scenario=_incompatible_cardinality_scenario())
    def test_embedding_dim_change_raises_value_error(self, scenario: Tuple[str, int, int, int, int]) -> None:
        """Changing embedding_dim (incompatible cardinalities on the same column) raises ValueError."""
        action_id, n_features, cat_col, old_cardinality, new_cardinality = scenario
        current = CmabBernoulli.cold_start(
            action_ids={action_id},
            n_features=n_features,
            categorical_features={cat_col: old_cardinality},
            strategy=ClassicBandit(),
        )
        template = CmabBernoulli.cold_start(
            action_ids={action_id},
            n_features=n_features,
            categorical_features={cat_col: new_cardinality},
            strategy=ClassicBandit(),
        )
        with pytest.raises(ValueError, match="embedding_dim"):
            edit_model_on_the_fly(current, template)

    @given(scenario=_incompatible_cardinality_scenario())
    def test_embedding_dim_change_raises_value_error_mo(self, scenario: Tuple[str, int, int, int, int]) -> None:
        """MO: changing embedding_dim on the same column raises ValueError through the MO loop."""
        action_id, n_features, cat_col, old_cardinality, new_cardinality = scenario
        current = CmabBernoulliMO.cold_start(
            action_ids={action_id},
            n_features=n_features,
            categorical_features={cat_col: old_cardinality},
            n_objectives=2,
            strategy=MultiObjectiveBandit(),
        )
        template = CmabBernoulliMO.cold_start(
            action_ids={action_id},
            n_features=n_features,
            categorical_features={cat_col: new_cardinality},
            n_objectives=2,
            strategy=MultiObjectiveBandit(),
        )
        with pytest.raises(ValueError, match="embedding_dim"):
            edit_model_on_the_fly(current, template)

    def test_template_embedding_dim_disagreement_keeps_deployed_width(self) -> None:
        """Same cardinality, disagreeing embedding_dim: the deployed width wins, no raise.

        This is what a stale/changed default-width rule looks like from transfer's point of view: the
        template recomputed a different width for a column whose cardinality hasn't actually changed.
        Since nothing about the real feature changed, the already-fitted model's own width must win --
        the template's is a re-derivation artifact, not a deliberate request to change architecture.
        Built by hand-editing a cold-started state (rather than two independently cold-started mabs,
        which can't disagree on embedding_dim at a fixed cardinality) to simulate that disagreement
        without depending on an actual code-level formula difference to reproduce it.
        """
        current = CmabBernoulli.cold_start(
            action_ids={_ACTION_ID},
            n_features=_N_FEATURES,
            categorical_features={self._cat_column: self._cat_old_cardinality},
            strategy=ClassicBandit(),
        )
        deployed_dim = current.actions[_ACTION_ID].feature_config.categorical_features_configs[0].embedding_dim
        template_state = copy.deepcopy(json.loads(current.get_state()[1]))
        action_state = template_state["actions_manager"]["meta_model"]["actions"][_ACTION_ID]
        action_state["feature_config"]["categorical_features_configs"][0]["embedding_dim"] = deployed_dim + 3
        for outer_key in ("embedding_params", "embedding_params_init"):
            for inner_key in ("embeddings", "embeddings_init"):
                emb = action_state["model_params"][outer_key][inner_key][0]
                n_rows = len(emb["mu"])
                for field_name in emb:
                    if field_name != "dist_type":
                        emb[field_name] = [[1.0] * (deployed_dim + 3) for _ in range(n_rows)]
        template = CmabBernoulli.from_state(json.dumps(template_state))

        result = edit_model_on_the_fly(current, template)

        result_cfg = result.actions[_ACTION_ID].feature_config.categorical_features_configs[0]
        assert result_cfg.embedding_dim == deployed_dim
        assert result_cfg.cardinality == self._cat_old_cardinality

    def test_non_overlapping_action_no_embedding_expansion(
        self,
        action_id: str = _ACTION_ID,
        n_features: int = _N_FEATURES,
        cat_col: int = _cat_column,
        old_cardinality: int = _cat_old_cardinality,
        incompatible_cardinality: int = _cat_incompatible_cardinality,
    ) -> None:
        """Incompatible categoricals on non-overlapping actions do not raise errors."""
        current = CmabBernoulli.cold_start(
            action_ids={action_id},
            n_features=n_features,
            categorical_features={cat_col: old_cardinality},
            strategy=ClassicBandit(),
        )
        template = CmabBernoulli.cold_start(
            action_ids={"a2"},
            n_features=n_features,
            categorical_features={cat_col: incompatible_cardinality},
            strategy=ClassicBandit(),
        )
        result = edit_model_on_the_fly(current, template)
        assert set(result.actions.keys()) == {"a2"}


# ---------------------------------------------------------------------------
# Gaussian (continuous-reward) cMAB
# ---------------------------------------------------------------------------
_GAUSSIAN_ACTION_IDS: Set[ActionId] = {"a1", "a2"}
_GAUSSIAN_NEW_ARM: ActionId = "a_new"
_GAUSSIAN_INFLATION_FACTOR = 2.5
_GAUSSIAN_INFLATION_SCOPE: PosteriorInflationScope = "last_layer"
_GAUSSIAN_RANDOM_SEED = 7
_GAUSSIAN_N_SAMPLES = 100
_GAUSSIAN_REWARD_OFFSET = 3.0
_GAUSSIAN_UPDATE_KWARGS: Dict[str, Any] = {"num_steps": 20}
_GAUSSIAN_STANDARDIZATIONS: Dict[str, Dict[str, Any]] = {
    "fixed": {"reward_loc": 0.0, "reward_scale": 1.0},
    "fitted": {"fit_reward_standardization": True},
}


@pytest.fixture(scope="module")
def make_cmab_gaussian() -> Callable[..., CmabGaussian]:
    """Factory: cold-starts a CmabGaussian with the given standardization mode ("fixed" or "fitted")."""

    def _factory(standardization: str) -> CmabGaussian:
        return CmabGaussian.cold_start(
            action_ids=_GAUSSIAN_ACTION_IDS,
            n_features=_N_FEATURES,
            update_kwargs=_GAUSSIAN_UPDATE_KWARGS,
            **_GAUSSIAN_STANDARDIZATIONS[standardization],
        )

    return _factory


def _update_with_continuous_rewards(
    mab: CmabGaussian, rng: np.random.Generator, n_samples: int = _GAUSSIAN_N_SAMPLES
) -> CmabGaussian:
    """One predict / update round with real-valued rewards away from 0 (so a fitted loc differs from 0)."""
    context = rng.normal(size=(n_samples, _N_FEATURES))
    actions, _, _ = mab.predict(context=context)
    rewards = (rng.normal(size=n_samples) + _GAUSSIAN_REWARD_OFFSET).tolist()
    mab.update(context=context, actions=actions, rewards=rewards)
    return mab


class TestGaussianTransfer:
    """Transfer learning for CmabGaussian: learned state, standardization mode and likelihood compatibility."""

    @pytest.mark.parametrize("standardization", list(_GAUSSIAN_STANDARDIZATIONS))
    def test_transfer_carries_learned_state(
        self,
        make_cmab_gaussian: Callable[..., CmabGaussian],
        rng: np.random.Generator,
        standardization: str,
    ) -> None:
        """Weights, standardization, noise posterior and counters are carried over to the template."""
        current = _update_with_continuous_rewards(make_cmab_gaussian(standardization), rng)
        result = edit_model_on_the_fly(current, make_cmab_gaussian(standardization))
        assert isinstance(result, CmabGaussian)
        for action_id, source in current.actions.items():
            transferred = result.actions[action_id]
            assert transferred.model_params == source.model_params
            assert (transferred.reward_loc, transferred.reward_scale) == (source.reward_loc, source.reward_scale)
            assert transferred.noise_log_sigma == source.noise_log_sigma
            assert transferred.n_observations == source.n_observations

    @pytest.mark.parametrize("source, template", [("fixed", "fitted"), ("fitted", "fixed")])
    def test_standardization_mode_change_raises(
        self,
        make_cmab_gaussian: Callable[..., CmabGaussian],
        rng: np.random.Generator,
        source: str,
        template: str,
    ) -> None:
        """Weights only mean something relative to their loc / scale, so the mode can't change across a transfer."""
        current = _update_with_continuous_rewards(make_cmab_gaussian(source), rng)
        with pytest.raises(ValueError, match="fit_reward_standardization"):
            edit_model_on_the_fly(current, make_cmab_gaussian(template))

    @pytest.mark.parametrize(
        "gaussian_is_source", [True, False], ids=["gaussian_to_bernoulli", "bernoulli_to_gaussian"]
    )
    def test_bernoulli_and_gaussian_cannot_be_merged(
        self,
        make_cmab_gaussian: Callable[..., CmabGaussian],
        gaussian_is_source: bool,
        action_ids: set = _GAUSSIAN_ACTION_IDS,
        n_features: int = _N_FEATURES,
    ) -> None:
        """Logit weights and mean-reward weights are not interchangeable: mixing likelihoods raises TypeError."""
        gaussian = make_cmab_gaussian("fixed")
        bernoulli = CmabBernoulli.cold_start(action_ids=action_ids, n_features=n_features, strategy=ClassicBandit())
        current, template = (gaussian, bernoulli) if gaussian_is_source else (bernoulli, gaussian)
        with pytest.raises(TypeError, match="reward type"):
            edit_model_on_the_fly(current, template)

    def test_transfer_updates_inflation_config_without_reinflating_trained_arms(
        self,
        make_cmab_gaussian: Callable[..., CmabGaussian],
        rng: np.random.Generator,
        existing_actions: Set[ActionId] = _GAUSSIAN_ACTION_IDS,
        new_arm: ActionId = _GAUSSIAN_NEW_ARM,
        inflation_factor: float = _GAUSSIAN_INFLATION_FACTOR,
        scope: PosteriorInflationScope = _GAUSSIAN_INFLATION_SCOPE,
        seed: int = _GAUSSIAN_RANDOM_SEED,
        n_features: int = _N_FEATURES,
        n_samples: int = _GAUSSIAN_N_SAMPLES,
        reward_offset: float = _GAUSSIAN_REWARD_OFFSET,
        update_kwargs: Dict[str, Any] = _GAUSSIAN_UPDATE_KWARGS,
        standardizations: Dict[str, Dict[str, Any]] = _GAUSSIAN_STANDARDIZATIONS,
    ) -> None:
        """Template inflation config transfers to all arms while only newly added cold arms inflate on first fit."""
        mode = next(iter(standardizations))
        all_actions = existing_actions | {new_arm}
        current = _update_with_continuous_rewards(make_cmab_gaussian(mode), rng)
        template_base = CmabGaussian.cold_start(
            action_ids=all_actions,
            n_features=n_features,
            update_kwargs=update_kwargs,
            random_seed=seed,
            **standardizations[mode],
        )
        template_inflated = CmabGaussian.cold_start(
            action_ids=all_actions,
            n_features=n_features,
            update_kwargs=update_kwargs,
            random_seed=seed,
            first_fit_inflation_factor=inflation_factor,
            first_fit_inflation_scope=scope,
            **standardizations[mode],
        )
        merged_base = edit_model_on_the_fly(copy.deepcopy(current), template_base)
        merged_inflated = edit_model_on_the_fly(copy.deepcopy(current), template_inflated)
        for arm_id in all_actions:
            assert merged_inflated.actions[arm_id].first_fit_inflation_factor == inflation_factor
            assert merged_inflated.actions[arm_id].first_fit_inflation_scope == scope

        arms_sorted = sorted(all_actions)
        context = rng.normal(size=(n_samples, n_features))
        actions = [arms_sorted[i % len(arms_sorted)] for i in range(n_samples)]
        rewards = (rng.normal(size=n_samples) + reward_offset).tolist()
        merged_base.update(context=context, actions=actions, rewards=rewards)
        merged_inflated.update(context=context, actions=actions, rewards=rewards)

        for arm_id in existing_actions:
            assert merged_inflated.actions[arm_id].model_params == merged_base.actions[arm_id].model_params
        merged_base.inflate_posterior(factor=inflation_factor, scope=scope, actions={new_arm})
        assert merged_inflated.actions[new_arm].model_params == merged_base.actions[new_arm].model_params


# ---------------------------------------------------------------------------
# bias_calibrated flag
# ---------------------------------------------------------------------------
_CALIBRATION_ACTION_IDS = {"a1", "a2"}
_CALIBRATION_N_SAMPLES = 40
_CALIBRATION_UPDATE_KWARGS: Dict[str, Any] = {"num_steps": 2}
_CALIBRATION_KINDS = ["bernoulli", "gaussian_fixed", "gaussian_fitted", "quantitative", "mo"]


def _calibration_models(mab: CalibrationCmab, action_id: str) -> List[BaseBayesianNeuralNetwork]:
    """Return the trainable BNNs of a standard, quantitative, or multi-objective arm."""
    model = mab.actions[action_id]
    if isinstance(model, BaseQuantitativeBayesianNeuralNetwork):
        return [model.bnn]
    if hasattr(model, "models"):
        return list(model.models)
    return [model]


@pytest.fixture(scope="module")
def make_calibrating_cmab() -> Callable[..., CalibrationCmab]:
    """Build fresh calibration templates for each supported BNN variant."""

    def make(
        kind: str,
        action_ids: set = _CALIBRATION_ACTION_IDS,
        calibrate_output_bias: bool = True,
        n_features: int = _N_FEATURES,
        n_objectives: int = 2,
        activation: str = "tanh",
        use_residual_connections: bool = False,
        update_kwargs: Dict[str, Any] = _CALIBRATION_UPDATE_KWARGS,
    ) -> CalibrationCmab:
        """Construct a fresh standard, Gaussian, quantitative, or multi-objective template."""
        bnn_kwargs = dict(
            update_kwargs=update_kwargs,
            activation=activation,
            use_residual_connections=use_residual_connections,
        )
        if kind == "quantitative":
            return CmabBernoulli(
                actions={
                    action_id: QuantitativeBayesianNeuralNetwork.cold_start(
                        n_features=n_features,
                        base_model_cold_start_kwargs=dict(
                            calibrate_output_bias=calibrate_output_bias,
                            **bnn_kwargs,
                        ),
                    )
                    for action_id in action_ids
                }
            )
        if kind == "mo":
            mab = CmabBernoulliMO.cold_start(
                action_ids=action_ids, n_features=n_features, n_objectives=n_objectives, **bnn_kwargs
            )
            for action_id in action_ids:
                for model in _calibration_models(mab, action_id):
                    model.calibrate_output_bias = calibrate_output_bias
            return mab
        common = dict(
            action_ids=action_ids,
            n_features=n_features,
            calibrate_output_bias=calibrate_output_bias,
            **bnn_kwargs,
        )
        if kind == "bernoulli":
            return CmabBernoulli.cold_start(**common)
        return CmabGaussian.cold_start(**common, **_GAUSSIAN_STANDARDIZATIONS[kind.removeprefix("gaussian_")])

    return make


def _calibration_batch(
    kind: str,
    rng: np.random.Generator,
    first_batch: bool,
    action_ids: set = _CALIBRATION_ACTION_IDS,
    n_features: int = _N_FEATURES,
    n_objectives: int = 2,
) -> Dict[str, Any]:
    """Cover every arm with mixed then all-one binary rewards, or Gaussian batches around opposite means."""
    actions = sorted(action_ids) * (_CALIBRATION_N_SAMPLES // len(action_ids))
    if kind.startswith("gaussian_"):
        rewards = rng.normal(5.0 if first_batch else -5.0, 1.0, len(actions)).tolist()
    else:
        rewards = rng.integers(0, 2, len(actions)).tolist() if first_batch else [1] * len(actions)
    batch = dict(context=rng.normal(size=(len(actions), n_features)), actions=actions, rewards=rewards)
    if kind == "quantitative":
        batch["quantities"] = rng.uniform(size=len(actions)).tolist()
    if kind == "mo":
        batch["rewards"] = [[reward] * n_objectives for reward in rewards]
    return batch


@pytest.fixture(scope="module")
def make_trained_calibration_cmab(
    make_calibrating_cmab: Callable[..., CalibrationCmab],
) -> Callable[..., CalibrationCmab]:
    """Cache real VI fits and give each test an independent copy of the trained model."""
    trained: Dict[Tuple[str, bool, int], CalibrationCmab] = {}

    def make(kind: str, calibrate_output_bias: bool = True, seed: int = 0) -> CalibrationCmab:
        """Return an independent trained model, fitting each configuration only once."""
        key = (kind, calibrate_output_bias, seed)
        if key not in trained:
            mab = make_calibrating_cmab(kind, calibrate_output_bias=calibrate_output_bias)
            mab.update(**_calibration_batch(kind, np.random.default_rng(seed), first_batch=True))
            trained[key] = mab
        return copy.deepcopy(trained[key])

    return make


class TestBiasCalibratedTransfer:
    """Transfers preserve learned biases while cold arms still initialize on their first update."""

    action_ids = _CALIBRATION_ACTION_IDS
    action_id = _ACTION_ID
    new_action_id = "a3"
    disabled_transitions = ("disabled", "disabled_updated")
    update_transition = "disabled_updated"
    output_layer = -1

    @pytest.mark.parametrize("kind", _CALIBRATION_KINDS)
    @pytest.mark.parametrize("source_calibration", [True, False])
    @pytest.mark.parametrize("template_calibration", [True, False])
    def test_flag_is_transferred(
        self,
        kind: str,
        source_calibration: bool,
        template_calibration: bool,
        make_calibrating_cmab: Callable[..., CalibrationCmab],
        make_trained_calibration_cmab: Callable[..., CalibrationCmab],
    ) -> None:
        """Reward history protects a trained bias even when calibration was disabled during training."""
        current = make_trained_calibration_cmab(kind, calibrate_output_bias=source_calibration)
        _, state = current.get_state()
        reloaded = type(current).from_state(state)
        template = make_calibrating_cmab(kind, calibrate_output_bias=template_calibration)
        merged = edit_model_on_the_fly(reloaded, template)

        for action_id in self.action_ids:
            for source, target in zip(_calibration_models(current, action_id), _calibration_models(merged, action_id)):
                assert target.bias_calibrated is template_calibration
                assert target.calibrate_output_bias is template_calibration
                assert target.model_params == source.model_params
                assert source.bias_calibrated is source_calibration

    @pytest.mark.parametrize("kind", _CALIBRATION_KINDS)
    @pytest.mark.parametrize("source_calibration", [True, False])
    @pytest.mark.parametrize("calibration_transition", ["enabled", "disabled", "disabled_updated"])
    def test_learned_bias_is_not_recalibrated_after_merge(
        self,
        kind: str,
        source_calibration: bool,
        calibration_transition: str,
        make_calibrating_cmab: Callable[..., CalibrationCmab],
        make_trained_calibration_cmab: Callable[..., CalibrationCmab],
        rng: np.random.Generator,
        monkeypatch: MonkeyPatch,
        calibration_method: str = "_calibrate_output_bias",
    ) -> None:
        """Serialization and calibration toggles cannot reinitialize a trained bias on the next real update."""
        current = make_trained_calibration_cmab(kind, calibrate_output_bias=source_calibration)
        if calibration_transition in self.disabled_transitions:
            current = edit_model_on_the_fly(current, make_calibrating_cmab(kind, calibrate_output_bias=False))
            if calibration_transition == self.update_transition:
                current.update(**_calibration_batch(kind, rng, first_batch=False))
        _, state = current.get_state()
        reloaded = type(current).from_state(state)
        merged = edit_model_on_the_fly(reloaded, make_calibrating_cmab(kind))
        models = [model for action_id in self.action_ids for model in _calibration_models(merged, action_id)]
        model_cls = type(next(iter(models)))
        original_calibrate = getattr(model_cls, calibration_method)
        calls: List[int] = []

        def check_calibrate(model: BaseBayesianNeuralNetwork, rewards: List[float]) -> None:
            """Check initialization leaves the current bias intact before VI optimization."""
            bias = copy.deepcopy(model.model_params.bnn_layer_params[self.output_layer].bias)
            original_calibrate(model, rewards)
            assert model.model_params.bnn_layer_params[self.output_layer].bias == bias
            calls.append(id(model))

        monkeypatch.setattr(model_cls, calibration_method, check_calibrate)
        merged.update(**_calibration_batch(kind, rng, first_batch=False))
        assert sorted(calls) == sorted(id(model) for model in models)

    @pytest.mark.parametrize("kind", _CALIBRATION_KINDS)
    @pytest.mark.parametrize("source_calibration", [True, False])
    def test_uncalibrated_source_calibrates_on_first_update(
        self,
        kind: str,
        source_calibration: bool,
        make_calibrating_cmab: Callable[..., CalibrationCmab],
        rng: np.random.Generator,
    ) -> None:
        """A cold source, even with calibration disabled, still initializes on its first real update."""
        current = make_calibrating_cmab(kind, calibrate_output_bias=source_calibration)
        merged = edit_model_on_the_fly(current, make_calibrating_cmab(kind))
        models = [model for action_id in self.action_ids for model in _calibration_models(merged, action_id)]
        assert not any(model.bias_calibrated for model in models)
        merged.update(**_calibration_batch(kind, rng, first_batch=True))
        assert all(model.bias_calibrated for model in models)

    @pytest.mark.parametrize("kind", _CALIBRATION_KINDS)
    def test_new_action_starts_uncalibrated(
        self,
        kind: str,
        make_calibrating_cmab: Callable[..., CalibrationCmab],
        make_trained_calibration_cmab: Callable[..., CalibrationCmab],
    ) -> None:
        """Only overlapping arms inherit learned state; added arms keep their cold calibration status."""
        current = make_trained_calibration_cmab(kind)
        merged = edit_model_on_the_fly(
            current, make_calibrating_cmab(kind, action_ids=self.action_ids | {self.new_action_id})
        )
        assert all(model.bias_calibrated for model in _calibration_models(merged, self.action_id))
        assert not any(model.bias_calibrated for model in _calibration_models(merged, self.new_action_id))

    @pytest.mark.parametrize("kind", _CALIBRATION_KINDS)
    def test_reset_after_merge_clears_flag(
        self,
        kind: str,
        make_calibrating_cmab: Callable[..., CalibrationCmab],
        make_trained_calibration_cmab: Callable[..., CalibrationCmab],
        rng: np.random.Generator,
    ) -> None:
        """Reset clears both calibration and reward history so the next merged update initializes again."""
        current = make_trained_calibration_cmab(kind)
        merged = edit_model_on_the_fly(current, make_calibrating_cmab(kind))
        for model in merged.actions.values():
            model.reset()
        merged = edit_model_on_the_fly(merged, make_calibrating_cmab(kind))
        models = [model for action_id in self.action_ids for model in _calibration_models(merged, action_id)]
        assert not any(model.bias_calibrated for model in models)
        merged.update(**_calibration_batch(kind, rng, first_batch=False))
        assert all(model.bias_calibrated for model in models)

    @pytest.mark.parametrize("model_cls", [BaseBayesianNeuralNetwork, GaussianBayesianNeuralNetwork])
    def test_bias_calibrated_is_declared_learned_state(
        self, model_cls: type, learned_key: str = "bias_calibrated", expected_count: int = 1
    ) -> None:
        """Each BNN declares the calibration flag exactly once among its accumulated learned keys."""
        assert model_cls.transfer_learned_keys.count(learned_key) == expected_count

    @pytest.mark.parametrize("source_calibration", [True, False])
    def test_flag_is_transferred_per_objective_for_mo(
        self,
        source_calibration: bool,
        make_calibrating_cmab: Callable[..., CalibrationCmab],
        make_trained_calibration_cmab: Callable[..., CalibrationCmab],
        kind: str = "mo",
        cold_objective: int = -1,
        expected_flags: Tuple[bool, ...] = (True, False),
    ) -> None:
        """A trained objective keeps its bias while a cold objective remains eligible for calibration."""
        current = make_trained_calibration_cmab(kind, calibrate_output_bias=source_calibration)
        for action_id in self.action_ids:
            _calibration_models(current, action_id)[cold_objective].reset()
        merged = edit_model_on_the_fly(current, make_calibrating_cmab(kind))
        for action_id in self.action_ids:
            assert tuple(model.bias_calibrated for model in _calibration_models(merged, action_id)) == expected_flags
            for source, target in zip(_calibration_models(current, action_id), _calibration_models(merged, action_id)):
                assert target.model_params == source.model_params

    @pytest.mark.parametrize("kind", _CALIBRATION_KINDS)
    def test_each_arm_calibrates_exactly_once_across_update_cycles(
        self,
        kind: str,
        make_calibrating_cmab: Callable[..., CalibrationCmab],
        rng: np.random.Generator,
        monkeypatch: MonkeyPatch,
        n_cycles: int = 4,
        calibration_method: str = "_calibrate_output_bias",
    ) -> None:
        """Repeated save, load, merge, and update cycles initialize each objective of each arm just once."""
        calibrated_models: List[Tuple[str, int]] = []
        mab = make_calibrating_cmab(kind)
        model_cls = type(next(iter(_calibration_models(mab, self.action_id))))
        original_calibrate = getattr(model_cls, calibration_method)

        def counting_calibrate(model: BaseBayesianNeuralNetwork, rewards: List[float]) -> None:
            """Record actual bias initialization independently for each arm and objective."""
            if not model.bias_calibrated and rewards:
                calibrated_models.append(arm_by_model[id(model)])
            original_calibrate(model, rewards)

        monkeypatch.setattr(model_cls, calibration_method, counting_calibrate)
        action_ids = self.action_ids
        expected = [
            (action_id, idx) for action_id in action_ids for idx, _ in enumerate(_calibration_models(mab, action_id))
        ]
        for cycle in range(n_cycles):
            if cycle:
                action_ids = self.action_ids | {self.new_action_id}
                _, state = mab.get_state()
                reloaded = type(mab).from_state(state)
                mab = edit_model_on_the_fly(reloaded, make_calibrating_cmab(kind, action_ids=action_ids))
            arm_by_model = {
                id(model): (action_id, idx)
                for action_id in action_ids
                for idx, model in enumerate(_calibration_models(mab, action_id))
            }
            mab.update(**_calibration_batch(kind, rng, first_batch=not cycle, action_ids=action_ids))
        expected.extend((self.new_action_id, idx) for idx, _ in enumerate(_calibration_models(mab, self.new_action_id)))
        assert sorted(calibrated_models) == sorted(expected)


# ---------------------------------------------------------------------------
# Shared-backbone transfer, residual connections, field coverage, & identity
# ---------------------------------------------------------------------------

_BACKBONE_STRUCTURAL_KEY_VALUES: Dict[str, Tuple[Any, Any]] = {
    "activation": ("relu", "tanh"),
    "hidden_dims": ([8], [8, 4]),
}

assert set(_BACKBONE_STRUCTURAL_KEY_VALUES) == set(MLPBackbone.transfer_structural_keys), (
    "_BACKBONE_STRUCTURAL_KEY_VALUES must cover exactly MLPBackbone.transfer_structural_keys. "
    f"Missing: {set(MLPBackbone.transfer_structural_keys) - set(_BACKBONE_STRUCTURAL_KEY_VALUES)}, "
    f"Extra: {set(_BACKBONE_STRUCTURAL_KEY_VALUES) - set(MLPBackbone.transfer_structural_keys)}"
)


class _BackboneTestHelper:
    """Utility class for constructing, training, and inspecting shared-backbone CMABs in transfer tests."""

    default_actions: Set[ActionId] = {"a1", "a2"}
    default_n_features: int = 5
    default_bb_hidden_dims: List[int] = [8, 4]
    default_embedding_dim: int = 4
    default_head_hidden_dims: List[int] = [4]
    default_activation: str = "gelu"
    default_l2_anchoring: float = 100.0
    default_n_samples: int = 16
    default_n_objectives: int = 2
    default_reward_loc: float = 1.5
    default_reward_scale: float = 2.0
    default_seed: int = 42
    default_update_kwargs: Dict[str, Any] = {
        "num_steps": 4,
        "batch_size": 8,
        "optimizer_kwargs": {"step_size": 5e-2},
    }

    @classmethod
    def make_context(
        cls,
        rng: np.random.Generator,
        n_samples: int,
        n_features: int,
        categorical_features: Optional[Dict[int, int]] = None,
    ) -> np.ndarray:
        """Generate a context matrix with valid integer codes on categorical columns."""
        context = rng.normal(size=(n_samples, n_features))
        if categorical_features:
            for col_idx, cardinality in categorical_features.items():
                context[:, col_idx] = rng.integers(0, cardinality, size=n_samples)
        return context

    @classmethod
    def make_cmab(
        cls,
        mab_cls: Type[BaseCmabBernoulli] = CmabBernoulli,
        *,
        action_ids: Optional[Set[ActionId]] = None,
        n_features: Optional[int] = None,
        backbone_hidden_dims: Optional[List[int]] = None,
        embedding_dim: Optional[int] = None,
        activation: Optional[str] = None,
        l2_anchoring: Optional[float] = None,
        lr: Optional[float] = None,
        head_hidden_dims: Optional[List[int]] = None,
        categorical_features: Optional[Dict[int, int]] = None,
        seed: Optional[int] = None,
        with_backbone: bool = True,
    ) -> BaseCmabBernoulli:
        """Build a cold-started CMAB with (or without) a shared MLPBackbone."""
        arms = cls.default_actions if action_ids is None else action_ids
        n_feat = cls.default_n_features if n_features is None else n_features
        emb_dim = cls.default_embedding_dim if embedding_dim is None else embedding_dim
        act = cls.default_activation if activation is None else activation
        rng_seed = cls.default_seed if seed is None else seed
        common: Dict[str, Any] = {
            "n_features": emb_dim if with_backbone else n_feat,
            "hidden_dim_list": list(cls.default_head_hidden_dims if head_hidden_dims is None else head_hidden_dims),
            "activation": act,
            "update_kwargs": copy.deepcopy(cls.default_update_kwargs),
            "random_seed": rng_seed,
        }
        if with_backbone:
            bb_kwargs: Dict[str, Any] = {
                "n_features": n_feat,
                "hidden_dims": list(
                    cls.default_bb_hidden_dims if backbone_hidden_dims is None else backbone_hidden_dims
                ),
                "embedding_dim": emb_dim,
                "activation": act,
                "l2_anchoring": cls.default_l2_anchoring if l2_anchoring is None else l2_anchoring,
                "random_seed": rng_seed,
            }
            if lr is not None:
                bb_kwargs["lr"] = lr
            if categorical_features:
                bb_kwargs["categorical_features"] = dict(categorical_features)
            common["backbone"] = MLPBackbone.cold_start(**bb_kwargs)
        elif categorical_features:
            common["categorical_features"] = dict(categorical_features)

        if mab_cls is CmabGaussian:
            return CmabGaussian.cold_start(
                action_ids=arms,
                reward_loc=cls.default_reward_loc,
                reward_scale=cls.default_reward_scale,
                **common,
            )
        if mab_cls is CmabBernoulliMO:
            return CmabBernoulliMO.cold_start(action_ids=arms, n_objectives=cls.default_n_objectives, **common)
        if mab_cls is CmabBernoulliMOCC:
            return CmabBernoulliMOCC.cold_start(
                action_ids_cost={aid: float(i + 1) for i, aid in enumerate(sorted(arms))},
                n_objectives=cls.default_n_objectives,
                **common,
            )
        if mab_cls is CmabBernoulliCC:
            return CmabBernoulliCC.cold_start(
                action_ids_cost={aid: float(i + 1) for i, aid in enumerate(sorted(arms))}, **common
            )
        if mab_cls is CmabBernoulliDP:
            return CmabBernoulliDP.cold_start(
                action_ids_price={aid: float(i + 1) for i, aid in enumerate(sorted(arms))}, **common
            )
        return mab_cls.cold_start(action_ids=arms, **common)

    @classmethod
    def train(cls, mab: BaseCmabBernoulli, rng: np.random.Generator) -> BaseCmabBernoulli:
        """Run one update pass so both backbone and per-arm heads move away from cold start."""
        bb = mab.actions_manager.meta_model.backbone
        cat_feats = bb.categorical_features if bb is not None else None
        context = cls.make_context(rng, cls.default_n_samples, mab.input_dim, categorical_features=cat_feats)
        arms_sorted = sorted(mab.actions.keys())
        actions = [arms_sorted[i % len(arms_sorted)] for i in range(cls.default_n_samples)]
        if isinstance(mab, CmabGaussian):
            rewards: Any = (cls.default_reward_loc + context[:, 0] + rng.normal(size=cls.default_n_samples)).tolist()
        elif isinstance(mab, (CmabBernoulliMO, CmabBernoulliMOCC)):
            rewards = rng.integers(0, 2, size=(cls.default_n_samples, cls.default_n_objectives)).tolist()
        else:
            rewards = rng.integers(0, 2, size=cls.default_n_samples).tolist()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mab.update(actions=actions, rewards=rewards, context=context)
        return mab

    @staticmethod
    def weight_distance(bb_a: MLPBackbone, bb_b: MLPBackbone) -> float:
        """Euclidean distance between two backbones' weight matrices."""
        return float(
            np.sqrt(
                sum(
                    np.sum((np.asarray(wa, dtype=np.float64) - np.asarray(wb, dtype=np.float64)) ** 2)
                    for wa, wb in zip(bb_a.weights, bb_b.weights)
                )
            )
        )


class _BnnForwardHelper:
    """Utility class for deterministic BNN randomization and posterior-mean forward evaluation."""

    param_scale: float = 0.5
    sigma_low: float = 0.1
    sigma_high: float = 0.9

    @classmethod
    def _randomize_bnn_state(cls, bnn_state: Dict[str, Any], rng: np.random.Generator) -> None:
        model_params = bnn_state["model_params"]
        for params_key in ("bnn_layer_params", "bnn_layer_params_init"):
            for layer in model_params.get(params_key, []):
                for var_name in (BaseBayesianNeuralNetwork.weight_var_name, BaseBayesianNeuralNetwork.bias_var_name):
                    dist = layer[var_name]
                    shape = np.asarray(dist["mu"]).shape
                    dist["mu"] = rng.normal(loc=0.0, scale=cls.param_scale, size=shape).tolist()
                    dist["sigma"] = rng.uniform(low=cls.sigma_low, high=cls.sigma_high, size=shape).tolist()
        for outer_key in ("embedding_params", "embedding_params_init"):
            ep = model_params.get(outer_key)
            if not ep:
                continue
            for inner_key in ("embeddings", "embeddings_init"):
                for emb in ep.get(inner_key, []):
                    shape = np.asarray(emb["mu"]).shape
                    emb["mu"] = rng.normal(loc=0.0, scale=cls.param_scale, size=shape).tolist()
                    emb["sigma"] = rng.uniform(low=cls.sigma_low, high=cls.sigma_high, size=shape).tolist()

    @classmethod
    def randomize_cmab(cls, cmab: BaseCmabBernoulli, seed: int) -> BaseCmabBernoulli:
        """Return a copy of ``cmab`` with deterministically randomized BNN weights, biases, and embeddings."""
        rng = np.random.default_rng(seed)
        state = json.loads(cmab.get_state()[1])
        for action_id, action_state in state["actions_manager"]["meta_model"]["actions"].items():
            action_model = cmab.actions[action_id]
            if isinstance(action_model, BaseModelMO):
                for obj_state in action_state["models"]:
                    cls._randomize_bnn_state(obj_state, rng)
            elif isinstance(action_model, BaseQuantitativeBayesianNeuralNetwork):
                cls._randomize_bnn_state(action_state["bnn"], rng)
            elif isinstance(action_model, BaseBayesianNeuralNetwork):
                cls._randomize_bnn_state(action_state, rng)
        return type(cmab).from_state(json.dumps(state))

    @staticmethod
    def forward_at_mean(bnn: BaseBayesianNeuralNetwork, context: np.ndarray) -> np.ndarray:
        """Evaluate ``bnn.forward_pass`` deterministically at posterior mean weights, biases, and embeddings."""
        n_samples = context.shape[0]
        sampled_weights = [
            (
                np.broadcast_to(np.asarray(layer.weight.mu, dtype=float), (n_samples, *layer.weight.shape)).copy(),
                np.broadcast_to(np.asarray(layer.bias.mu, dtype=float), (n_samples, *layer.bias.shape)).copy(),
            )
            for layer in bnn.model_params.bnn_layer_params
        ]
        sampled_embeddings: Optional[List[np.ndarray]] = None
        if bnn.model_params.embedding_params is not None and bnn.feature_config.categorical_features_configs:
            sampled_embeddings = [
                np.asarray(emb.mu, dtype=float)[context[:, cfg.column_index].astype(int)]
                for emb, cfg in zip(
                    bnn.model_params.embedding_params.embeddings,
                    bnn.feature_config.categorical_features_configs,
                )
            ]
        outputs = bnn.forward_pass(
            sampled_weights=sampled_weights,
            context=context,
            sampled_embeddings=sampled_embeddings,
        )
        return np.asarray([weighted_sum for _, weighted_sum in outputs], dtype=float)


class TestBackboneTransfer:
    """Tests for shared MLPBackbone preservation, config updates, expansion, and validation."""

    helper = _BackboneTestHelper
    alt_actions: Set[ActionId] = {"a1", "a3"}
    disjoint_actions: Set[ActionId] = {"a3", "a4"}
    cat_col: int = 1
    cat_cardinality: int = 3
    n_cycles: int = 3
    expanded_head_dims: List[int] = [6]
    atol: float = 1e-6

    @pytest.mark.parametrize(
        "mab_cls",
        [
            CmabBernoulli,
            CmabGaussian,
            CmabBernoulliMO,
            CmabBernoulliCC,
            CmabBernoulliDP,
            CmabBernoulliBAI,
            CmabBernoulliMOCC,
        ],
    )
    def test_backbone_weights_preserved_across_cmab_variants(
        self,
        mab_cls: Type[BaseCmabBernoulli],
        rng: np.random.Generator,
    ) -> None:
        """edit_model_on_the_fly preserves trained MLPBackbone weights/biases across all CMAB subclasses."""
        trained = self.helper.train(self.helper.make_cmab(mab_cls), rng)
        template = self.helper.make_cmab(mab_cls)
        assert (
            self.helper.weight_distance(
                trained.actions_manager.meta_model.backbone,
                template.actions_manager.meta_model.backbone,
            )
            > 0.0
        )

        merged = edit_model_on_the_fly(trained, template)
        src_bb = trained.actions_manager.meta_model.backbone
        mrg_bb = merged.actions_manager.meta_model.backbone
        assert mrg_bb.weights == src_bb.weights
        assert mrg_bb.biases == src_bb.biases
        assert json.loads(merged.get_state()[1]) == json.loads(trained.get_state()[1])

    @pytest.fixture(scope="class")
    def trained_num_cmab(self) -> CmabBernoulli:
        """Pre-trained pure-numerical shared-backbone CmabBernoulli shared across fast Hypothesis tests."""
        rng = np.random.default_rng(self.helper.default_seed)
        return self.helper.train(self.helper.make_cmab(CmabBernoulli), rng)

    @pytest.fixture(scope="class")
    def trained_cat_cmab(self) -> CmabBernoulli:
        """Pre-trained categorical shared-backbone CmabBernoulli shared across fast Hypothesis tests."""
        rng = np.random.default_rng(self.helper.default_seed)
        return self.helper.train(
            self.helper.make_cmab(CmabBernoulli, categorical_features={self.cat_col: self.cat_cardinality}),
            rng,
        )

    @given(
        new_l2=st.floats(min_value=1.0, max_value=1e4, allow_nan=False, allow_infinity=False),
        new_lr=st.floats(min_value=1e-5, max_value=1e-1, allow_nan=False, allow_infinity=False),
        new_seed=st.integers(min_value=1, max_value=1000),
    )
    def test_backbone_mutable_config_taken_from_template(
        self,
        trained_num_cmab: CmabBernoulli,
        new_l2: float,
        new_lr: float,
        new_seed: int,
    ) -> None:
        """Mutable backbone config (l2_anchoring, lr, random_seed) comes from template while weights come from source."""
        template = self.helper.make_cmab(CmabBernoulli, l2_anchoring=new_l2, lr=new_lr, seed=new_seed)

        merged = edit_model_on_the_fly(trained_num_cmab, template)
        src_bb = trained_num_cmab.actions_manager.meta_model.backbone
        mrg_bb = merged.actions_manager.meta_model.backbone
        assert mrg_bb.weights == src_bb.weights
        assert mrg_bb.biases == src_bb.biases
        assert mrg_bb.l2_anchoring == new_l2
        assert mrg_bb.lr == new_lr
        assert mrg_bb.random_seed == new_seed

    def test_backbone_preserved_across_multi_cycle_warm_starts(self, rng: np.random.Generator) -> None:
        """Repeated train -> edit_model_on_the_fly cycles accumulate backbone updates without resetting."""
        mab = self.helper.make_cmab(CmabGaussian)
        cold_bb = copy.deepcopy(mab.actions_manager.meta_model.backbone)
        for _ in range(self.n_cycles):
            self.helper.train(mab, rng)
            before_bb = copy.deepcopy(mab.actions_manager.meta_model.backbone)
            mab = edit_model_on_the_fly(mab, self.helper.make_cmab(CmabGaussian))
            after_bb = mab.actions_manager.meta_model.backbone
            assert after_bb.weights == before_bb.weights
            assert after_bb.biases == before_bb.biases
            assert self.helper.weight_distance(after_bb, cold_bb) > 0.0

    def test_backbone_action_set_changes(self, rng: np.random.Generator) -> None:
        """Overlapping + new arm keeps backbone; disjoint cold template gets backbone; disjoint trained template keeps its own."""
        trained = self.helper.train(self.helper.make_cmab(CmabBernoulli), rng)
        src_bb = trained.actions_manager.meta_model.backbone

        # Overlapping + new cold-start arm
        merged_overlap = edit_model_on_the_fly(
            trained, self.helper.make_cmab(CmabBernoulli, action_ids=self.alt_actions)
        )
        assert set(merged_overlap.actions.keys()) == self.alt_actions
        assert merged_overlap.actions_manager.meta_model.backbone.weights == src_bb.weights
        assert merged_overlap.actions["a1"].model_params == trained.actions["a1"].model_params
        assert merged_overlap.actions["a3"]._is_first_fit

        # Disjoint cold-start template: cold-start heads inherit learned source backbone
        cold_disjoint = self.helper.make_cmab(CmabBernoulli, action_ids=self.disjoint_actions)
        merged_cold = edit_model_on_the_fly(trained, cold_disjoint)
        assert set(merged_cold.actions.keys()) == self.disjoint_actions
        assert merged_cold.actions_manager.meta_model.backbone.weights == src_bb.weights

        # Disjoint already-trained template: keep template's own backbone so trained heads stay aligned
        trained_disjoint = self.helper.train(
            self.helper.make_cmab(CmabBernoulli, action_ids=self.disjoint_actions, seed=self.helper.default_seed + 1),
            rng,
        )
        tpl_bb = trained_disjoint.actions_manager.meta_model.backbone
        merged_trained_disjoint = edit_model_on_the_fly(trained, trained_disjoint)
        assert merged_trained_disjoint.actions_manager.meta_model.backbone.weights == tpl_bb.weights

        # Mixed trained overlapping + trained template-only heads on different backbones raises ValueError
        trained_mixed = self.helper.train(
            self.helper.make_cmab(CmabBernoulli, action_ids=self.alt_actions, seed=self.helper.default_seed + 2),
            rng,
        )
        with pytest.raises(ValueError, match="different shared backbones"):
            edit_model_on_the_fly(trained, trained_mixed)

        # Cold overlapping arm + trained template-only arm: keep template's own backbone
        src_only_a2_trained = self.helper.make_cmab(CmabBernoulli, seed=self.helper.default_seed + 3)
        x_single = self.helper.make_context(rng, 2, self.helper.default_n_features)
        src_only_a2_trained.update(context=x_single, actions=["a2", "a2"], rewards=[1, 0])
        tpl_only_a3_trained = self.helper.make_cmab(
            CmabBernoulli, action_ids=self.alt_actions, seed=self.helper.default_seed + 4
        )
        tpl_only_a3_trained.update(context=x_single, actions=["a3", "a3"], rewards=[1, 0])
        merged_cold_overlap = edit_model_on_the_fly(src_only_a2_trained, tpl_only_a3_trained)
        assert (
            merged_cold_overlap.actions_manager.meta_model.backbone.weights
            == tpl_only_a3_trained.actions_manager.meta_model.backbone.weights
        )

    @given(
        extra_features=st.integers(min_value=1, max_value=4),
        with_categorical=st.booleans(),
    )
    def test_backbone_feature_and_head_expansion_preserves_alignment(
        self,
        trained_num_cmab: CmabBernoulli,
        trained_cat_cmab: CmabBernoulli,
        extra_features: int,
        with_categorical: bool,
    ) -> None:
        """Growing n_features slot-aligns backbone.weights[0] (even with categoricals) and expands head dims cleanly."""
        rng = np.random.default_rng(self.helper.default_seed)
        cat_feats = {self.cat_col: self.cat_cardinality} if with_categorical else None
        trained = trained_cat_cmab if with_categorical else trained_num_cmab
        n_old = self.helper.default_n_features
        n_new = n_old + extra_features

        template = self.helper.make_cmab(
            CmabBernoulli,
            n_features=n_new,
            categorical_features=cat_feats,
            head_hidden_dims=self.expanded_head_dims,
        )

        merged = edit_model_on_the_fly(trained, template)
        src_bb = trained.actions_manager.meta_model.backbone
        mrg_bb = merged.actions_manager.meta_model.backbone

        assert mrg_bb.n_features == n_new
        assert mrg_bb.weights[1:] == src_bb.weights[1:]
        assert mrg_bb.biases == src_bb.biases
        assert merged.actions["a1"].hidden_dim_list == self.expanded_head_dims

        # With zeros on newly appended numerical features, backbone embeddings must match exactly.
        x_old = self.helper.make_context(rng, self.helper.default_n_samples, n_old, categorical_features=cat_feats)
        x_new = np.hstack([x_old, np.zeros((self.helper.default_n_samples, extra_features))])
        np.testing.assert_allclose(mrg_bb.embed(x_new), src_bb.embed(x_old), atol=self.atol)

    def test_backbone_presence_mismatch_raises(self) -> None:
        """Merging a backbone CMAB with a non-backbone CMAB raises ValueError in both directions."""
        with_bb = self.helper.make_cmab(CmabBernoulli, with_backbone=True)
        without_bb = self.helper.make_cmab(CmabBernoulli, with_backbone=False)
        with pytest.raises(ValueError, match="backbone"):
            edit_model_on_the_fly(with_bb, without_bb)
        with pytest.raises(ValueError, match="backbone"):
            edit_model_on_the_fly(without_bb, with_bb)

    @pytest.mark.parametrize("key, values", list(_BACKBONE_STRUCTURAL_KEY_VALUES.items()))
    def test_backbone_structural_mismatch_raises(self, key: str, values: Tuple[Any, Any]) -> None:
        """Mismatching any MLPBackbone.transfer_structural_keys field raises ValueError."""
        val_a, val_b = values
        kwarg_name = "backbone_hidden_dims" if key == "hidden_dims" else key
        mab_a = self.helper.make_cmab(CmabBernoulli, **{kwarg_name: val_a})
        mab_b = self.helper.make_cmab(CmabBernoulli, **{kwarg_name: val_b})
        with pytest.raises(ValueError, match=key):
            edit_model_on_the_fly(mab_a, mab_b)

    def test_backbone_feature_reduction_raises(self) -> None:
        """Shrinking n_features on a shared-backbone CMAB raises ValueError."""
        wide = self.helper.make_cmab(CmabBernoulli, n_features=self.helper.default_n_features)
        narrow = self.helper.make_cmab(CmabBernoulli, n_features=self.helper.default_n_features - 1)
        with pytest.raises(ValueError, match="fewer features"):
            edit_model_on_the_fly(wide, narrow)

    @pytest.mark.parametrize("bb_hidden_dims", [[8], []])
    def test_backbone_default_embedding_dim_growth(self, bb_hidden_dims: List[int]) -> None:
        """Growing n_features with omitted backbone_embedding_dim widens backbone output and heads seamlessly."""
        rng = np.random.default_rng(self.helper.default_seed)
        # 6 // 4 = 1 -> 9 // 4 = 2 when backbone_embedding_dim is omitted
        current = CmabBernoulli.cold_start(
            action_ids={"a1", "a2"},
            n_features=6,
            backbone_hidden_dims=bb_hidden_dims,
            hidden_dim_list=[4],
            update_kwargs=self.helper.default_update_kwargs,
            random_seed=self.helper.default_seed,
        )
        current = self.helper.train(current, rng)
        template = CmabBernoulli.cold_start(
            action_ids={"a1", "a3"},
            n_features=9,
            backbone_hidden_dims=bb_hidden_dims,
            hidden_dim_list=[4],
            update_kwargs=self.helper.default_update_kwargs,
            random_seed=self.helper.default_seed + 1,
        )

        merged = edit_model_on_the_fly(current, template)
        src_bb = current.actions_manager.meta_model.backbone
        mrg_bb = merged.actions_manager.meta_model.backbone
        assert src_bb.embedding_dim == 1
        assert mrg_bb.embedding_dim == 2
        assert merged.actions["a1"].input_dim == 2

        # Existing embedding coordinates match exactly when new numerical features are zero.
        x_old = self.helper.make_context(rng, self.helper.default_n_samples, 6)
        x_new = np.hstack([x_old, np.zeros((self.helper.default_n_samples, 3))])
        np.testing.assert_allclose(mrg_bb.embed(x_new)[:, : src_bb.embedding_dim], src_bb.embed(x_old), atol=self.atol)

        # Predict and subsequent update both succeed on the widened backbone and heads.
        merged.predict(context=x_new)
        merged.update(context=x_new[:2], actions=["a1", "a3"], rewards=[1, 0])

    def test_backbone_categorical_cardinality_and_new_column_growth(self) -> None:
        """Shared backbone supports growing existing categorical cardinality and appending new categorical columns."""
        rng = np.random.default_rng(self.helper.default_seed)
        src_cats = {1: 3}
        trained = self.helper.train(
            self.helper.make_cmab(CmabBernoulli, n_features=5, categorical_features=src_cats), rng
        )
        src_bb = trained.actions_manager.meta_model.backbone

        # 1) Grow cardinality on existing categorical column (same n_features)
        tpl_card = self.helper.make_cmab(CmabBernoulli, n_features=5, categorical_features={1: 5})
        mrg_card = edit_model_on_the_fly(trained, tpl_card)
        mrg_card_bb = mrg_card.actions_manager.meta_model.backbone
        assert mrg_card_bb.categorical_features == {1: 5}
        x_old = self.helper.make_context(rng, self.helper.default_n_samples, 5, categorical_features=src_cats)
        np.testing.assert_allclose(mrg_card_bb.embed(x_old), src_bb.embed(x_old), atol=self.atol)

        # 2) Append a new categorical column alongside grown n_features and grown cardinality
        tpl_new_cat = self.helper.make_cmab(CmabBernoulli, n_features=6, categorical_features={1: 5, 5: 4})
        mrg_new_cat = edit_model_on_the_fly(trained, tpl_new_cat)
        mrg_new_bb = mrg_new_cat.actions_manager.meta_model.backbone
        assert mrg_new_bb.n_features == 6
        assert mrg_new_bb.categorical_features == {1: 5, 5: 4}
        # Surviving rows in weights[0] keep exact learned weights; new slots come from template.
        # Source layout: num [0, 2, 3, 4], cat1 [0..2] -> 7 rows.
        # Target layout: num [0, 2, 3, 4], cat1 [0..4], cat5 [0..3] -> 13 rows.
        assert mrg_new_bb.weights[0][:4] == src_bb.weights[0][:4]
        assert mrg_new_bb.weights[0][4:7] == src_bb.weights[0][4:7]
        assert mrg_new_bb.weights[0][7:] == tpl_new_cat.actions_manager.meta_model.backbone.weights[0][7:]
        x_ext = self.helper.make_context(rng, 4, 6, categorical_features={1: 5, 5: 4})
        mrg_new_cat.predict(context=x_ext)

    def test_backbone_invalid_embedding_or_categorical_changes_raise(self) -> None:
        """Shrinking embedding_dim/cardinality, removing a categorical, or converting numerical->categorical raises."""
        # Shrinking embedding_dim
        wide_emb = self.helper.make_cmab(CmabBernoulli, embedding_dim=6)
        narrow_emb = self.helper.make_cmab(CmabBernoulli, embedding_dim=4)
        with pytest.raises(ValueError, match="embedding_dim cannot shrink"):
            edit_model_on_the_fly(wide_emb, narrow_emb)

        # Shrinking categorical cardinality
        cat4 = self.helper.make_cmab(CmabBernoulli, categorical_features={1: 4})
        cat2 = self.helper.make_cmab(CmabBernoulli, categorical_features={1: 2})
        with pytest.raises(ValueError, match="cardinality.*cannot shrink"):
            edit_model_on_the_fly(cat4, cat2)

        # Removing an existing categorical column
        no_cat = self.helper.make_cmab(CmabBernoulli, categorical_features=None)
        with pytest.raises(ValueError, match="was removed"):
            edit_model_on_the_fly(cat4, no_cat)

        # Converting an existing numerical column into a categorical column
        with pytest.raises(ValueError, match="cannot convert existing numerical column"):
            edit_model_on_the_fly(no_cat, cat4)


class TestBnnResidualConnections:
    """Tests for residual skip-connection alignment, zero-pad preservation, and toggle validation."""

    helper = _BnnForwardHelper
    action_id: ActionId = "a1"
    n_features_old: int = 4
    n_features_new: int = 6
    cat_features: Dict[int, int] = {1: 5}
    reorder_n_features: int = 5
    reorder_cats_src: Dict[int, int] = {1: 4, 3: 6}
    reorder_cats_tgt: Dict[int, int] = {3: 6, 1: 4}
    n_samples: int = 16
    n_objectives: int = 2
    quant_dim: int = 1
    seed: int = 123
    atol: float = 1e-6

    @pytest.mark.parametrize(
        "case_id, src_hidden_dims, tgt_hidden_dims",
        [
            ("linear", [], []),
            ("1layer_active", [8], [10]),
            ("2layer_both_active", [8, 8], [10, 10]),
            ("2layer_both_padded", [8, 12], [10, 14]),
            ("2layer_active_then_inactive", [8, 4], [10, 4]),
            ("2layer_inactive_then_active", [4, 8], [4, 8]),
        ],
    )
    def test_add_numerical_with_categorical_preserves_residual_forward_pass(
        self,
        case_id: str,
        src_hidden_dims: List[int],
        tgt_hidden_dims: List[int],
    ) -> None:
        """Expanding numerical features alongside categoricals with use_residual_connections=True preserves logits."""
        n_extra = self.n_features_new - self.n_features_old
        current = self.helper.randomize_cmab(
            CmabBernoulli.cold_start(
                action_ids={self.action_id},
                n_features=self.n_features_old,
                categorical_features=self.cat_features,
                hidden_dim_list=src_hidden_dims,
                use_residual_connections=True,
                strategy=ClassicBandit(),
            ),
            seed=self.seed,
        )
        template = CmabBernoulli.cold_start(
            action_ids={self.action_id},
            n_features=self.n_features_new,
            categorical_features=self.cat_features,
            hidden_dim_list=tgt_hidden_dims,
            use_residual_connections=True,
            strategy=ClassicBandit(),
        )
        merged = edit_model_on_the_fly(current, template)

        rng = np.random.default_rng(self.seed)
        x_old = _BackboneTestHelper.make_context(
            rng, self.n_samples, self.n_features_old, categorical_features=self.cat_features
        )
        x_new = np.hstack([x_old, np.zeros((self.n_samples, n_extra))])
        assert np.allclose(
            self.helper.forward_at_mean(merged.actions[self.action_id], x_new),
            self.helper.forward_at_mean(current.actions[self.action_id], x_old),
            atol=self.atol,
        ), f"{case_id}: logits diverged"

    def test_residual_preservation_mo_quantitative_and_reordered_categoricals(self) -> None:
        """MO, quantitative BNN, and reordered-categorical CMABs preserve residual forward passes."""
        n_extra = self.n_features_new - self.n_features_old
        src_hidden_dims = [8, 8]
        tgt_hidden_dims = [10, 10]
        rng = np.random.default_rng(self.seed)
        x_old = _BackboneTestHelper.make_context(
            rng, self.n_samples, self.n_features_old, categorical_features=self.cat_features
        )
        x_new = np.hstack([x_old, np.zeros((self.n_samples, n_extra))])

        # MO
        cur_mo = self.helper.randomize_cmab(
            CmabBernoulliMO.cold_start(
                action_ids={self.action_id},
                n_features=self.n_features_old,
                n_objectives=self.n_objectives,
                categorical_features=self.cat_features,
                hidden_dim_list=src_hidden_dims,
                use_residual_connections=True,
                strategy=MultiObjectiveBandit(),
            ),
            seed=self.seed,
        )
        tpl_mo = CmabBernoulliMO.cold_start(
            action_ids={self.action_id},
            n_features=self.n_features_new,
            n_objectives=self.n_objectives,
            categorical_features=self.cat_features,
            hidden_dim_list=tgt_hidden_dims,
            use_residual_connections=True,
            strategy=MultiObjectiveBandit(),
        )
        mrg_mo = edit_model_on_the_fly(cur_mo, tpl_mo)
        for cur_obj, mrg_obj in zip(cur_mo.actions[self.action_id].models, mrg_mo.actions[self.action_id].models):
            assert np.allclose(
                self.helper.forward_at_mean(mrg_obj, x_new),
                self.helper.forward_at_mean(cur_obj, x_old),
                atol=self.atol,
            )

        # Quantitative BNN
        cur_q = self.helper.randomize_cmab(
            CmabBernoulli.cold_start(
                quantitative_action_ids={self.action_id},
                dimension=self.quant_dim,
                n_features=self.n_features_old,
                categorical_features=self.cat_features,
                base_model_cold_start_kwargs={"hidden_dim_list": src_hidden_dims, "use_residual_connections": True},
            ),
            seed=self.seed,
        )
        tpl_q = CmabBernoulli.cold_start(
            quantitative_action_ids={self.action_id},
            dimension=self.quant_dim,
            n_features=self.n_features_new,
            categorical_features=self.cat_features,
            base_model_cold_start_kwargs={"hidden_dim_list": tgt_hidden_dims, "use_residual_connections": True},
        )
        mrg_q = edit_model_on_the_fly(cur_q, tpl_q)
        quantities = rng.uniform(0.0, 1.0, size=(self.n_samples, self.quant_dim))
        assert np.allclose(
            self.helper.forward_at_mean(mrg_q.actions[self.action_id].bnn, np.hstack([quantities, x_new])),
            self.helper.forward_at_mean(cur_q.actions[self.action_id].bnn, np.hstack([quantities, x_old])),
            atol=self.atol,
        )

        # Reordered categoricals
        cur_re = self.helper.randomize_cmab(
            CmabBernoulli.cold_start(
                action_ids={self.action_id},
                n_features=self.reorder_n_features,
                categorical_features=self.reorder_cats_src,
                hidden_dim_list=src_hidden_dims,
                use_residual_connections=True,
                strategy=ClassicBandit(),
            ),
            seed=self.seed,
        )
        tpl_re = CmabBernoulli.cold_start(
            action_ids={self.action_id},
            n_features=self.reorder_n_features,
            categorical_features=self.reorder_cats_tgt,
            hidden_dim_list=src_hidden_dims,
            use_residual_connections=True,
            strategy=ClassicBandit(),
        )
        mrg_re = edit_model_on_the_fly(cur_re, tpl_re)
        x_re = _BackboneTestHelper.make_context(
            rng, self.n_samples, self.reorder_n_features, categorical_features=self.reorder_cats_src
        )
        assert np.allclose(
            self.helper.forward_at_mean(mrg_re.actions[self.action_id], x_re),
            self.helper.forward_at_mean(cur_re.actions[self.action_id], x_re),
            atol=self.atol,
        )

    def test_appended_input_keeps_zero_padded_units_off_live_skip_when_hidden_grows(self) -> None:
        """Appending a numerical feature while widening hidden_dim_list moves old zero-padded units to free pad slots."""
        # Source: 4 inputs, 6 hidden units (units 4 and 5 have zero-padded skip).
        # Target: 5 inputs, 7 hidden units (index 4 receives the new live feature; indices 5 and 6 are zero-padded).
        src_n, tgt_n = 4, 5
        src_h, tgt_h = [6], [7]
        current = self.helper.randomize_cmab(
            CmabBernoulli.cold_start(
                action_ids={self.action_id},
                n_features=src_n,
                hidden_dim_list=src_h,
                use_residual_connections=True,
                strategy=ClassicBandit(),
            ),
            seed=self.seed,
        )
        template = CmabBernoulli.cold_start(
            action_ids={self.action_id},
            n_features=tgt_n,
            hidden_dim_list=tgt_h,
            use_residual_connections=True,
            strategy=ClassicBandit(),
        )
        merged = edit_model_on_the_fly(current, template)
        src_b0 = current.actions[self.action_id].model_params.bnn_layer_params[0].bias.mu
        tpl_b0 = template.actions[self.action_id].model_params.bnn_layer_params[0].bias.mu
        mrg_b0 = merged.actions[self.action_id].model_params.bnn_layer_params[0].bias.mu

        # Units 0..3 stay at 0..3; old unit 5 stays at pad 5; old unit 4 moves to pad 6; live slot 4 gets template unit.
        assert mrg_b0[:src_n] == src_b0[:src_n]
        assert mrg_b0[4] == tpl_b0[4]
        assert mrg_b0[5] == src_b0[5]
        assert mrg_b0[6] == src_b0[4]

    @pytest.mark.parametrize(
        "src_features, tgt_features, src_hidden, tgt_hidden, expected_transition",
        [
            (4, 8, [6], [6], "disable"),
            (8, 8, [6], [10], "enable"),
            (4, 4, [6, 6], [8, 6], "disable"),
            (4, 4, [8, 6], [8, 8], "enable"),
        ],
    )
    def test_residual_connection_toggle_raises_value_error(
        self,
        src_features: int,
        tgt_features: int,
        src_hidden: List[int],
        tgt_hidden: List[int],
        expected_transition: str,
    ) -> None:
        """Dimension changes that enable or disable an active residual skip connection raise ValueError."""
        cur_res = CmabBernoulli.cold_start(
            action_ids={self.action_id},
            n_features=src_features,
            hidden_dim_list=src_hidden,
            use_residual_connections=True,
            strategy=ClassicBandit(),
        )
        tpl_res = CmabBernoulli.cold_start(
            action_ids={self.action_id},
            n_features=tgt_features,
            hidden_dim_list=tgt_hidden,
            use_residual_connections=True,
            strategy=ClassicBandit(),
        )
        with pytest.raises(ValueError, match=f"would {expected_transition} the residual skip connection"):
            edit_model_on_the_fly(cur_res, tpl_res)

        cur_no_res = CmabBernoulli.cold_start(
            action_ids={self.action_id},
            n_features=src_features,
            hidden_dim_list=src_hidden,
            use_residual_connections=False,
            strategy=ClassicBandit(),
        )
        tpl_no_res = CmabBernoulli.cold_start(
            action_ids={self.action_id},
            n_features=tgt_features,
            hidden_dim_list=tgt_hidden,
            use_residual_connections=False,
            strategy=ClassicBandit(),
        )
        assert edit_model_on_the_fly(cur_no_res, tpl_no_res).actions[self.action_id].hidden_dim_list == tgt_hidden

    @pytest.mark.parametrize(
        "src_features, tgt_features, src_hidden, tgt_hidden, min_expected",
        [
            (4, 5, [6], [6], 7),
            (4, 4, [6, 10], [8, 10], 12),
        ],
    )
    def test_residual_insufficient_zero_pad_capacity_raises_value_error(
        self,
        src_features: int,
        tgt_features: int,
        src_hidden: List[int],
        tgt_hidden: List[int],
        min_expected: int,
    ) -> None:
        """Shrinking zero-padded capacity on an active residual layer raises ValueError."""
        cur_res = CmabBernoulli.cold_start(
            action_ids={self.action_id},
            n_features=src_features,
            hidden_dim_list=src_hidden,
            use_residual_connections=True,
            strategy=ClassicBandit(),
        )
        tpl_res = CmabBernoulli.cold_start(
            action_ids={self.action_id},
            n_features=tgt_features,
            hidden_dim_list=tgt_hidden,
            use_residual_connections=True,
            strategy=ClassicBandit(),
        )
        with pytest.raises(ValueError, match=f"at least {min_expected}"):
            edit_model_on_the_fly(cur_res, tpl_res)

        cur_no_res = CmabBernoulli.cold_start(
            action_ids={self.action_id},
            n_features=src_features,
            hidden_dim_list=src_hidden,
            use_residual_connections=False,
            strategy=ClassicBandit(),
        )
        tpl_no_res = CmabBernoulli.cold_start(
            action_ids={self.action_id},
            n_features=tgt_features,
            hidden_dim_list=tgt_hidden,
            use_residual_connections=False,
            strategy=ClassicBandit(),
        )
        assert edit_model_on_the_fly(cur_no_res, tpl_no_res).actions[self.action_id].hidden_dim_list == tgt_hidden

    def test_converted_numerical_to_categorical_does_not_recycle_dropped_unit(self) -> None:
        """Converting a numerical column to categorical leaves the new live skip slot at template init."""
        current = self.helper.randomize_cmab(
            CmabBernoulli.cold_start(
                action_ids={self.action_id},
                n_features=3,
                hidden_dim_list=[4],
                use_residual_connections=True,
                strategy=ClassicBandit(),
            ),
            seed=self.seed,
        )
        template = CmabBernoulli.cold_start(
            action_ids={self.action_id},
            n_features=3,
            categorical_features={0: 2},
            hidden_dim_list=[4],
            use_residual_connections=True,
            strategy=ClassicBandit(),
        )
        merged = edit_model_on_the_fly(current, template)

        src_layers = current.actions[self.action_id].model_params.bnn_layer_params
        tpl_layers = template.actions[self.action_id].model_params.bnn_layer_params
        mrg_layers = merged.actions[self.action_id].model_params.bnn_layer_params

        # Surviving numerical units 1, 2 shift to 0, 1; new categorical slot 2 takes template init;
        # old zero-padded unit 3 stays at 3 (dropped unit 0 is not recycled into slot 2).
        assert mrg_layers[0].bias.mu[0] == src_layers[0].bias.mu[1]
        assert mrg_layers[0].bias.mu[1] == src_layers[0].bias.mu[2]
        assert mrg_layers[0].bias.mu[2] == tpl_layers[0].bias.mu[2]
        assert mrg_layers[0].bias.mu[3] == src_layers[0].bias.mu[3]
        assert mrg_layers[1].weight.mu[2] == tpl_layers[1].weight.mu[2]

    def test_expand_attribute_error_is_not_swallowed(self, monkeypatch: MonkeyPatch) -> None:
        """AttributeError raised inside _expand_with_template_weights propagates out of edit_model_on_the_fly."""
        current = CmabBernoulli.cold_start(action_ids={self.action_id}, n_features=3, strategy=ClassicBandit())
        template = CmabBernoulli.cold_start(action_ids={self.action_id}, n_features=4, strategy=ClassicBandit())

        def _raise_attr_error(*_args: Any, **_kwargs: Any) -> Any:
            raise AttributeError("simulated reconstruction AttributeError")

        monkeypatch.setattr("pybandits.transfer._expand_with_template_weights", _raise_attr_error)
        with pytest.raises(AttributeError, match="simulated reconstruction AttributeError"):
            edit_model_on_the_fly(current, template)


def _all_concrete_mab_subclasses() -> Set[Type[BaseMab]]:
    """Return every concrete BaseMab subclass defined in pybandits."""
    discovered: Set[Type[BaseMab]] = set()
    stack: List[Type[BaseMab]] = [BaseMab]
    while stack:
        cls = stack.pop()
        subs = cls.__subclasses__()
        if (
            not inspect.isabstract(cls)
            and not cls.__name__.startswith("Base")
            and cls.__module__.startswith("pybandits.")
        ):
            discovered.add(cls)
        stack.extend(subs)
    return discovered


class TestTransferFieldCoverage:
    """Guard test ensuring every Pydantic field across the MAB/model hierarchy is explicitly classified for transfer."""

    _bnn_common: Set[str] = {
        "decay_factor",
        "update_kwargs",
        "feature_config",
        "random_seed",
        "calibrate_output_bias",
        "first_fit_inflation_factor",
        "first_fit_inflation_scope",
    }
    _zooming_common: Set[str] = {
        "comparison_threshold",
        "segment_update_factor",
        "n_comparison_points",
        "n_max_segments",
        "base_model",
    }
    expected_non_transfer_keys: Dict[Type[Any], Set[str]] = {
        BaseMab: {
            "actions_manager",
            "strategy",
            "epsilon",
            "default_action",
            "default_action_fraction",
            "limited_actions",
            "limited_action_fraction",
            "version",
            "random_seed",
        },
        ActionsManager: {"meta_model", "delta", "use_soft_rewards", "actions_with_change"},
        SmabActionsManager: {"meta_model", "delta", "use_soft_rewards", "actions_with_change"},
        CmabActionsManager: {"meta_model", "delta", "use_soft_rewards", "actions_with_change"},
        BaseMetaModel: {"actions"},
        SmabMetaModel: {"actions"},
        CmabMetaModel: {"actions", "backbone", "random_seed"},
        MLPBackbone: {"n_features", "embedding_dim", "categorical_features", "l2_anchoring", "lr", "random_seed"},
        BaseModelSO: set(),
        BaseBeta: {"decay_factor"},
        BetaCC: {"decay_factor", "cost"},
        BetaDP: {"decay_factor", "price"},
        BaseModelMO: {"models"},
        BaseBayesianNeuralNetwork: _bnn_common,
        BayesianNeuralNetworkCC: _bnn_common | {"cost"},
        BayesianNeuralNetworkDP: _bnn_common | {"price"},
        GaussianBayesianNeuralNetwork: _bnn_common | {"noise_sigma", "noise_log_sigma_prior_std"},
        QuantitativeModel: set(),
        BaseZooming: _zooming_common,
        ZoomingCC: _zooming_common | {"cost"},
        ZoomingDP: _zooming_common | {"price"},
        BaseQuantitativeBayesianNeuralNetwork: {"bnn"},
        QuantitativeBayesianNeuralNetworkCC: {"bnn", "cost"},
        QuantitativeBayesianNeuralNetworkDP: {"bnn", "price"},
    }

    def test_all_mab_hierarchy_fields_classified(self) -> None:
        """Every Pydantic field on MAB/manager/meta-model/backbone/model classes is classified for transfer."""
        for cls, template_or_container_keys in self.expected_non_transfer_keys.items():
            buckets = {
                "transfer_learned_keys": set(getattr(cls, "transfer_learned_keys", ())),
                "transfer_structural_keys": set(getattr(cls, "transfer_structural_keys", ())),
                "transfer_extendable_keys": set(getattr(cls, "transfer_extendable_keys", ())),
                "template_or_container_keys": template_or_container_keys,
            }
            bucket_items = list(buckets.items())
            for i, (name_a, keys_a) in enumerate(bucket_items):
                for name_b, keys_b in bucket_items[i + 1 :]:
                    overlap = keys_a & keys_b
                    assert not overlap, f"{cls.__name__} assigns field(s) {overlap} to both {name_a} and {name_b}."
            classified = set().union(*buckets.values())
            actual = set(cls.model_fields.keys())
            assert actual == classified, (
                f"{cls.__name__} has unclassified or stale transfer fields. "
                f"Unclassified: {actual - classified}; stale in test: {classified - actual}."
            )

        base_fields = set(BaseMab.model_fields.keys())
        for mab_cls in _all_concrete_mab_subclasses():
            extra_fields = set(mab_cls.model_fields.keys()) - base_fields
            assert not extra_fields, (
                f"{mab_cls.__name__} defines extra fields {extra_fields} not handled in transfer.py."
            )


class _IdentityScenarioHelper:
    """Builds compact deterministic scenarios covering every concrete BaseMab subclass."""

    seed: int = 123
    n_features: int = 4
    n_samples: int = 12
    n_objectives: int = 2
    actions: Set[ActionId] = {"a1", "a2"}
    quant_actions: Set[ActionId] = {"q1"}
    costs: Dict[ActionId, float] = {"a1": 1.0, "a2": 2.0}
    prices: Dict[ActionId, float] = {"a1": 5.0, "a2": 10.0}
    probe_quantities: List[float] = [0.25, 0.75]
    cat_features: Dict[int, int] = {1: 3}
    reward_loc: float = 1.0
    reward_scale: float = 2.0

    @classmethod
    def scenarios(cls) -> List[Tuple[str, Type[BaseMab], Callable[[], BaseMab], str]]:
        """Return (case_id, mab_cls, factory, data_kind) entries covering all concrete BaseMab subclasses."""
        cmab_base: Dict[str, Any] = {
            "n_features": cls.n_features,
            "hidden_dim_list": [4],
            "update_kwargs": {"num_steps": 4, "batch_size": 6, "optimizer_kwargs": {"step_size": 5e-2}},
            "random_seed": cls.seed,
        }

        def make_bb(cat_features: Optional[Dict[int, int]] = None) -> Dict[str, Any]:
            kw: Dict[str, Any] = {
                "n_features": cls.n_features,
                "hidden_dims": [4],
                "embedding_dim": 4,
                "activation": "tanh",
                "random_seed": cls.seed,
            }
            if cat_features:
                kw["categorical_features"] = dict(cat_features)
            return {"backbone": MLPBackbone.cold_start(**kw)}

        return [
            (
                "smab_bernoulli",
                SmabBernoulli,
                lambda: SmabBernoulli.cold_start(action_ids=cls.actions, random_seed=cls.seed),
                "smab_so",
            ),
            (
                "smab_bernoulli_bai",
                SmabBernoulliBAI,
                lambda: SmabBernoulliBAI.cold_start(action_ids=cls.actions, random_seed=cls.seed),
                "smab_so",
            ),
            (
                "smab_bernoulli_cc",
                SmabBernoulliCC,
                lambda: SmabBernoulliCC.cold_start(action_ids_cost=cls.costs, random_seed=cls.seed),
                "smab_so",
            ),
            (
                "smab_bernoulli_dp",
                SmabBernoulliDP,
                lambda: SmabBernoulliDP.cold_start(action_ids_price=cls.prices, random_seed=cls.seed),
                "smab_so",
            ),
            (
                "smab_bernoulli_mo",
                SmabBernoulliMO,
                lambda: SmabBernoulliMO.cold_start(
                    action_ids=cls.actions, n_objectives=cls.n_objectives, random_seed=cls.seed
                ),
                "smab_mo",
            ),
            (
                "smab_bernoulli_mocc",
                SmabBernoulliMOCC,
                lambda: SmabBernoulliMOCC.cold_start(
                    action_ids_cost=cls.costs, n_objectives=cls.n_objectives, random_seed=cls.seed
                ),
                "smab_mo",
            ),
            (
                "smab_zooming",
                SmabBernoulli,
                lambda: SmabBernoulli.cold_start(
                    quantitative_action_ids=cls.quant_actions, dimension=1, random_seed=cls.seed
                ),
                "smab_quant",
            ),
            (
                "cmab_bernoulli",
                CmabBernoulli,
                lambda: CmabBernoulli.cold_start(action_ids=cls.actions, **copy.deepcopy(cmab_base)),
                "cmab_so",
            ),
            (
                "cmab_bernoulli_backbone",
                CmabBernoulli,
                lambda: CmabBernoulli.cold_start(action_ids=cls.actions, **make_bb(), **copy.deepcopy(cmab_base)),
                "cmab_so",
            ),
            (
                "cmab_bernoulli_backbone_cat",
                CmabBernoulli,
                lambda: CmabBernoulli.cold_start(
                    action_ids=cls.actions,
                    **make_bb(cls.cat_features),
                    **copy.deepcopy(cmab_base),
                ),
                "cmab_so_cat",
            ),
            (
                "cmab_bernoulli_bai",
                CmabBernoulliBAI,
                lambda: CmabBernoulliBAI.cold_start(action_ids=cls.actions, **make_bb(), **copy.deepcopy(cmab_base)),
                "cmab_so",
            ),
            (
                "cmab_bernoulli_cc",
                CmabBernoulliCC,
                lambda: CmabBernoulliCC.cold_start(action_ids_cost=cls.costs, **make_bb(), **copy.deepcopy(cmab_base)),
                "cmab_so",
            ),
            (
                "cmab_bernoulli_dp",
                CmabBernoulliDP,
                lambda: CmabBernoulliDP.cold_start(
                    action_ids_price=cls.prices, **make_bb(), **copy.deepcopy(cmab_base)
                ),
                "cmab_so",
            ),
            (
                "cmab_bernoulli_mo",
                CmabBernoulliMO,
                lambda: CmabBernoulliMO.cold_start(
                    action_ids=cls.actions,
                    n_objectives=cls.n_objectives,
                    **make_bb(),
                    **copy.deepcopy(cmab_base),
                ),
                "cmab_mo",
            ),
            (
                "cmab_bernoulli_mocc",
                CmabBernoulliMOCC,
                lambda: CmabBernoulliMOCC.cold_start(
                    action_ids_cost=cls.costs,
                    n_objectives=cls.n_objectives,
                    **make_bb(),
                    **copy.deepcopy(cmab_base),
                ),
                "cmab_mo",
            ),
            (
                "cmab_gaussian_backbone",
                CmabGaussian,
                lambda: CmabGaussian.cold_start(
                    action_ids=cls.actions,
                    reward_loc=cls.reward_loc,
                    reward_scale=cls.reward_scale,
                    **make_bb(),
                    **copy.deepcopy(cmab_base),
                ),
                "cmab_gaussian",
            ),
            (
                "cmab_quant_bnn",
                CmabBernoulli,
                lambda: CmabBernoulli.cold_start(
                    quantitative_action_ids=cls.quant_actions,
                    dimension=1,
                    n_features=cls.n_features,
                    base_model_cold_start_kwargs={
                        "hidden_dim_list": [4],
                        "update_kwargs": copy.deepcopy(cmab_base["update_kwargs"]),
                        "random_seed": cls.seed,
                    },
                    random_seed=cls.seed,
                ),
                "cmab_quant",
            ),
        ]

    @classmethod
    def make_batch(cls, data_kind: str, rng: np.random.Generator) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Build deterministic (update_kwargs, predict_kwargs) for a given scenario kind."""
        if data_kind == "smab_so":
            actions = ["a1" if i % 2 == 0 else "a2" for i in range(cls.n_samples)]
            return {"actions": actions, "rewards": rng.integers(0, 2, size=cls.n_samples).tolist()}, {
                "n_samples": cls.n_samples
            }
        if data_kind == "smab_quant":
            return {
                "actions": ["q1"] * cls.n_samples,
                "rewards": rng.integers(0, 2, size=cls.n_samples).tolist(),
                "quantities": rng.uniform(0.0, 1.0, size=cls.n_samples).tolist(),
            }, {"n_samples": cls.n_samples}
        if data_kind == "smab_mo":
            actions = ["a1" if i % 2 == 0 else "a2" for i in range(cls.n_samples)]
            return {
                "actions": actions,
                "rewards": rng.integers(0, 2, size=(cls.n_samples, cls.n_objectives)).tolist(),
            }, {"n_samples": cls.n_samples}

        cat_feats = cls.cat_features if data_kind == "cmab_so_cat" else None
        context = _BackboneTestHelper.make_context(rng, cls.n_samples, cls.n_features, categorical_features=cat_feats)
        if data_kind == "cmab_quant":
            return {
                "actions": ["q1"] * cls.n_samples,
                "rewards": rng.integers(0, 2, size=cls.n_samples).tolist(),
                "context": context,
                "quantities": rng.uniform(0.0, 1.0, size=cls.n_samples).tolist(),
            }, {"context": context}

        actions = ["a1" if i % 2 == 0 else "a2" for i in range(cls.n_samples)]
        if data_kind == "cmab_mo":
            rewards: Any = rng.integers(0, 2, size=(cls.n_samples, cls.n_objectives)).tolist()
        elif data_kind == "cmab_gaussian":
            rewards = (cls.reward_loc + context[:, 0] + rng.normal(size=cls.n_samples)).tolist()
        else:
            rewards = rng.integers(0, 2, size=cls.n_samples).tolist()
        return {"actions": actions, "rewards": rewards, "context": context}, {"context": context}

    @classmethod
    def materialize_probs(cls, probs: List[Dict[ActionId, Any]]) -> List[Dict[ActionId, Any]]:
        """Evaluate quantitative probability callables on fixed probe points for equality checks."""
        return [
            {aid: [val(q) for q in cls.probe_quantities] if callable(val) else val for aid, val in row.items()}
            for row in probs
        ]


_IDENTITY_SCENARIOS = _IdentityScenarioHelper.scenarios()


class TestEditModelOnTheFlyIdentity:
    """Invariant tests: edit_model_on_the_fly(trained, cold_start) equals trained in state and next-step behavior."""

    helper = _IdentityScenarioHelper

    def test_identity_matrix_covers_all_concrete_mab_classes(
        self,
        scenarios: List[Tuple[str, Type[BaseMab], Callable[[], BaseMab], str]] = _IDENTITY_SCENARIOS,
    ) -> None:
        """Every concrete BaseMab subclass in pybandits must be represented in the no-op merge identity matrix."""
        missing = _all_concrete_mab_subclasses() - {mab_cls for _, mab_cls, _, _ in scenarios}
        assert not missing, f"Concrete BaseMab subclasses missing from identity test matrix: {missing}"

    @pytest.mark.parametrize(
        "case_id, mab_cls, factory, data_kind",
        _IDENTITY_SCENARIOS,
        ids=[case_id for case_id, _, _, _ in _IDENTITY_SCENARIOS],
    )
    def test_noop_merge_equals_trained_state_and_next_step(
        self,
        case_id: str,
        mab_cls: Type[BaseMab],
        factory: Callable[[], BaseMab],
        data_kind: str,
    ) -> None:
        """edit_model_on_the_fly(trained, cold_start) matches trained in exact serialized state and next update/predict."""
        batch_rng = np.random.default_rng(self.helper.seed)
        batch1_update, _ = self.helper.make_batch(data_kind, batch_rng)
        batch2_update, batch2_predict = self.helper.make_batch(data_kind, batch_rng)

        trained = factory()
        template = factory()
        template_state = json.loads(template.get_state()[1])

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            trained.update(**batch1_update)
        trained_state = json.loads(trained.get_state()[1])
        assert trained_state != template_state, f"{case_id}: update did not mutate state"

        merged = edit_model_on_the_fly(trained, template)
        assert json.loads(merged.get_state()[1]) == trained_state, f"{case_id}: no-op merge altered trained state"

        reloaded = mab_cls.from_state(trained.get_state()[1])
        for aid, src_model in reloaded.actions.items():
            dst_model = merged.actions[aid]
            if isinstance(src_model, BaseModelMO) and isinstance(dst_model, BaseModelMO):
                for src_obj, dst_obj in zip(src_model.models, dst_model.models):
                    if isinstance(src_obj, BaseBayesianNeuralNetwork) and src_obj.random_seed is None:
                        dst_obj._rng_key = src_obj._rng_key

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reloaded.update(**batch2_update)
            merged.update(**batch2_update)
        assert json.loads(merged.get_state()[1]) == json.loads(reloaded.get_state()[1]), (
            f"{case_id}: post-merge update diverged from reloaded model"
        )

        np.random.seed(self.helper.seed)
        random.seed(self.helper.seed)
        merged_pred = merged.predict(**batch2_predict)
        np.random.seed(self.helper.seed)
        random.seed(self.helper.seed)
        reloaded_pred = reloaded.predict(**batch2_predict)
        assert merged_pred[0] == reloaded_pred[0], f"{case_id}: post-merge predicted actions diverged"
        assert self.helper.materialize_probs(merged_pred[1]) == self.helper.materialize_probs(reloaded_pred[1]), (
            f"{case_id}: post-merge predicted probabilities diverged"
        )
