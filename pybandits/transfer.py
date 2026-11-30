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

"""Transfer learning functionality for Multi-Armed Bandits.

This module provides the edit_model_on_the_fly() function for transfer learning,
which enables updating MAB configuration while preserving learned state and
automatically handling input dimension changes for contextual MABs.
"""

import copy
import json
from typing import Any, Dict, List, Optional, Tuple, Type

from loguru import logger
from pydantic import validate_call

from pybandits.base_model import BaseModelMO, BaseModelSO
from pybandits.cmab import BaseCmabBernoulli
from pybandits.mab import BaseMab
from pybandits.model import BaseBayesianNeuralNetwork
from pybandits.quantitative_model import BaseQuantitativeBayesianNeuralNetwork, QuantitativeModel


def _pick_learned_state(source_state: Dict[str, Any], model_cls: Type[BaseModelSO]) -> Dict[str, Any]:
    """Extract transferable learned parameters from a source state dict.

    Parameters
    ----------
    source_state : Dict[str, Any]
        Source action state dictionary.
    model_cls : Type[BaseModelSO]
        Model class whose transfer_learned_keys declares which keys to extract.

    Returns
    -------
    Dict[str, Any]
        Subset of source_state containing only the declared learned keys.
    """
    return {k: source_state[k] for k in model_cls.transfer_learned_keys if k in source_state}


def _reconcile_bias_calibrated(merged_state: Dict[str, Any], source_model: BaseModelSO) -> Dict[str, Any]:
    """Protect a transferred BNN bias from initialization once rewards have been observed.

    ``bias_calibrated`` is learned state and comes from the source, while ``calibrate_output_bias`` is configuration
    and comes from the template. A model rejects ``bias_calibrated=True`` without ``calibrate_output_bias=True``,
    so a calibrated source merged into a template that turns calibration off would otherwise fail validation.
    When calibration is enabled, the source's reward counters distinguish a learned bias from a cold one.
    Those counters survive serialization and calibration being disabled, so enabling calibration again must
    not overwrite a trained bias. Gaussian models expose the same distinction through ``_is_first_fit``.

    Parameters
    ----------
    merged_state : Dict[str, Any]
        Single-objective action state: the template's configuration with the source's learned state applied.
        States of models without a ``bias_calibrated`` field are returned unchanged.
    source_model : BaseModelSO
        Source model supplying the calibration flag and reward history.

    Returns
    -------
    Dict[str, Any]
        The same state, with calibration suppressed for learned biases and disabled templates kept valid.
    """
    if isinstance(source_model, BaseBayesianNeuralNetwork):
        merged_state["bias_calibrated"] = bool(
            merged_state.get("calibrate_output_bias")
            and (source_model.bias_calibrated or not source_model._is_first_fit)
        )
    return merged_state


def _get_state_dict(mab: BaseMab) -> Dict[str, Any]:
    """Convert MAB to dictionary via JSON serialization.

    Parameters
    ----------
    mab : BaseMab
        MAB instance to convert.

    Returns
    -------
    state_dict : Dict[str, Any]
        Dictionary representation of MAB state.
    """
    _, state_json = mab.get_state()
    return json.loads(state_json)


def _reconstruct_mab(mab_class: Type[BaseMab], state_dict: Dict[str, Any]) -> BaseMab:
    """Reconstruct MAB from state dictionary.

    Parameters
    ----------
    mab_class : Type[BaseMab]
        MAB class to instantiate.
    state_dict : Dict[str, Any]
        State dictionary to reconstruct from.

    Returns
    -------
    mab : BaseMab
        Reconstructed MAB instance.
    """
    state_json = json.dumps(state_dict)
    return mab_class.from_state(state_json)


_VARIANT_LABELS = (
    ("CMAB", "SMAB", "context type (CMAB vs SMAB)"),
    ("MO", "SO", "objective type (MO vs SO)"),
    ("quantitative", "standard", "action type (quantitative vs standard)"),
    ("continuous", "binary", "reward type (continuous vs binary)"),
)


def _mab_variant(mab: BaseMab) -> Tuple[bool, bool, bool, bool]:
    """Return (is_cmab, is_mo, is_quantitative, is_continuous) for a MAB based on its type and action models."""
    first_model = next(iter(mab.actions.values()), None)
    return (
        isinstance(mab, BaseCmabBernoulli),
        isinstance(first_model, BaseModelMO),
        isinstance(first_model, QuantitativeModel),
        getattr(first_model, "supports_continuous_rewards", False),
    )


def _validate_mab_compatibility(mab1: BaseMab, mab2: BaseMab) -> None:
    """Validate that two MABs can be merged.

    Checks that both MABs share the same four variant dimensions:
    - Context type: CMAB (contextual) vs SMAB (stochastic)
    - Objective type: MO (multi-objective) vs SO (single-objective)
    - Action type: quantitative (zooming) vs standard (Bernoulli/Beta)
    - Reward type: continuous (Gaussian likelihood) vs binary / soft (Bernoulli likelihood)

    Parameters
    ----------
    mab1 : BaseMab
        First MAB to check.
    mab2 : BaseMab
        Second MAB to check.

    Raises
    ------
    TypeError
        If MABs have incompatible variant dimensions.
    """

    v1 = _mab_variant(mab1)
    v2 = _mab_variant(mab2)

    for (val1, val2), (pos_label, neg_label, dimension) in zip(zip(v1, v2), _VARIANT_LABELS):
        if val1 != val2:
            raise TypeError(
                f"Cannot merge MABs with different {dimension}: "
                f"mab1 is {pos_label if val1 else neg_label}, "
                f"mab2 is {pos_label if val2 else neg_label}."
            )


def _validate_single_objective_model(src: Any, tgt: Any, action_id: str, model_label: str = "") -> None:
    """Validate a single SO model or one objective within MO."""
    prefix = f" (objective {model_label})" if model_label else ""

    for key in type(src).transfer_structural_keys:
        src_val = getattr(src, key)
        tgt_val = getattr(tgt, key, None)
        if src_val != tgt_val:
            raise ValueError(
                f"Cannot transfer learned state for action '{action_id}'{prefix}: "
                f"{key} mismatch (source: {src_val!r}, template: {tgt_val!r})."
            )

    for key in type(src).transfer_extendable_keys:
        src_val = getattr(src, key)
        tgt_val = getattr(tgt, key, None)
        if src_val != tgt_val:
            logger.warning(
                f"Transfer learning for action '{action_id}'{prefix}: "
                f"{key} changing from {src_val!r} to {tgt_val!r}. "
                f"This changes the inference method but does not affect learned weights."
            )


def _validate_quantitative_model(src: Any, tgt: Any, action_id: str) -> None:
    """Check that quantity features occupy the same BNN columns in both models."""
    if type(src) is not type(tgt):
        raise TypeError(
            f"Cannot transfer learned state for action '{action_id}': model type mismatch "
            f"(source: {type(src).__name__}, template: {type(tgt).__name__})."
        )
    if src.dimension != tgt.dimension:
        raise ValueError(
            f"Cannot transfer learned state for action '{action_id}': quantity dimension mismatch "
            f"(source: {src.dimension}, template: {tgt.dimension})."
        )


def _validate_model_compatibility(
    source_model: Any,
    target_model: Any,
    action_id: str,
) -> None:
    """Validate that source and target model instances have compatible structures for transfer learning.

    Structural params are compared via getattr using each class's transfer_structural_keys.
    Extendable params are compared via getattr using each class's transfer_extendable_keys.

    For MO (multi-objective) models, validates each objective's model separately.

    Parameters
    ----------
    source_model : Any
        Source model instance (from mab1.actions[action_id]).
    target_model : Any
        Target model instance (from mab2.actions[action_id]).
    action_id : str
        Action ID for error messages.

    Raises
    ------
    ValueError
        If models have incompatible structures that prevent weight transfer.
    """

    # MO models have a .models list of SO models; validate per-objective
    if isinstance(source_model, BaseModelMO):
        if len(source_model.models) != len(target_model.models):
            raise ValueError(
                f"Cannot transfer learned state for action '{action_id}': "
                f"number of objectives mismatch "
                f"(source: {len(source_model.models)}, template: {len(target_model.models)})."
            )
        for obj_idx, (src_obj, tgt_obj) in enumerate(zip(source_model.models, target_model.models)):
            _validate_single_objective_model(src_obj, tgt_obj, action_id, str(obj_idx))
    else:
        _validate_single_objective_model(source_model, target_model, action_id)
        if isinstance(source_model, BaseQuantitativeBayesianNeuralNetwork):
            _validate_quantitative_model(source_model, target_model, action_id)
            _validate_single_objective_model(source_model.bnn, target_model.bnn, action_id)


def _transfer_learned_state(
    target_action_state: Dict[str, Any],
    source_action_state: Dict[str, Any],
    model_instance: Any,
) -> Dict[str, Any]:
    """Transfer learned state from source to target action.

    Takes the target action's structure and configuration,
    but replaces learned state with values from source. The set of parameters
    that counts as learned state is determined by the model class itself via
    get_transfer_learned_params().

    Multi-objective heads and the inner network of a quantitative BNN use the same transfer rules,
    retaining the template's configuration while protecting each source network's learned bias.

    Since we work with state dicts from JSON serialization, objects are already
    independent copies, so we don't need deepcopy.

    Parameters
    ----------
    target_action_state : Dict[str, Any]
        Target action state (defines structure and configuration).
    source_action_state : Dict[str, Any]
        Source action state (provides learned state to transfer).
    model_instance : Any
        The actual model object from the source MAB for this action. Used to dispatch
        to the correct model class without relying on field presence.

    Returns
    -------
    merged_action_state : Dict[str, Any]
        Action state with target's configuration and source's learned state.
    """
    result = target_action_state.copy()

    if isinstance(model_instance, BaseModelMO):
        # MO: transfer learned state per objective using each objective's model class
        result["models"] = [
            _transfer_learned_state(tgt_obj, src_obj, obj_model)
            for obj_model, src_obj, tgt_obj in zip(
                model_instance.models, source_action_state["models"], target_action_state["models"]
            )
        ]
    else:
        # SO: use the model class's declared transferable keys
        result.update(_pick_learned_state(source_action_state, type(model_instance)))
        _reconcile_bias_calibrated(result, model_instance)
        if isinstance(model_instance, BaseQuantitativeBayesianNeuralNetwork):
            result["bnn"] = _transfer_learned_state(
                target_action_state["bnn"], source_action_state["bnn"], model_instance.bnn
            )

    return result


@validate_call
def _merge_mabs(
    mab1: BaseMab,
    mab2: BaseMab,
) -> BaseMab:
    """Merge two MABs using mab2 as template with learned state transfer.

    Uses mab2 to define the structure of the resulting MAB (which actions exist and their
    configuration), while transferring learned state from mab1 for overlapping actions.
    This enables transfer learning scenarios like updating hyperparameters or changing the
    action set while preserving learned knowledge.

    The resulting MAB contains:
    - Actions: Only actions from mab2 (mab2 defines the final action set)
    - Configuration: All parameters (epsilon, delta, update_kwargs, etc.) from mab2
    - Learned state: For overlapping actions, transferable parameters (n_successes,
      n_failures, model_params, bias_calibrated) from mab1
    - Strategy: From mab2

    Parameters
    ----------
    mab1 : BaseMab
        Source MAB providing learned state for overlapping actions.
    mab2 : BaseMab
        Template MAB defining which actions exist and their configuration.

    Returns
    -------
    merged_mab : BaseMab
        New MAB with mab2's structure and mab1's learned state for overlapping actions.

    Raises
    ------
    TypeError
        If MAB classes don't match (e.g., SmabBernoulli vs CmabBernoulli).

    Examples
    --------
    >>> from pybandits.smab import SmabBernoulli
    >>> from pybandits.strategy import ClassicBandit
    >>>
    >>> # Example 1: No overlapping actions - simple combination
    >>> mab1 = SmabBernoulli.cold_start(action_ids={'a1', 'a2'}, strategy=ClassicBandit())
    >>> mab2 = SmabBernoulli.cold_start(action_ids={'a3', 'a4'}, strategy=ClassicBandit())
    >>> merged = merge_mabs(mab1, mab2)
    >>> sorted(merged.actions.keys())  # Only actions from mab2
    ['a3', 'a4']
    >>>
    >>> # Example 2: Overlapping actions - transfer learned state
    >>> mab1 = SmabBernoulli.cold_start(action_ids={'a1', 'a2'}, strategy=ClassicBandit())
    >>> mab1.update(actions=['a1'], rewards=[1])  # Train a1 in mab1
    >>> mab2 = SmabBernoulli.cold_start(action_ids={'a1', 'a3'}, strategy=ClassicBandit())
    >>> merged = merge_mabs(mab1, mab2)
    >>> # Result has only actions from mab2: a1 (with learned state from mab1) and a3
    >>> sorted(merged.actions.keys())  # a2 is discarded (not in mab2)
    ['a1', 'a3']
    >>> merged.actions['a1'].n_successes  # Learned state from mab1
    2
    >>> merged.actions['a3'].n_successes  # Cold start from mab2
    1
    >>>
    >>> # Example 3: Update hyperparameters while keeping learned weights
    >>> from pybandits.cmab import CmabBernoulli
    >>> mab1 = CmabBernoulli.cold_start(action_ids={'a1'}, n_features=5,
    ...                                  update_kwargs={'fit': {'n': 50}})
    >>> # ... train mab1 ...
    >>> mab2 = CmabBernoulli.cold_start(action_ids={'a1'}, n_features=5,
    ...                                  update_kwargs={'fit': {'n': 200}})
    >>> merged = merge_mabs(mab1, mab2)
    >>> merged.actions['a1'].update_kwargs['fit']['n']  # New config from mab2
    200
    >>> # But model_params (learned weights) come from mab1
    """
    _validate_mab_compatibility(mab1, mab2)
    state1 = _get_state_dict(mab1)
    state2 = _get_state_dict(mab2)

    # Extract actions
    actions1 = state1["actions_manager"]["meta_model"]["actions"]
    actions2 = state2["actions_manager"]["meta_model"]["actions"]

    # Count overlapping actions
    overlapping = set(actions1.keys()) & set(actions2.keys())

    # Use mab2 as template (defines which actions exist and their configuration)
    # Transfer learned state from mab1 for overlapping actions
    merged_actions = {}
    for action_id, action_state in actions2.items():
        if action_id in actions1:
            source_model = mab1.actions[action_id]
            target_model = mab2.actions[action_id]

            # Validate model compatibility before transfer
            _validate_model_compatibility(source_model, target_model, action_id)

            # Action exists in both: use mab2's config, mab1's learned state
            merged_actions[action_id] = _transfer_learned_state(
                target_action_state=action_state,
                source_action_state=actions1[action_id],
                model_instance=source_model,
            )
        else:
            # Action only in mab2: use as-is (cold start)
            # No need to copy - already from JSON deserialization
            merged_actions[action_id] = action_state

    logger.info(
        f"Merged {type(mab1).__name__}: used mab2 as template with {len(actions2)} action(s), "
        f"transferred learned state from mab1 for {len(overlapping)} overlapping action(s)."
    )

    # Create merged state using mab2 as base (provides all configuration)
    # Then replace actions with merged versions (which have learned state from mab1)
    merged_state = state2
    merged_state["actions_manager"]["meta_model"]["actions"] = merged_actions

    # Merge actions_with_change sets (for adaptive windowing)
    actions_with_change_1 = set(state1["actions_manager"].get("actions_with_change", []))
    actions_with_change_2 = set(state2["actions_manager"].get("actions_with_change", []))
    merged_state["actions_manager"]["actions_with_change"] = list(actions_with_change_1 | actions_with_change_2)

    # Reconstruct MAB using mab2's type (mab2 is the template defining final structure)
    return _reconstruct_mab(type(mab2), merged_state)


def _sync_and_expand_dist_params(
    current_params: Dict[str, Any],
    template_params: Dict[str, Any],
) -> None:
    """Synchronize distribution parameter fields and expand dimensions in-place.

    Handles dist_type changes (e.g., StudentTNormal) by aligning fields to the template,
    then expands any dimension differences (new input features or hidden units).

    Parameters
    ----------
    current_params : Dict[str, Any]
        Distribution parameters dict (weight or bias) to modify in-place.
    template_params : Dict[str, Any]
        Template distribution parameters providing target fields and expansion values.
    """
    # Align fields to template dist_type: drop extra fields, add missing ones
    for field_name in list(current_params):
        if field_name not in template_params:
            del current_params[field_name]
    for field_name in template_params:
        if field_name not in current_params:
            current_params[field_name] = template_params[field_name]

    # Expand dimensions for shared fields
    for field_name in current_params:
        current_val = current_params[field_name]
        template_val = template_params[field_name]
        if not isinstance(current_val, list) or not current_val:
            continue

        if isinstance(current_val[0], list):
            # 2D weight matrix: input_dim x output_dim
            current_in = len(current_val)
            current_out = len(current_val[0])
            new_in = len(template_val)
            new_out = len(template_val[0]) if template_val else current_out
            if new_in > current_in or new_out > current_out:
                result = []
                for row_idx in range(new_in):
                    if row_idx < current_in:
                        # Existing input: keep current weights, append new output cols from template
                        result.append(current_val[row_idx] + template_val[row_idx][current_out:])
                    else:
                        # New input feature: use template weights for all output units
                        result.append(template_val[row_idx])
                current_params[field_name] = result
        else:
            # 1D bias vector: output_dim
            current_out = len(current_val)
            new_out = len(template_val)
            if new_out > current_out:
                current_params[field_name] = current_val + template_val[current_out:]


def _expand_bnn_weights(
    current_model_params: Dict[str, Any],
    template_model_params: Dict[str, Any],
    current_feature_config: Dict[str, Any],
    template_feature_config: Dict[str, Any],
    original_template_feature_config: Dict[str, Any],
) -> None:
    """Expand BNN model parameters in-place to match template dimensions.

    Preserve first-layer rows by feature identity, including embedding coordinates.
    The template may have had its embedding widths reconciled to the deployed model;
    reshape its first layer before copying learned rows. Later layers have no feature
    identity and can expand by position.

    Parameters
    ----------
    current_model_params : Dict[str, Any]
        Model parameters dict to expand (modified in-place).
    template_model_params : Dict[str, Any]
        Template model parameters providing initial values for new connections.
    current_feature_config : Dict[str, Any]
        Deployed input layout.
    template_feature_config : Dict[str, Any]
        Template input layout after embedding width reconciliation.
    original_template_feature_config : Dict[str, Any]
        Template input layout before embedding width reconciliation.
    """
    current_rows = _feature_row_keys(current_feature_config)
    original_template_rows = _feature_row_keys(original_template_feature_config)
    target_rows = _feature_row_keys(template_feature_config)
    source_positions = {key: i for i, key in enumerate(current_rows)}
    template_positions = {key: i for i, key in enumerate(original_template_rows)}

    for params_key in ["bnn_layer_params", "bnn_layer_params_init"]:
        if params_key not in current_model_params or params_key not in template_model_params:
            continue

        for layer_idx, (current_layer, template_layer) in enumerate(
            zip(current_model_params[params_key], template_model_params[params_key])
        ):
            # Expand weight distribution parameters (2D: input_dim x output_dim)
            current_w = current_layer[BaseBayesianNeuralNetwork.weight_var_name]
            template_w = template_layer[BaseBayesianNeuralNetwork.weight_var_name]
            if layer_idx == 0:
                for field_name, template_value in list(template_w.items()):
                    if (
                        not isinstance(template_value, list)
                        or not template_value
                        or not isinstance(template_value[0], list)
                    ):
                        continue
                    source_value = current_w.get(field_name)
                    template_rows = []
                    for key in target_rows:
                        template_pos = template_positions.get(key)
                        if template_pos is None:
                            # An existing embedding gained coordinates when its deployed width won.
                            template_pos = template_positions[(key[0], key[1], 0)]
                        template_rows.append(template_value[template_pos])
                    template_w[field_name] = template_rows
                    if source_value is None:
                        current_w[field_name] = copy.deepcopy(template_rows)
                        continue
                    current_out = len(source_value[0])
                    current_w[field_name] = [
                        (source_value[source_positions[key]] + template_row[current_out:])
                        if key in source_positions
                        else copy.deepcopy(template_row)
                        for key, template_row in zip(target_rows, template_rows)
                    ]
                for field_name in list(current_w):
                    if field_name not in template_w:
                        del current_w[field_name]
            else:
                _sync_and_expand_dist_params(current_w, template_w)

            # Expand bias distribution parameters (1D: output_dim)
            current_b = current_layer[BaseBayesianNeuralNetwork.bias_var_name]
            template_b = template_layer[BaseBayesianNeuralNetwork.bias_var_name]
            _sync_and_expand_dist_params(current_b, template_b)


def _feature_row_keys(feature_config: Dict[str, Any]) -> List[Tuple[str, int, int]]:
    """Name first-layer rows by numerical column or categorical embedding coordinate."""
    categories = feature_config.get("categorical_features_configs", [])
    categorical_columns = {cfg["column_index"] for cfg in categories}
    rows = [("numerical", col, 0) for col in range(feature_config["n_features"]) if col not in categorical_columns]
    rows.extend(
        ("categorical", cfg["column_index"], embedding_idx)
        for cfg in categories
        for embedding_idx in range(cfg["embedding_dim"])
    )
    return rows


def _expand_embedding_params(
    current_model_params: Dict[str, Any],
    template_model_params: Dict[str, Any],
    current_feature_config: Dict[str, Any],
    template_feature_config: Dict[str, Any],
    action_id: str,
    obj_idx: Optional[int] = None,
) -> None:
    """Expand embedding parameters in-place to match template's categorical features.

    Handles two scenarios:
    1. New categorical feature (present in template, absent in current): embedding copied from template.
    2. Grown cardinality with same embedding_dim: new category rows appended from template.

    An existing categorical feature's ``embedding_dim`` always comes from ``current``, never the
    template: the template's value is freshly re-derived on every build and isn't guaranteed stable
    across versions, while ``embedding_dim`` is baked into already-fitted weights. Only a genuinely new
    column (absent from ``current``) takes its width from the template. ``template_feature_config`` is
    mutated in place so the caller's reconstructed template mab agrees with the resulting weights.

    Still raises ValueError if the cardinality itself changes and lands on an incompatible width -
    that's a real retrain-from-scratch case, not a re-derivation artifact.

    Parameters
    ----------
    current_model_params : Dict[str, Any]
        Current action model_params dict, modified in-place.
    template_model_params : Dict[str, Any]
        Template action model_params dict.
    current_feature_config : Dict[str, Any]
        Current action feature_config dict.
    template_feature_config : Dict[str, Any]
        Template action feature_config dict, modified in-place (embedding_dim reconciled to current's).
    action_id : str
        Action ID for error messages.
    obj_idx : Optional[int]
        Objective index for MO models, or None for SO models.

    Raises
    ------
    ValueError
        If an existing categorical feature's cardinality changes and its embedding_dim disagrees.
    """
    template_cats = template_feature_config.get("categorical_features_configs", [])
    if not template_cats:
        # ponytail: clear stale embedding payloads so model_params stays consistent with the new feature_config
        for outer_key in ("embedding_params", "embedding_params_init"):
            current_model_params.pop(outer_key, None)
        return

    current_cats = current_feature_config.get("categorical_features_configs", [])
    prefix = f" (objective {obj_idx})" if obj_idx is not None else ""

    # column_index  (list_position, config) for current categorical features
    current_cat_by_col = {cfg["column_index"]: (i, cfg) for i, cfg in enumerate(current_cats)}

    # Reconcile embedding_dim for existing categorical features: current's deployed width wins.
    for tpl_cfg in template_cats:
        col_idx = tpl_cfg["column_index"]
        if col_idx in current_cat_by_col:
            _, cur_cfg = current_cat_by_col[col_idx]
            if tpl_cfg["embedding_dim"] != cur_cfg["embedding_dim"]:
                if tpl_cfg["cardinality"] != cur_cfg["cardinality"]:
                    raise ValueError(
                        f"Cannot change embedding_dim for categorical feature at column {col_idx} "
                        f"in action '{action_id}'{prefix}: "
                        f"{cur_cfg['embedding_dim']} -> {tpl_cfg['embedding_dim']}. "
                        "Changing embedding_dim requires retraining from scratch."
                    )
                logger.warning(
                    f"Template's embedding_dim for categorical feature at column {col_idx} in action "
                    f"'{action_id}'{prefix} ({tpl_cfg['embedding_dim']}) disagrees with the deployed "
                    f"model's ({cur_cfg['embedding_dim']}) at the same cardinality; keeping the "
                    "deployed width."
                )
                tpl_cfg["embedding_dim"] = cur_cfg["embedding_dim"]

    # Expand both embedding_params and embedding_params_init (outer frozen copy)
    for outer_key in ("embedding_params", "embedding_params_init"):
        tpl_ep = template_model_params.get(outer_key)
        if tpl_ep is None:
            continue

        # Capture original current embedding data before any writes
        cur_ep = current_model_params.get(outer_key) or {}

        for inner_key in ("embeddings", "embeddings_init"):
            tpl_list = tpl_ep.get(inner_key, [])
            cur_list = cur_ep.get(inner_key, [])

            new_list = []
            for tpl_idx, tpl_cfg in enumerate(template_cats):
                col_idx = tpl_cfg["column_index"]
                if tpl_idx >= len(tpl_list):
                    continue
                tpl_emb = tpl_list[tpl_idx]

                if col_idx in current_cat_by_col:
                    cur_pos, _ = current_cat_by_col[col_idx]
                    if cur_pos < len(cur_list):
                        # Resize the template priors to the deployed width while retaining
                        # its distribution fields (e.g. StudentT's nu).
                        if (
                            tpl_cfg["cardinality"] == current_cats[cur_pos]["cardinality"]
                            and len(tpl_emb["mu"][0]) != tpl_cfg["embedding_dim"]
                        ):
                            target_width = tpl_cfg["embedding_dim"]
                            for field_name, value in tpl_emb.items():
                                if isinstance(value, list) and value and isinstance(value[0], list):
                                    tpl_emb[field_name] = [
                                        row[:target_width] + row[-1:] * max(0, target_width - len(row)) for row in value
                                    ]
                        # Existing categorical: expand cardinality rows if needed
                        cur_emb = {k: v for k, v in cur_list[cur_pos].items()}
                        _sync_and_expand_dist_params(cur_emb, tpl_emb)
                        new_list.append(cur_emb)
                    else:
                        new_list.append({k: v for k, v in tpl_emb.items()})
                else:
                    # New categorical feature: copy embedding from template
                    new_list.append({k: v for k, v in tpl_emb.items()})

            if current_model_params.get(outer_key) is None:
                current_model_params[outer_key] = {}
            current_model_params[outer_key][inner_key] = new_list


def _validate_hidden_dims(
    src_dims: List[int],
    tgt_dims: List[int],
    action_id: str,
    obj_idx: Optional[int] = None,
) -> None:
    """Validate that hidden layer dimensions are compatible for expansion.

    Parameters
    ----------
    src_dims : List[int]
        Source hidden layer dimensions.
    tgt_dims : List[int]
        Target hidden layer dimensions.
    action_id : str
        Action ID for error messages.
    obj_idx : Optional[int]
        Objective index for MO models, or None for SO models.

    Raises
    ------
    ValueError
        If the number of hidden layers differs, or if any hidden layer dimension is reduced.
    """
    prefix = f" (objective {obj_idx})" if obj_idx is not None else ""
    if len(src_dims) != len(tgt_dims):
        raise ValueError(
            f"Cannot change the number of hidden layers for action '{action_id}'{prefix}: "
            f"{len(src_dims)} -> {len(tgt_dims)}. "
            "Add or remove hidden layers by creating a new MAB from scratch."
        )
    for layer_idx, (src_dim, tgt_dim) in enumerate(zip(src_dims, tgt_dims)):
        if tgt_dim < src_dim:
            raise ValueError(
                f"Cannot reduce hidden layer {layer_idx} for action '{action_id}'{prefix}: "
                f"{src_dim} -> {tgt_dim}. Cannot reduce hidden dimensions."
            )


def _expand_with_template_weights(
    current_cmab: BaseCmabBernoulli,
    template_cmab: BaseCmabBernoulli,
) -> Tuple[BaseCmabBernoulli, BaseCmabBernoulli]:
    """Expand current CMAB to match template's input dimension using template's weights for new features.

    Also returns a reconciled template: ``_expand_embedding_params`` mutates the template's
    ``feature_config`` in place to match the deployed embedding_dim (see its docstring). Use the
    returned template, not the original ``template_cmab``, for the merge - the mutation lives only in
    this function's local copy.

    Parameters
    ----------
    current_cmab : BaseCmabBernoulli
        CMAB with smaller input dimension.
    template_cmab : BaseCmabBernoulli
        Template CMAB with larger input dimension.

    Returns
    -------
    expanded_cmab : BaseCmabBernoulli
        Expanded CMAB where existing feature weights and hidden units are preserved from current,
        and new feature/hidden-unit connections are initialized from template.
    reconciled_template_cmab : BaseCmabBernoulli
        ``template_cmab`` with existing categorical columns' ``embedding_dim`` reconciled to
        ``current_cmab``'s. Use this, not the original ``template_cmab``, for the subsequent merge.
    """
    current_dim = current_cmab.input_dim
    template_dim = template_cmab.input_dim
    n_new_features = template_dim - current_dim

    if n_new_features > 0:
        logger.info(
            f"Expanding current CMAB from {current_dim} to {template_dim} features "
            f"using template's weights for {n_new_features} new feature(s)"
        )

    # Validate hidden layer architecture changes for overlapping actions
    for action_id in set(current_cmab.actions.keys()) & set(template_cmab.actions.keys()):
        src_model = current_cmab.actions[action_id]
        tgt_model = template_cmab.actions[action_id]
        if isinstance(src_model, BaseQuantitativeBayesianNeuralNetwork):
            _validate_quantitative_model(src_model, tgt_model, action_id)
            src_model, tgt_model = src_model.bnn, tgt_model.bnn
        if isinstance(src_model, BaseModelMO):
            if len(src_model.models) != len(tgt_model.models):
                raise ValueError(
                    f"Cannot expand action '{action_id}': number of objectives mismatch "
                    f"(current: {len(src_model.models)}, template: {len(tgt_model.models)})."
                )
            for obj_idx, (src_obj, tgt_obj) in enumerate(zip(src_model.models, tgt_model.models)):
                if isinstance(src_obj, BaseBayesianNeuralNetwork):
                    _validate_hidden_dims(src_obj.hidden_dim_list, tgt_obj.hidden_dim_list, action_id, obj_idx)
        elif isinstance(src_model, BaseBayesianNeuralNetwork):
            _validate_hidden_dims(src_model.hidden_dim_list, tgt_model.hidden_dim_list, action_id)

    # Get state dicts
    current_state = _get_state_dict(current_cmab)
    template_state = _get_state_dict(template_cmab)

    current_actions = current_state["actions_manager"]["meta_model"]["actions"]
    template_actions = template_state["actions_manager"]["meta_model"]["actions"]

    # For each overlapping action, expand by appending template's new features
    for action_id in set(current_actions.keys()) & set(template_actions.keys()):
        current_action = current_actions[action_id]
        template_action = template_actions[action_id]
        action_model = current_cmab.actions[action_id]

        if isinstance(action_model, BaseModelMO):
            # Multi-objective: each objective has its own BNN model
            for model_idx in range(len(current_action["models"])):
                if model_idx >= len(template_action["models"]):
                    continue
                original_template_config = copy.deepcopy(template_action["models"][model_idx]["feature_config"])
                _expand_embedding_params(
                    current_action["models"][model_idx]["model_params"],
                    template_action["models"][model_idx]["model_params"],
                    current_action["models"][model_idx]["feature_config"],
                    template_action["models"][model_idx]["feature_config"],
                    action_id,
                    model_idx,
                )
                _expand_bnn_weights(
                    current_action["models"][model_idx]["model_params"],
                    template_action["models"][model_idx]["model_params"],
                    current_action["models"][model_idx]["feature_config"],
                    template_action["models"][model_idx]["feature_config"],
                    original_template_config,
                )
        elif isinstance(action_model, (BaseBayesianNeuralNetwork, BaseQuantitativeBayesianNeuralNetwork)):
            if isinstance(action_model, BaseQuantitativeBayesianNeuralNetwork):
                current_action, template_action = current_action["bnn"], template_action["bnn"]
            # Single-objective BNN
            original_template_config = copy.deepcopy(template_action["feature_config"])
            _expand_embedding_params(
                current_action["model_params"],
                template_action["model_params"],
                current_action["feature_config"],
                template_action["feature_config"],
                action_id,
            )
            _expand_bnn_weights(
                current_action["model_params"],
                template_action["model_params"],
                current_action["feature_config"],
                template_action["feature_config"],
                original_template_config,
            )
        else:
            raise TypeError(
                f"Unsupported model type for feature expansion: {type(action_model).__name__}. "
                "Only BNN-based CMAB models support input dimension expansion."
            )

    return (
        _reconstruct_mab(type(current_cmab), current_state),
        _reconstruct_mab(type(template_cmab), template_state),
    )


@validate_call
def edit_model_on_the_fly(
    current_mab: BaseMab,
    new_mab: BaseMab,
) -> BaseMab:
    """Update MAB configuration and actions using new_mab as template.

    Uses new_mab to define which actions exist and their configuration (editable parameters),
    while preserving learned state (non-editable parameters) from current_mab for overlapping
    actions. This is useful for transfer learning scenarios where you want to:
    - Update hyperparameters while keeping learned weights
    - Add or remove actions while preserving knowledge of existing ones
    - Change model configuration without retraining from scratch
    - Add new input features to CMAB models while preserving existing feature weights

    Model Compatibility Validation
    -------------------------------
    Transfer learning requires structural compatibility between models. The function validates
    that overlapping actions have compatible model structures using a 3-tier system:

    **STRUCTURAL_IMMUTABLE (must match - raises ValueError):**
        - activation: Activation function (tanh, relu, sigmoid, gelu)
        - use_residual_connections: Whether skip connections are used
        - fit_reward_standardization (Gaussian models): Whether reward_loc / reward_scale are fitted or fixed.
          The source's loc / scale are carried over with the weights, which were trained relative to them.

    Bernoulli and Gaussian (continuous-reward) bandits cannot be merged (raises TypeError).

    **CONFIGURABLE_MUTABLE (safe to change):**
        - update_kwargs: Training hyperparameters (epochs, learning rate, etc.)
        - use_layerwise_scaling: Only affects initialization
        - epsilon, delta: Exploration parameters

    For Beta models (simple Bernoulli), no structural validation is needed as they only
    store n_successes and n_failures counts.

    For CMABs, architecture changes are handled in a single pass:
    - More input features, same hidden dims: expands first-layer input rows from template
    - Same input features, larger hidden dims: expands all layers' output columns from template
    - Both more features and larger hidden dims: expands rows and columns simultaneously
    - New categorical feature appended to feature vector: embedding copied from template
    - Grown cardinality (same embedding_dim): new category rows appended to embedding from template
    - Fewer input features: raises ValueError (cannot reduce dimensions)
    - Smaller hidden dims: raises ValueError (cannot reduce hidden dimensions)
    - Changed embedding_dim on existing categorical: raises ValueError (requires retraining)

    The resulting MAB will have:
    - Actions: All actions from new_mab
    - Configuration: All parameters from new_mab (epsilon, delta, update_kwargs, etc.)
    - Learned state: For actions that exist in both MABs, transferable parameters
      (n_successes, n_failures, model_params, bias_calibrated) from current_mab. ``bias_calibrated`` is
      cleared if new_mab does not calibrate the output bias (``calibrate_output_bias=False``). When calibration
      is enabled, transferred biases with observed rewards are marked calibrated to prevent reinitialization.
      Cold arms still calibrate on their first update. This also applies per objective and to quantitative BNNs.
    - Strategy: From new_mab
    - Input features (CMAB): Existing features from current_mab + new features from template

    Parameters
    ----------
    current_mab : BaseMab
        MAB with current actions and learned state.
    new_mab : BaseMab
        MAB defining desired actions and configuration.

    Returns
    -------
    updated_mab : BaseMab
        New MAB with actions from new_mab, configuration from new_mab,
        and learned state from current_mab for overlapping actions.

    Raises
    ------
    TypeError
        If MAB classes don't match.
    ValueError
        If template CMAB has fewer features than current CMAB, or if overlapping actions
        have incompatible model structures (different activation or residual connections).

    Examples
    --------
    >>> from pybandits.smab import SmabBernoulli
    >>> from pybandits.cmab import CmabBernoulli
    >>> from pybandits.strategy import ClassicBandit
    >>>
    >>> # Example 1: Simple MAB - update actions
    >>> current = SmabBernoulli.cold_start(action_ids={'a1', 'a2'}, strategy=ClassicBandit())
    >>> current.update(actions=['a1', 'a1'], rewards=[1, 1])  # Train a1
    >>> new = SmabBernoulli.cold_start(action_ids={'a1', 'a3'}, strategy=ClassicBandit())
    >>> merged = edit_model_on_the_fly(current, new)
    >>> len(merged.actions)
    2
    >>> merged.actions['a1'].n_successes  # Learned state from current
    3
    >>> merged.actions['a3'].n_successes  # Cold start from new
    1
    >>>
    >>> # Example 2: CMAB - update hyperparameters (ALLOWED)
    >>> current = CmabBernoulli.cold_start(action_ids={'a1'}, n_features=5,
    ...                                      activation='relu', update_kwargs={'fit': {'n': 50}})
    >>> # ... train current ...
    >>> new = CmabBernoulli.cold_start(action_ids={'a1'}, n_features=5,
    ...                                 activation='relu', update_kwargs={'fit': {'n': 200}})
    >>> merged = edit_model_on_the_fly(current, new)  # Success - only hyperparameters changed
    >>>
    >>> # Example 3: CMAB - incompatible activation (RAISES ValueError)
    >>> current = CmabBernoulli.cold_start(action_ids={'a1'}, n_features=5, activation='relu')
    >>> new = CmabBernoulli.cold_start(action_ids={'a1'}, n_features=5, activation='tanh')
    >>> try:
    ...     merged = edit_model_on_the_fly(current, new)
    ... except ValueError as e:
    ...     print("Error: activation mismatch prevents transfer")
    """
    _validate_mab_compatibility(current_mab, new_mab)

    # For CMABs, expand current to match template's architecture (input dim and/or hidden dims).
    # _expand_with_template_weights is a no-op when dimensions already match.
    if isinstance(current_mab, BaseCmabBernoulli) and isinstance(new_mab, BaseCmabBernoulli):
        overlapping_actions = set(current_mab.actions.keys()) & set(new_mab.actions.keys())
        if overlapping_actions:
            try:
                current_dim = current_mab.input_dim
                new_dim = new_mab.input_dim

                if new_dim < current_dim:
                    raise ValueError(
                        f"Template MAB has fewer features ({new_dim}) than current MAB ({current_dim}). "
                        "Cannot reduce feature dimensions. Template must have same or more features."
                    )
                current_mab, new_mab = _expand_with_template_weights(current_mab, new_mab)
            except (StopIteration, AttributeError):
                # No actions or not a CMAB with input_dim, proceed normally
                pass

    # Merge using new_mab as template with learned state transfer from current_mab
    merged_mab = _merge_mabs(current_mab, new_mab)

    logger.info(
        f"Updated MAB using new_mab as template. "
        f"Final MAB has {len(merged_mab.actions)} action(s) with new_mab's configuration "
        f"and current_mab's learned state for overlapping actions."
    )

    return merged_mab
