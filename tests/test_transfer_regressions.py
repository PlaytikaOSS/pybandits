"""Regressions for feature expansion and quantitative state migration."""

import json
from typing import Any, Dict

import numpy as np
import pytest

from pybandits.cmab import CmabBernoulli
from pybandits.quantitative_model import QuantitativeBayesianNeuralNetwork
from pybandits.transfer import edit_model_on_the_fly

ACTION_ID = "a1"
CATEGORY_COUNT = 12
QUANTITY_DIM = 1
OLD_CONTEXT_FEATURES = 1
NEW_CONTEXT_FEATURES = 2
OLD_VERSION = "9.1.0"
CURRENT_VERSION = "9.1.1"
SENTINEL_WEIGHT = 10.0


def _quantitative_cmab(
    n_features: int, action_id: str, category_count: int, dist_type: str = "studentt"
) -> CmabBernoulli:
    """Create a quantitative arm with a categorical context feature."""
    return CmabBernoulli(
        actions={
            action_id: QuantitativeBayesianNeuralNetwork.cold_start(
                dimension=QUANTITY_DIM,
                n_features=n_features,
                categorical_features={0: category_count},
                base_model_cold_start_kwargs={"dist_type": dist_type},
            )
        }
    )


def _bnn_state(cmab: CmabBernoulli, action_id: str) -> Dict[str, Any]:
    """Return the serialized inner BNN of a quantitative arm."""
    return json.loads(cmab.get_state()[1])["actions_manager"]["meta_model"]["actions"][action_id]["bnn"]


def test_quantitative_feature_expansion_preserves_embedding_rows(
    action_id: str = ACTION_ID,
    category_count: int = CATEGORY_COUNT,
    old_context_features: int = OLD_CONTEXT_FEATURES,
    new_context_features: int = NEW_CONTEXT_FEATURES,
    sentinel_weight: float = SENTINEL_WEIGHT,
) -> None:
    """Appending a numerical feature leaves the learned categorical input rows in place."""
    source = _quantitative_cmab(old_context_features, action_id, category_count)
    source_state = json.loads(source.get_state()[1])
    source_bnn = source_state["actions_manager"]["meta_model"]["actions"][action_id]["bnn"]
    weights = source_bnn["model_params"]["bnn_layer_params"][0]["weight"]["mu"]
    for row_index, row in enumerate(weights):
        weights[row_index] = [sentinel_weight + row_index for _ in row]
    source = CmabBernoulli.from_state(json.dumps(source_state))
    template = _quantitative_cmab(new_context_features, action_id, category_count)
    source_rows = _bnn_state(source, action_id)["model_params"]["bnn_layer_params"][0]["weight"]["mu"]
    template_rows = _bnn_state(template, action_id)["model_params"]["bnn_layer_params"][0]["weight"]["mu"]

    result = edit_model_on_the_fly(source, template)
    result_rows = _bnn_state(result, action_id)["model_params"]["bnn_layer_params"][0]["weight"]["mu"]

    # Layout: quantity, appended numerical feature, existing embedding coordinates.
    assert result_rows[0] == source_rows[0]
    assert result_rows[1] == template_rows[1]
    assert result_rows[2:] == source_rows[1:]


@pytest.mark.parametrize("width_change", [-1, 1])
def test_reconciled_embedding_width_matches_all_model_parameters(
    width_change: int,
    action_id: str = ACTION_ID,
    category_count: int = CATEGORY_COUNT,
    old_context_features: int = OLD_CONTEXT_FEATURES,
    new_context_features: int = NEW_CONTEXT_FEATURES,
    sample_category: int = 0,
    sample_numerical: float = 0.0,
    sample_quantity: float = 1.0,
    sample_seed: int = 1,
) -> None:
    """A re-derived template embedding width cannot change the deployed model's shape."""
    source = _quantitative_cmab(old_context_features, action_id, category_count)
    template = _quantitative_cmab(new_context_features, action_id, category_count)
    template_state = json.loads(template.get_state()[1])
    bnn = template_state["actions_manager"]["meta_model"]["actions"][action_id]["bnn"]
    category = bnn["feature_config"]["categorical_features_configs"][0]
    category["embedding_dim"] += width_change
    for params_key in ("bnn_layer_params", "bnn_layer_params_init"):
        first_weight = bnn["model_params"][params_key][0]["weight"]
        for field, value in first_weight.items():
            if isinstance(value, list) and value and isinstance(value[0], list):
                first_weight[field] = value + [value[-1].copy()] if width_change > 0 else value[:-1]
    for params_key in ("embedding_params", "embedding_params_init"):
        for list_key in ("embeddings", "embeddings_init"):
            embedding = bnn["model_params"][params_key][list_key][0]
            for field, value in embedding.items():
                if isinstance(value, list) and value and isinstance(value[0], list):
                    embedding[field] = (
                        [row + row[-1:] for row in value] if width_change > 0 else [row[:-1] for row in value]
                    )
    template = CmabBernoulli.from_state(json.dumps(template_state))

    result = edit_model_on_the_fly(source, template)
    result_bnn = _bnn_state(result, action_id)
    deployed_width = _bnn_state(source, action_id)["feature_config"]["categorical_features_configs"][0]["embedding_dim"]
    assert result_bnn["feature_config"]["categorical_features_configs"][0]["embedding_dim"] == deployed_width
    expected_rows = new_context_features + QUANTITY_DIM - 1 + deployed_width
    for params_key in ("bnn_layer_params", "bnn_layer_params_init"):
        assert len(result_bnn["model_params"][params_key][0]["weight"]["mu"]) == expected_rows
    for params_key in ("embedding_params", "embedding_params_init"):
        for list_key in ("embeddings", "embeddings_init"):
            embedding = result_bnn["model_params"][params_key][list_key][0]
            assert len(embedding["mu"][0]) == deployed_width
    probability_function, _ = result.actions[action_id].sample_proba(
        context=np.asarray([[sample_category, sample_numerical]]), rng=np.random.default_rng(sample_seed)
    )[0]
    assert np.isfinite(probability_function(sample_quantity)).all()


@pytest.mark.parametrize("source_dist,template_dist", [("normal", "studentt"), ("studentt", "normal")])
@pytest.mark.parametrize("width_change", [-1, 1])
def test_reconciled_embedding_width_preserves_template_distribution(
    source_dist: str, template_dist: str, width_change: int
) -> None:
    """Reconcile embedding width without dropping a requested distribution change."""
    source = _quantitative_cmab(OLD_CONTEXT_FEATURES, ACTION_ID, CATEGORY_COUNT, source_dist)
    template = _quantitative_cmab(NEW_CONTEXT_FEATURES, ACTION_ID, CATEGORY_COUNT, template_dist)
    template_state = json.loads(template.get_state()[1])
    bnn = template_state["actions_manager"]["meta_model"]["actions"][ACTION_ID]["bnn"]
    bnn["feature_config"]["categorical_features_configs"][0]["embedding_dim"] += width_change
    for params_key in ("bnn_layer_params", "bnn_layer_params_init"):
        first_weight = bnn["model_params"][params_key][0]["weight"]
        for field, value in first_weight.items():
            if isinstance(value, list) and value and isinstance(value[0], list):
                first_weight[field] = value + [value[-1].copy()] if width_change > 0 else value[:-1]
    for params_key in ("embedding_params", "embedding_params_init"):
        for list_key in ("embeddings", "embeddings_init"):
            embedding = bnn["model_params"][params_key][list_key][0]
            for field, value in embedding.items():
                if isinstance(value, list) and value and isinstance(value[0], list):
                    embedding[field] = (
                        [row + row[-1:] for row in value] if width_change > 0 else [row[:-1] for row in value]
                    )
            if template_dist == "studentt":
                embedding["nu"] = [[7.0 for _ in row] for row in embedding["nu"]]
    template = CmabBernoulli.from_state(json.dumps(template_state))

    result = edit_model_on_the_fly(source, template)
    source_bnn = _bnn_state(source, ACTION_ID)
    result_bnn = _bnn_state(result, ACTION_ID)
    width = source_bnn["feature_config"]["categorical_features_configs"][0]["embedding_dim"]
    for params_key in ("embedding_params", "embedding_params_init"):
        for list_key in ("embeddings", "embeddings_init"):
            learned = source_bnn["model_params"][params_key][list_key][0]
            embedding = result_bnn["model_params"][params_key][list_key][0]
            assert set(embedding) == ({"mu", "sigma", "nu"} if template_dist == "studentt" else {"mu", "sigma"})
            assert embedding["mu"] == learned["mu"]
            assert embedding["sigma"] == learned["sigma"]
            assert all(len(row) == width for row in embedding["mu"])
            if template_dist == "studentt":
                assert all(all(value == 7.0 for value in row) for row in embedding["nu"])


def test_from_old_state_accepts_quantitative_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    action_id: str = ACTION_ID,
    category_count: int = CATEGORY_COUNT,
    old_context_features: int = OLD_CONTEXT_FEATURES,
    old_version: str = OLD_VERSION,
    current_version: str = CURRENT_VERSION,
) -> None:
    """A 9.1.0 quantitative snapshot is already nested and needs no flat BNN inference."""
    source = _quantitative_cmab(old_context_features, action_id, category_count)
    # The local interpreter has an older installed package; exercise this PR's version boundary.
    monkeypatch.setattr(CmabBernoulli, "_current_supported_version_th", current_version)
    state = json.loads(source.get_state()[1])
    state["version"] = old_version

    result = CmabBernoulli.from_old_state(json.dumps(state))

    assert _bnn_state(result, action_id) == _bnn_state(source, action_id)
