import numpy as np
import pytest

from scripts.run_qwen38_shared_calibration import validate_router_accumulator_shapes


def test_router_accumulators_use_saved_model_layer_count():
    arrays = {
        "original_selected_count": np.zeros((48, 512), dtype=np.int64),
        "selection_lost_count": np.zeros((1, 48, 512), dtype=np.int64),
    }

    validate_router_accumulator_shapes(
        arrays,
        num_layers=48,
        num_experts=512,
        num_variance_multipliers=1,
    )


def test_router_accumulator_rejects_untrimmed_reserved_layers():
    arrays = {
        "original_selected_count": np.zeros((64, 512), dtype=np.int64),
        "selection_lost_count": np.zeros((1, 64, 512), dtype=np.int64),
    }

    with pytest.raises(RuntimeError, match=r"expected \(48, 512\)"):
        validate_router_accumulator_shapes(
            arrays,
            num_layers=48,
            num_experts=512,
            num_variance_multipliers=1,
        )
