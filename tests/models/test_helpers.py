import pytest

from src.eiq_aaf_connector.models.helpers import OverridableBaseModel


class TestOverridableModel(OverridableBaseModel):
    a: int = 0
    b: int = 0
    c: int


@pytest.mark.parametrize(
    "base_data, override_data, expected_output",
    [
        (
            {"a": 1, "b": 2, "c": 3},
            {"a": 4, "c": 3},
            {"a": 4, "b": 2, "c": 3},
        ),
        (
            {"a": 1, "b": 1, "c": 1},
            {"a": 10, "b": 20, "c": 30},
            {"a": 10, "b": 20, "c": 30},
        ),
        (
            {"a": 5, "b": 5, "c": 5},
            None,
            {"a": 5, "b": 5, "c": 5},
        ),
        (
            {"a": 1, "b": 2, "c": 3},
            {"c": 4},
            {"a": 1, "b": 2, "c": 4},
        ),
        (
            {"a": 1, "c": 3},
            {"c": 4},
            {"a": 1, "b": 0, "c": 4},
        ),
        (
            {"a": 1, "c": 3},
            {"b": 2, "c": 3},
            {"a": 1, "b": 2, "c": 3},
        ),
    ],
)
def test_model_overrides_parametrized(
    base_data: dict,
    override_data: dict | None,
    expected_output: dict,
):
    model_a = TestOverridableModel(**base_data)
    model_b = TestOverridableModel(**override_data) if override_data is not None else None

    result = model_a.with_overrides_model(model_b)

    assert result.model_dump() == expected_output


def test_overridable_base_model_immutability():
    """Test that overriding creates a new instance, not modifying the original"""
    base = TestOverridableModel(a=1, b=2, c=3)
    override = TestOverridableModel(a=999, c=3)

    result = base.with_overrides_model(override)

    # Original should be unchanged
    assert base.a == 1
    assert base.b == 2
    assert base.c == 3

    # Result should have overridden values
    assert result.a == 999
    assert result.b == 2
    assert result.c == 3
