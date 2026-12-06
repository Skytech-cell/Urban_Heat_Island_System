"""Tests for centralized configuration defaults."""

from __future__ import annotations

import config


def test_config_paths_and_weights_are_consistent():
    assert config.ROOT_DIR.exists()
    assert config.PAGES_DIR.exists()
    assert 0.0 <= config.FEATURE_CONFIG.satellite_temp_weight <= 1.0
    assert config.CITY_DEFAULTS.default_num_wards > 0
    assert config.MODEL_CONFIG.n_estimators > 0
    assert config.MAP_CONFIG.tile_layer == "OpenStreetMap"
