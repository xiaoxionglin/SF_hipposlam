"""Frozen evaluation must not change a running learner's unused reset seeds."""

import sys
from types import SimpleNamespace

import pytest
from sample_factory.utils.attr_dict import AttrDict
from sf_working_directories.IntrMotiv.evaluation import place_fields


@pytest.mark.parametrize("environment", ["openfield_map2_fixed_loc3_fixedlength_noreward", "corridor_geometry_noreward"])
def test_loader_disables_training_cache_before_environment_construction(monkeypatch, tmp_path, environment):
    cfg = AttrDict(env=environment, env_frameskip=8, dmlab_use_level_cache=True)
    module = "sf_working_directories.IntrMotiv.dmlab.train_hipposlam"
    monkeypatch.setitem(sys.modules, module, SimpleNamespace(
        register_dmlab_components=lambda: None, parse_dmlab_args=lambda **kwargs: AttrDict()))
    monkeypatch.setattr(place_fields, "load_from_checkpoint", lambda unused: cfg)

    class ConstructionReached(Exception):
        pass

    def construct(actual, **kwargs):
        assert actual.env == environment
        assert actual.env_frameskip == actual.eval_env_frameskip == 8
        assert actual.dmlab_use_level_cache is False
        raise ConstructionReached

    monkeypatch.setattr(place_fields, "make_env_func_batched", construct)
    with pytest.raises(ConstructionReached):
        place_fields.load_policy_env(tmp_path, 10, False, 0)
