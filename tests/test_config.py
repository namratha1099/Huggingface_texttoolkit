from toolkit import config

# Read here, at import time, because later tests swap in tiny models.
MODEL_NAMES = [*config.MODELS.values(), *config.TRANSLATION_MODELS.values()]
TRANSLATION_NAMES = list(config.TRANSLATION_MODELS.values())


def test_every_model_has_a_full_hub_name():
    assert all(name.count("/") == 1 for name in MODEL_NAMES)


def test_translation_models_use_the_safe_file_format():
    assert set(config.MODEL_REVISIONS) == set(TRANSLATION_NAMES)


def test_summary_lengths_make_sense():
    for shortest, longest in config.SUMMARY_LENGTHS.values():
        assert 0 < shortest < longest
