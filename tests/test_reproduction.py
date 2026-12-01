"""Published result files alone must not skip training in a fresh clone."""
import json
import pytest


def test_training_requires_the_local_checkpoint_to_skip(tmp_path, monkeypatch):
    from novel_tokens import training
    results = tmp_path / "results"
    store = tmp_path / "external"
    run = "fresh-checkout"
    directory = results / run
    directory.mkdir(parents=True)
    spec = dict(run=run,arm="symbols",task="cups",seed=17,initial=None,delayed=False,warm=None,updates=1)
    (directory/"complete.json").write_text(json.dumps({"spec":spec}),encoding="utf-8")
    monkeypatch.setattr(training,"RESULTS",results)
    monkeypatch.setattr(training,"STORE",store)

    def construct(*args):
        raise RuntimeError("constructing local policy")

    monkeypatch.setattr(training,"Policy",construct)
    with pytest.raises(RuntimeError,match="constructing local policy"):
        training._train(**spec)
    checkpoint = training.checkpoint_path(run)
    checkpoint.mkdir(parents=True)
    (checkpoint/"adapter.safetensors").touch()
    (checkpoint/"experiment.json").touch()
    training._train(**spec)
