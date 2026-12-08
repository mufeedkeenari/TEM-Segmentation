import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.engine import train
from src.engine.loss import BCEDiceLoss


def test_plateau_reduces_lr_and_restores_earliest_best_epoch(tmp_path, monkeypatch):
    model = torch.nn.Linear(1, 1, bias=False)
    losses = iter([0.8, 0.6, 0.6, 0.7, 0.7])
    rates = []

    def step(model, loader, criterion, optimizer, device):
        rates.append(optimizer.param_groups[0]["lr"])
        with torch.no_grad():
            model.weight.fill_(len(rates))
        return 0.5

    monkeypatch.setattr(train, "train_epoch", step)
    monkeypatch.setattr(train, "validate", lambda *args: (next(losses), 0.5))
    checkpoint = tmp_path / "weights.pth"
    selected = train.fit(
        model,
        [None],
        [None],
        checkpoint,
        epochs=12,
        lr_patience=0,
        early_stopping_patience=3,
        device="cpu",
    )
    assert rates == pytest.approx([1e-4, 1e-4, 1e-4, 5e-5, 2.5e-5])
    assert selected == 2
    assert model.weight.item() == 2
    loaded = torch.nn.Linear(1, 1, bias=False)
    loaded.load_state_dict(torch.load(checkpoint, weights_only=True))
    assert loaded.weight.item() == 2


def test_invalid_validation_preserves_prior_checkpoint(tmp_path, monkeypatch):
    checkpoint = tmp_path / "weights.pth"
    checkpoint.write_bytes(b"prior run")
    losses = iter([0.5, float("nan")])
    monkeypatch.setattr(train, "train_epoch", lambda *args: 0.3)
    monkeypatch.setattr(train, "validate", lambda *args: (next(losses), 0.4))
    with pytest.raises(ValueError, match="Non-finite validation"):
        train.fit(
            torch.nn.Linear(1, 1), [None], [None], checkpoint, epochs=2, device="cpu"
        )
    assert checkpoint.read_bytes() == b"prior run"


def test_validation_weights_each_frame_equally():
    logits = torch.tensor([2.0, 1.0, -3.0]).reshape(3, 1, 1, 1)
    masks = torch.tensor([0.0, 1.0, 0.0]).reshape(3, 1, 1, 1)
    dataset = TensorDataset(logits, masks)
    model = torch.nn.Identity()
    criterion = BCEDiceLoss()
    loss, dice = train.validate(
        model, DataLoader(dataset, batch_size=2), criterion, "cpu"
    )
    expected = train.validate(
        model, DataLoader(dataset, batch_size=1), criterion, "cpu"
    )
    assert (loss, dice) == pytest.approx(expected)
    assert loss == pytest.approx(sum(criterion(x, y).item() for x, y in dataset) / 3)


def test_training_loop_updates_raw_checkpoint(tmp_path):
    model = torch.nn.Conv2d(1, 1, 1)
    with torch.no_grad():
        model.weight.fill_(0)
        model.bias.fill_(0)
    x = torch.ones((2, 1, 2, 2))
    loader = DataLoader(TensorDataset(x, x), batch_size=1)
    checkpoint = tmp_path / "run" / "weights.pth"
    assert train.fit(model, loader, loader, checkpoint, epochs=2, device="cpu") == 2
    assert model.weight.item() > 0
    assert torch.equal(
        model.weight, torch.load(checkpoint, weights_only=True)["weight"]
    )
