import sys
import tempfile
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dataset import get_dataloaders


def _make_mini_dataset(root: Path) -> None:
    for name in ("alice", "bob"):
        folder = root / name
        folder.mkdir()
        Image.new("RGB", (64, 64), color="red").save(folder / f"{name}.jpg")


def test_get_dataloaders_returns_loaders_and_classes():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _make_mini_dataset(root)

        train_loader, val_loader, classes = get_dataloaders(
            data_dir=str(root),
            batch_size=2,
            val_split=0.5,
            img_size=64,
        )

        assert sorted(classes) == ["alice", "bob"]
        assert len(train_loader.dataset) + len(val_loader.dataset) == 2

        batch = next(iter(train_loader))
        images, labels = batch
        assert images.shape[0] <= 2
        assert images.shape[1:] == (3, 64, 64)
