import h5py
import numpy as np
import pytest
import torch

from dptb.data import ABACUSDataset, ABACUSInMemoryDataset, AtomicDataDict, DataLoader


def _write_frame(path, **labels):
    with h5py.File(path, "w") as data:
        data["pos"] = [[0.0, 0.0, 0.0], [0.75, 0.0, 0.0]]
        data["cell"] = 5.0 * np.eye(3)
        data["atomic_numbers"] = [1, 1]
        for key, value in labels.items():
            data[key] = value


@pytest.mark.regression
@pytest.mark.parametrize("dataset_class", [ABACUSDataset, ABACUSInMemoryDataset])
def test_abacus_hdf5_band_labels_per_frame(tmp_path, dataset_class):
    kpoints = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]
    eigenvalues = [[-3.0, 2.0], [-2.0, 3.0]]
    (tmp_path / "AtomicData_file.txt").write_text("frame1.h5\nframe2.h5\n")
    for n in (1, 2):
        _write_frame(
            tmp_path / f"frame{n}.h5", kpoints=kpoints[:n], eigenvalues=eigenvalues[:n]
        )

    dataset = dataset_class(
        root=str(tmp_path),
        preprocess_dir=str(tmp_path),
        AtomicData_options={"r_max": 1.0, "pbc": True},
    )
    batch = next(iter(DataLoader(dataset, batch_size=2)))
    for i, n in enumerate((1, 2)):
        torch.testing.assert_close(
            batch[AtomicDataDict.KPOINT_KEY][i], torch.tensor(kpoints[:n])
        )
        torch.testing.assert_close(
            batch[AtomicDataDict.ENERGY_EIGENVALUE_KEY][i], torch.tensor(eigenvalues[:n])
        )


@pytest.mark.regression
@pytest.mark.parametrize("dataset_class", [ABACUSDataset, ABACUSInMemoryDataset])
@pytest.mark.parametrize(
    "labeled_first", [True, False], ids=["labeled-first", "unlabeled-first"]
)
@pytest.mark.parametrize(
    "missing_labels",
    [("kpoints",), ("eigenvalues",), ("kpoints", "eigenvalues")],
)
def test_abacus_rejects_mixed_band_labels(
    tmp_path, dataset_class, labeled_first, missing_labels
):
    labels = {"kpoints": [[0.0, 0.0, 0.0]], "eigenvalues": [[-3.0, 2.0]]}
    _write_frame(tmp_path / "labeled.h5", **labels)
    _write_frame(
        tmp_path / "unlabeled.h5",
        **{key: value for key, value in labels.items() if key not in missing_labels},
    )
    frames = ["labeled.h5", "unlabeled.h5"]
    if not labeled_first:
        frames.reverse()
    (tmp_path / "AtomicData_file.txt").write_text("\n".join(frames) + "\n")

    with pytest.raises(ValueError, match="Mixed band label availability") as exc_info:
        dataset_class(
            root=str(tmp_path),
            preprocess_dir=str(tmp_path),
            AtomicData_options={"r_max": 1.0, "pbc": True},
        )
    assert "labeled.h5' contains both" in str(exc_info.value)
    assert f"unlabeled.h5' is missing {', '.join(missing_labels)}" in str(exc_info.value)


@pytest.mark.regression
@pytest.mark.parametrize("dataset_class", [ABACUSDataset, ABACUSInMemoryDataset])
def test_abacus_loads_frames_without_complete_band_labels(tmp_path, dataset_class):
    (tmp_path / "AtomicData_file.txt").write_text("frame1.h5\nframe2.h5\n")
    _write_frame(tmp_path / "frame1.h5")
    _write_frame(tmp_path / "frame2.h5", kpoints=[[0.0, 0.0, 0.0]])

    dataset = dataset_class(
        root=str(tmp_path),
        preprocess_dir=str(tmp_path),
        AtomicData_options={"r_max": 1.0, "pbc": True},
    )
    assert len(dataset) == 2
    batch = next(iter(DataLoader(dataset, batch_size=2)))
    assert AtomicDataDict.KPOINT_KEY not in batch
    assert AtomicDataDict.ENERGY_EIGENVALUE_KEY not in batch
