import h5py
import numpy as np
import pytest
import torch

from dptb.data import ABACUSDataset, AtomicDataDict, DataLoader


@pytest.mark.regression
def test_abacus_hdf5_band_labels_per_frame(tmp_path):
    kpoints = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]
    eigenvalues = [[-3.0, 2.0], [-2.0, 3.0]]
    (tmp_path / "AtomicData_file.txt").write_text("frame1.h5\nframe2.h5\n")
    for n in (1, 2):
        with h5py.File(tmp_path / f"frame{n}.h5", "w") as data:
            data["pos"] = [[0.0, 0.0, 0.0], [0.75, 0.0, 0.0]]
            data["cell"] = 5.0 * np.eye(3)
            data["atomic_numbers"] = [1, 1]
            data["kpoints"] = kpoints[:n]
            data["eigenvalues"] = eigenvalues[:n]

    dataset = ABACUSDataset(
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
