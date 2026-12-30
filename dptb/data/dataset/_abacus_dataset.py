from typing import Dict, Any, List, Callable, Union, Optional
import os

import numpy as np
import h5py

from .. import (
    AtomicData,
    AtomicDataDict,
)

from ..transforms import TypeMapper, OrbitalMapper
from ._base_datasets import AtomicDataset, AtomicInMemoryDataset
#from dptb.nn.hamiltonian import E3Hamiltonian
from dptb.data.interfaces.ham_to_feature import block_to_feature

orbitalLId = {0:"s", 1:"p", 2:"d", 3:"f"}
_BAND_LABELS = ("kpoints", "eigenvalues")


def _abacus_h5_reader(data, AtomicData_options):
    options = dict(AtomicData_options)
    if all(key in data for key in _BAND_LABELS):
        # Let AtomicData wrap the band labels as nested tensors for batching.
        options[AtomicDataDict.KPOINT_KEY] = data["kpoints"][:]
        options[AtomicDataDict.ENERGY_EIGENVALUE_KEY] = data["eigenvalues"][:]

    atomic_data = AtomicData.from_points(
        pos = data["pos"][:],
        cell = data["cell"][:],
        atomic_numbers = data["atomic_numbers"][:],
        **options,
    )
    if "hamiltonian_blocks" in data:
        basis = {}
        for key, value in data["basis"].items(): 
            basis[key] = [(f"{i+1}" + orbitalLId[l]) for i, l in enumerate(value)]
        idp = OrbitalMapper(basis)
        # e3 = E3Hamiltonian(idp=idp, decompose=True)
        block_to_feature(atomic_data, idp, data.get("hamiltonian_blocks", False), data.get("overlap_blocks", False))
        # with torch.no_grad():
        #     atomic_data = e3(atomic_data.to_dict())
        # atomic_data = AtomicData.from_dict(atomic_data)

    return atomic_data


def _read_abacus_manifest(preprocess_dir, file_names, *, atomic_data_options=None):
    """Validate band label availability, reading only HDF5 keys unless loading frames."""
    data = []
    labeled_file = None
    unlabeled = None
    for name in file_names:
        with h5py.File(os.path.join(preprocess_dir, name), "r") as frame:
            missing = [key for key in _BAND_LABELS if key not in frame]
            if missing:
                unlabeled = (name, ", ".join(missing))
            else:
                labeled_file = name

            if labeled_file is not None and unlabeled is not None:
                unlabeled_file, missing_labels = unlabeled
                raise ValueError(
                    "Mixed band label availability in ABACUS HDF5 files. "
                    f"'{labeled_file}' contains both kpoints and eigenvalues, "
                    f"but '{unlabeled_file}' is missing {missing_labels}."
                )
            if atomic_data_options is not None:
                data.append(_abacus_h5_reader(frame, atomic_data_options))
    return data


# Lazy loading class, built for large dataset.

class ABACUSDataset(AtomicDataset):
    """Check band label consistency at construction and load frames on demand."""

    def __init__(
            self,
            root: str,
            preprocess_dir: str,
            AtomicData_options: Dict[str, Any] = {},
            type_mapper: Optional[TypeMapper] = None,
    ):
        super().__init__(root=root, type_mapper=type_mapper)
        self.preprocess_dir = preprocess_dir
        self.file_name = np.loadtxt(os.path.join(self.preprocess_dir, 'AtomicData_file.txt'), dtype=str)
        self.AtomicData_options = AtomicData_options
        self.num_examples = len(self.file_name)
        _read_abacus_manifest(self.preprocess_dir, self.file_name)

    def get(self, idx):
        name = self.file_name[idx]
        h5_file = os.path.join(self.preprocess_dir, name)
        with h5py.File(h5_file, "r") as frame:
            return _abacus_h5_reader(frame, self.AtomicData_options)
    
    def len(self) -> int:
        return self.num_examples
    
# In memory version.

class ABACUSInMemoryDataset(AtomicInMemoryDataset):
    """Load a manifest whose HDF5 frames all have the band label pair or all lack it."""

    def __init__(
            self,
            root: str,
            preprocess_dir: str,
            url: Optional[str] = None,
            AtomicData_options: Dict[str, Any] = {},
            include_frames: Optional[List[int]] = None,
            type_mapper: TypeMapper = None,
    ):
        self.preprocess_dir = preprocess_dir
        self.file_name = np.loadtxt(os.path.join(self.preprocess_dir, 'AtomicData_file.txt'), dtype=str)

        super(ABACUSInMemoryDataset, self).__init__(
            file_name=self.file_name,
            url=url,
            root=root,
            AtomicData_options=AtomicData_options,
            include_frames=include_frames,
            type_mapper=type_mapper,
        )

    def get_data(self):
        return _read_abacus_manifest(
            self.preprocess_dir, self.file_name, atomic_data_options=self.AtomicData_options
        )
    
    @property
    def raw_file_names(self):
        return "AtomicData.h5"

    @property
    def raw_dir(self):
        return self.root
