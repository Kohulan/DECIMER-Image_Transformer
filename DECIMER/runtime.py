"""Model files and ONNX Runtime sessions for DECIMER.

- ModelSpec describes one downloadable model: a zip file on Zenodo, its SHA-256,
  the folder it unpacks to and the files that folder must contain.
- ensure_model() downloads, checks and unpacks a model once, with pystow, into
  $PYSTOW_HOME/DECIMER-V3/ (default ~/.data/DECIMER-V3/).
- create_session() opens an ONNX file with a fixed, small number of CPU threads.

Environment variables:
- DECIMER_MODEL_DIR: use model folders from this directory, never download.
- DECIMER_NUM_THREADS: number of threads for each ONNX Runtime session.
"""
import hashlib
import os
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import pystow

PYSTOW_MODULE = "DECIMER-V3"
DEFAULT_NUM_THREADS = 4
_MARKER = ".decimer_source"


@dataclass(frozen=True)
class ModelSpec:
    """One downloadable model."""

    folder: str  # folder name after unpacking, e.g. "decimer_v2_printed_onnx"
    url: str  # URL of the zip file
    sha256: str  # SHA-256 of the zip file
    files: Tuple[str, ...]  # files the folder must contain


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _complete(folder: Path, spec: ModelSpec) -> bool:
    return all((folder / name).is_file() for name in spec.files)


def model_dir(spec: ModelSpec) -> Path:
    """The folder where the files of a model are (or will be) stored."""
    override = os.environ.get("DECIMER_MODEL_DIR")
    if override:
        return Path(override) / spec.folder
    return pystow.join(PYSTOW_MODULE, ensure_exists=False) / spec.folder


def _download_checked(spec: ModelSpec, verbose: bool) -> Path:
    """Download the zip with pystow and check its SHA-256. A damaged or partial
    file is deleted and downloaded again, once."""
    name = f"{spec.folder}.zip"
    for attempt in range(2):
        path = pystow.ensure(PYSTOW_MODULE, url=spec.url, name=name, force=attempt > 0)
        actual = _sha256(path)
        if actual == spec.sha256:
            return path
        path.unlink()
        if verbose:
            print(f"The downloaded file {name} is damaged or incomplete.")
    raise OSError(
        f"{name} from {spec.url} has SHA-256 {actual}, expected {spec.sha256}"
    )


def ensure_model(spec: ModelSpec, verbose: bool = True) -> Path:
    """Return the folder of a model. Download and unpack it first if needed.

    A complete folder is used as it is, without any network access, unless its
    marker file names a different URL or checksum (a new model version): then it is
    downloaded again. A complete folder without a marker (models copied in by hand
    or by an image build) is used as it is. The old folder is only removed once the
    new zip file has been downloaded and checked, so a failed download keeps it.
    """
    folder = model_dir(spec)
    if os.environ.get("DECIMER_MODEL_DIR"):
        if not _complete(folder, spec):
            raise FileNotFoundError(
                f"DECIMER_MODEL_DIR is set, but {folder} does not contain "
                f"{', '.join(spec.files)}"
            )
        return folder

    source = f"{spec.url}\n{spec.sha256}\n"
    marker = folder / _MARKER
    if _complete(folder, spec) and (not marker.is_file() or marker.read_text() == source):
        return folder
    if not spec.url:
        raise RuntimeError(
            f"The ONNX files of the DECIMER model {spec.folder} are not published yet. "
            f"Set DECIMER_MODEL_DIR to a directory that contains {spec.folder}/."
        )

    if verbose:
        print(f"Downloading the DECIMER model {spec.folder} to {folder.parent} ...")
    zip_path = _download_checked(spec, verbose)
    if folder.exists():
        shutil.rmtree(folder)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(zip_path.parent)
    zip_path.unlink()
    if not _complete(folder, spec):
        raise OSError(f"{spec.url} did not contain {spec.folder}/ with {spec.files}")
    marker.write_text(source)
    if verbose:
        print("... done.")
    return folder


def num_threads(threads: Optional[int] = None) -> int:
    """Threads for one session: the argument, else DECIMER_NUM_THREADS, else
    the smaller of DEFAULT_NUM_THREADS and the number of CPUs."""
    if threads is None:
        value = os.environ.get("DECIMER_NUM_THREADS")
        threads = int(value) if value else min(DEFAULT_NUM_THREADS, os.cpu_count() or 1)
    if threads < 1:
        raise ValueError(f"the number of threads must be 1 or more, not {threads}")
    return threads


def create_session(
    path,
    threads: Optional[int] = None,
    providers: Optional[Sequence[str]] = None,
):
    """Open an ONNX model file as an onnxruntime.InferenceSession (CPU by default)."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = num_threads(threads)
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(path),
        sess_options=options,
        providers=list(providers) if providers else ["CPUExecutionProvider"],
    )
