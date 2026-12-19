"""Observatory-handler interface for vlbipy.

An :class:`ObservatoryHandler` owns everything that differs between VLBI networks:
auto-download capability, a-priori file formats (``.antab``/``.uvflg``), and which
correlator-specific corrections (EOP, ACCOR, ionospheric TEC) apply. The core API
selects a handler from the ``network`` argument and never special-cases arrays.

How to add an observatory plugin
================================

Subclass :class:`ObservatoryHandler`, set the class attributes and override the
methods that apply to your network. Then register it using any of:

* **Entry point** (recommended for published packages)::

      # pyproject.toml of your package
      [project.entry-points."vlbipy.observatories"]
      MYNET = "mypkg.observatory:MyObservatory"

* **Programmatic registration**::

      from vlbipy.registry import register_observatory
      register_observatory("MYNET", MyObservatory)

* **Config import bridge**::

      [global]
      plugins = ["mypkg.vlbipy_plugin"]
      observatory = "MYNET"

* **Direct reference**::

      [global]
      observatory = "mypkg.observatory:MyObservatory"

If your package also provides a backend, register both from the same plugin
module — see :mod:`vlbipy.backends.template` for the backend contract.
"""
from __future__ import annotations

from typing import Optional

from ..logging_utils import get_logger

logger = get_logger()


class ObservatoryHandler:
    """Base class describing per-network behavior.

    Subclasses set the class attributes and override the methods they support.
    """

    #: Network name.
    name: str = "base"
    #: Whether the archive supports automated downloads.
    auto_download: bool = False
    #: Name of the archive the data are retrieved from, for the messages of a download.
    archive_name: str = ""
    #: Whether Earth-orientation-parameter corrections apply.
    needs_eop: bool = False
    #: Whether ACCOR (correlator amplitude) corrections apply.
    needs_accor: bool = False
    #: Whether the subbands an ``.antab`` gives a station no Tsys for take the level of its others (LBA).
    fills_tsys_bands: bool = False
    #: Whether the a-priori flags come inside the FITS-IDI file (its FLAG table, imported into FLAG_CMD)
    #: instead of a separate ``.uvflg`` / ``.flag`` file (VLBA).
    flags_in_fitsidi: bool = False

    def find_data_files(self, project_code: str, directory: str) -> list[str]:
        """Return already-present raw data files for a project (empty if none)."""
        return []

    def download_data(self, project_code: str, directory: str, **kwargs) -> list[str]:
        """Download raw data for a project; return the file paths.

        Raises
        ------
        NotImplementedError
            For networks without automated downloads (see
            :meth:`manual_download_instructions`).
        """
        raise NotImplementedError(self.manual_download_instructions())

    def prepare_for_import(self, files: list[str], directory: str, **kwargs) -> list[str]:
        """Perform any pre-import preparation (e.g. append Tsys/GC); return files."""
        return list(files)

    def antab_to_load(self, files: list[str], directory: str, **kwargs) -> Optional[dict]:
        """The ``.antab`` whose Tsys and gain curves the imported data need, or None when they carry their own.

        Returns the arguments of :meth:`vlbipy.backends.base.DataOps.load_antab`: ``antab`` (path), ``replace``
        (also replace tables that came with the raw files) and ``fill_bands``. Asked for by the backends that load
        them into the measurement set; the others have :meth:`prepare_for_import` write them into the raw files.
        """
        return None

    def fetch_apriori_files(self, project_code: str, directory: str, **kwargs) -> dict:
        """Fetch the a-priori calibration/flag files (``.antab`` / ``.uvflg``).

        Returns ``{"antab": path_or_None, "uvflg": path_or_None}``; the default
        just reports what is already on disk, for networks with no archive API.
        """
        return {"antab": self.get_antab_file(project_code, directory),
                "uvflg": self.get_flag_file(project_code, directory)}

    def get_antab_file(self, project_code: str, directory: str) -> Optional[str]:
        """Return the path to the ANTAB (Tsys/gain-curve) file, if any."""
        return None

    def get_flag_file(self, project_code: str, directory: str) -> Optional[str]:
        """Return the path to the a-priori flag file, if any."""
        return None

    def manual_download_instructions(self) -> str:
        """Return human-readable instructions for retrieving data manually."""
        return f"No download instructions available for {self.name}."

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r}, auto_download={self.auto_download})"
