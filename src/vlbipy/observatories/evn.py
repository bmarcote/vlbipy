"""EVN observatory handler: archive downloads and FITS-IDI preparation.

Implements the real EVN data-retrieval flow, recycled from
``casa_pipeline.download.evn_data`` / ``obsdata.Importing.evn_download`` but
using urllib + hashlib (via :mod:`vlbipy.tools`) instead of wget/md5sum:

* locate FITS-IDI files already on disk,
* download FITS-IDI + ``.antab`` + ``.uvflg`` from https://archive.jive.eu,
  verifying the archive MD5 checksum file and retrying failed files once,
* pre-import preparation: append Tsys/gain-curve tables from the ``.antab``
  file (via the vendored ``casavlbitools``) and convert AIPS ``.uvflg`` flags
  to a CASA-style ``.flag`` file (via the tolerant :mod:`vlbipy.uvflg` reader).
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

from .. import fitsidi, tools
from ..logging_utils import get_logger, headline, warnings
from ..progress import track_downloads
from ..solvers.phase_centres import separate_passes
from ..uvflg import uvflg_to_casa
from .base import ObservatoryHandler

logger = get_logger()

#: Base URL of the EVN/JIVE archive experiment tree.
EVN_ARCHIVE_URL = "https://archive.jive.eu/exp"
#: Archive catalog page listing every experiment as ``arch.php?exp=<CODE>_<YYMMDD>`` links.
EVN_ARCHIVE_INDEX_URL = "https://archive.jive.eu/scripts/listarch.php"
#: Per-experiment archive page (works for any experiment, unlike the catalog above, which only lists recent ones).
EVN_ARCHIVE_EXP_URL = "https://archive.jive.eu/scripts/arch.php?exp={code}"


def _import_casavlbitools():
    """Return the casavlbitools.fitsidi module (vendored copy, or an external install)."""
    try:
        from ..casavlbitools import fitsidi as cvt_fitsidi
        return cvt_fitsidi
    except ImportError:
        pass
    try:
        from casavlbitools import fitsidi as cvt_fitsidi
        return cvt_fitsidi
    except ImportError:
        warnings.warn("casavlbitools could not be imported: cannot append Tsys/GC to FITS-IDI.")
        return None


def _size_text(n_bytes: float) -> str:
    """A byte count for a log line, e.g. ``"1.8 GB"``."""
    for unit in ("B", "kB", "MB", "GB"):
        if n_bytes < 1000 or unit == "GB":
            return f"{n_bytes:.0f} {unit}" if unit == "B" else f"{n_bytes:.1f} {unit}"
        n_bytes /= 1000.0
    return f"{n_bytes:.1f} TB"


def _name_range(names: list[str]) -> str:
    """The files of a download in a few words: every name up to three, else the first and the last."""
    if len(names) <= 3:
        return ", ".join(names)
    return f"{names[0]} ... {names[-1]}"


class EVNObservatory(ObservatoryHandler):
    """European VLBI Network. Supports automated archive downloads."""
    name = "EVN"
    archive_name = "EVN Data Archive"
    auto_download = True
    needs_eop = False
    needs_accor = False

    def find_data_files(self, project_code: str, directory: str) -> list[str]:
        """Return the FITS-IDI files for the project already present in the directory."""
        return fitsidi.find_fitsidi_files(directory, project_code)

    def resolve_obsdate(self, project_code: str, directory: str) -> str:
        """Return the observing date in YYMMDD format.

        Resolution order: RDATE of a FITS-IDI file already on disk, then the
        archive index at https://archive.jive.eu/exp/ (latest matching entry).

        Raises
        ------
        Exception
            If the date cannot be determined (set ``[import].obsdate``).
        """
        files = self.find_data_files(project_code, directory)
        if files:
            return fitsidi.get_obs_date(files[0]).strftime("%y%m%d")
        logger.info("resolving obsdate of {} from the EVN archive catalog...", project_code)
        pattern = rf"{re.escape(project_code.upper())}_(\d{{6}})"
        dates = re.findall(rf"exp={pattern}", tools.fetch_url_text(EVN_ARCHIVE_INDEX_URL))
        if not dates:  # the catalog only lists recent experiments: ask the per-experiment page
            dates = re.findall(pattern, tools.fetch_url_text(EVN_ARCHIVE_EXP_URL.format(code=project_code.upper())))
        if dates:
            if len(set(dates)) > 1:
                logger.warning("multiple archive entries for {}: {}; using the latest",
                               project_code, ", ".join(sorted(set(dates))))
            return sorted(dates)[-1]
        raise Exception(f"cannot determine the observing date of {project_code} from the EVN "
                          "archive; set it explicitly via the [import].obsdate config key (YYMMDD)")

    def _verify_checksums(self, checksum_file: Path, directory: Path, base_url: str,
                          username: Optional[str], password: Optional[str]) -> None:
        """Verify downloaded files against the archive checksum file, re-downloading failures once."""
        expected: dict[str, str] = {}
        for line in checksum_file.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2:
                expected[Path(parts[1].lstrip("*")).name] = parts[0]
        failed = [name for name, md5 in expected.items()
                  if (directory / name).is_file() and tools.md5sum(directory / name) != md5]
        for filename in failed:
            logger.warning("checksum mismatch for {}; re-downloading", filename)
            tools.download_file(f"{base_url}/fits/{filename}", directory / filename, username, password)
            if tools.md5sum(directory / filename) != expected[filename]:
                raise Exception(f"checksum verification failed twice for {filename}")
        if failed:
            logger.info("re-downloaded {} corrupted file(s) successfully", len(failed))

    def download_data(self, project_code: str, directory: str, *, obsdate: Optional[str] = None,
                      username: Optional[str] = None, password: Optional[str] = None,
                      **kwargs) -> list[str]:
        """Download FITS-IDI + .antab + .uvflg files for an EVN project from the archive.

        Parameters
        ----------
        project_code : str
            EVN project code (e.g. ``"EB032"``).
        directory : str
            Destination directory.
        obsdate : str, optional
            Observing date in YYMMDD format; auto-resolved from the archive index if omitted.
        username, password : str, optional
            Archive credentials for proprietary data; omit for public data.

        Returns
        -------
        list of str
            The naturally-sorted FITS-IDI files now present in the directory.
        """
        directory_path = Path(directory)
        directory_path.mkdir(parents=True, exist_ok=True)
        obsdate = obsdate or self.resolve_obsdate(project_code, directory)
        base_url = f"{EVN_ARCHIVE_URL}/{project_code.upper()}_{obsdate}"
        code = project_code.lower()

        logger.info("listing the {} files of {} at {}/fits/", self.archive_name, project_code, base_url)
        listing = tools.fetch_url_text(f"{base_url}/fits/", username, password)
        entries = re.findall(r'href="([^"?/]+)"', listing)
        wanted = sorted({e for e in entries if e.lower().startswith(code)}, key=tools.natsort_key)
        if not wanted:
            raise Exception(f"no files for {project_code} found at {base_url}/fits/ "
                              "(wrong project code or observing date?)")

        present = [name for name in wanted if (directory_path / name).is_file()]
        to_download = [(name, directory_path / name) for name in wanted if name not in present]
        if present:
            logger.info("{} of the {} archive file(s) already in {}: {}", len(present), len(wanted), directory,
                        ", ".join(present))
        if to_download:
            names = [name for name, _ in to_download]
            headline("import_data: retrieving {} file(s) of {} from the {} ({}/fits/): {}", len(names),
                     project_code, self.archive_name, base_url, _name_range(names))
            # Up to four at a time: the archive serves each transfer well below the link speed.
            with track_downloads(f"{project_code} from the {self.archive_name}", names) as tracker, \
                    ThreadPoolExecutor(max_workers=4) as executor:
                futures = {
                    executor.submit(tools.download_file, f"{base_url}/fits/{filename}", dest, username, password,
                                    progress=tracker.callback(filename)): filename
                    for filename, dest in to_download
                }
                for future in as_completed(futures):
                    filename = futures[future]
                    try:
                        future.result()
                    except Exception as exc:
                        raise Exception(f"failed to download {filename}: {exc}") from exc
                    tracker.finished(filename)
                    logger.info("  {} downloaded ({})", filename, _size_text((directory_path / filename).stat().st_size))
        else:
            logger.info("all {} archive file(s) of {} are already in {}", len(wanted), project_code, directory)

        checksum_file = directory_path / f"{code}.checksum"
        if checksum_file.is_file():
            headline("import_data: verifying the MD5 checksums of the {} file(s) against {}", len(wanted),
                     checksum_file.name)
            self._verify_checksums(checksum_file, directory_path, base_url, username, password)
        else:
            warnings.warn(f"{project_code}: no checksum file in the archive; skipping verification")

        self.fetch_apriori_files(project_code, directory, obsdate=obsdate,
                                 username=username, password=password)

        files = self.find_data_files(project_code, directory)
        if not files:
            raise Exception(f"download finished but no FITS-IDI files found in {directory}")
        headline("import_data: {} FITS-IDI file(s) of {} ready in {}", len(files), project_code, directory)
        return files

    def fetch_apriori_files(self, project_code: str, directory: str, *,
                            obsdate: Optional[str] = None, username: Optional[str] = None,
                            password: Optional[str] = None) -> dict:
        """Fetch the ``.antab`` and ``.uvflg`` from the archive's pipeline area.

        These live under ``pipe/`` rather than with the FITS-IDI files, so a
        dataset that was downloaded (or copied) by hand usually arrives without
        them — and then the a-priori flags are silently never applied, leaving
        slewing data in the calibrated product. Kept separate from
        :meth:`download_data` so it can be run against an already-imported
        project.

        Missing files are reported, not fatal: proprietary or older experiments
        do not always publish both.

        Returns
        -------
        dict
            ``antab`` and ``uvflg`` paths (``None`` when unavailable).
        """
        directory_path = Path(directory)
        directory_path.mkdir(parents=True, exist_ok=True)
        code = project_code.lower()
        obsdate = obsdate or self.resolve_obsdate(project_code, directory)
        base_url = f"{EVN_ARCHIVE_URL}/{project_code.upper()}_{obsdate}"
        for filename in (f"{code}.antab.gz", f"{code}.uvflg"):
            present = self._find_file(project_code, directory, Path(filename.removesuffix(".gz")).suffix)
            if present:
                logger.info("{} already present", present)
                continue
            dest = directory_path / filename
            try:
                headline("import_data: retrieving {} from the {} ({}/pipe/)", filename, self.archive_name, base_url)
                tools.download_file(f"{base_url}/pipe/{filename}", dest, username, password)
                if filename.endswith(".gz"):
                    tools.gunzip(dest)
            except Exception as exc:  # noqa: BLE001 - not every experiment publishes both
                warnings.warn(f"{project_code}: could not fetch {filename} from the archive ({exc})")
        return {"antab": self.get_antab_file(project_code, directory),
                "uvflg": self.get_flag_file(project_code, directory)}

    def _find_file(self, project_code: str, directory: str, suffix: str) -> Optional[str]:
        """Return the first ``<code>*<suffix>`` file in :func:`vlbipy.fitsidi.search_dirs`, nearest first."""
        for search_dir in fitsidi.search_dirs(directory):
            matches = sorted(search_dir.glob(f"{project_code.lower()}*{suffix}"))
            if matches:
                return str(matches[0])
        return None

    def get_antab_file(self, project_code: str, directory: str) -> Optional[str]:
        """Return the .antab (Tsys/gain-curve) file for the project, if present."""
        return self._find_file(project_code, directory, ".antab")

    def get_flag_file(self, project_code: str, directory: str) -> Optional[str]:
        """Return the a-priori flag file: the CASA-style .flag if present, else the AIPS .uvflg."""
        return self._find_file(project_code, directory, ".flag") or self._find_file(project_code, directory, ".uvflg")

    def prepare_for_import(self, files: list[str], directory: str, *, project_code: str = "",
                           replace_tsys: bool = False, use_embedded_tsys: bool = False, tsys: bool = True,
                           fetch: bool = True, obsdate: Optional[str] = None, username: Optional[str] = None,
                           password: Optional[str] = None, **kwargs) -> list[str]:
        """Attach the archive .antab Tsys/GC tables and convert .uvflg to a CASA .flag file.

        The Tsys/GC tables that recent EVN FITS-IDI files (since January 2023) carry had appending issues, so
        the archive ``.antab`` replaces them (fetched from the archive when it is not on disk and ``fetch``);
        ``use_embedded_tsys`` keeps the embedded tables instead (``replace_tsys`` still forces the replacement).
        Without an ``.antab`` the embedded tables are used with a warning. ``tsys=False`` only converts the
        flags and leaves the FITS-IDI files as they are: the a-priori flag step after the import, and the backends
        that load the ``.antab`` into the measurement set (:meth:`antab_to_load`). The flag conversion is a no-op
        when the ``.flag`` file already exists. Requires ``casavlbitools`` for the Tsys/GC tables.
        """
        if not files:
            return list(files)
        project_code = project_code or Path(files[0]).name.split("_")[0].split(".")[0]
        if tsys:
            self._attach_antab(files, directory, project_code, replace_tsys=replace_tsys,
                               use_embedded_tsys=use_embedded_tsys, fetch=fetch, obsdate=obsdate,
                               username=username, password=password)

        existing = self.get_flag_file(project_code, directory)
        if existing and existing.endswith(".uvflg"):
            self._convert_flags(files, Path(existing), Path(directory) / f"{project_code.lower()}.flag", project_code)
        return list(files)

    def antab_to_load(self, files: list[str], directory: str, *, project_code: str = "",
                      replace_tsys: bool = False, use_embedded_tsys: bool = False, fetch: bool = True,
                      obsdate: Optional[str] = None, username: Optional[str] = None,
                      password: Optional[str] = None, **kwargs) -> Optional[dict]:
        """The archive ``.antab``, unless the embedded tables are to be kept (see :meth:`prepare_for_import`)."""
        if not files:
            return None
        project_code = project_code or Path(files[0]).name.split("_")[0].split(".")[0]
        antab, _ = self._choose_antab(files, directory, project_code, replace_tsys=replace_tsys,
                                      use_embedded_tsys=use_embedded_tsys, fetch=fetch, obsdate=obsdate,
                                      username=username, password=password)
        return {"antab": antab, "replace": True} if antab else None

    def _choose_antab(self, files: list[str], directory: str, project_code: str, *, replace_tsys: bool,
                      use_embedded_tsys: bool, fetch: bool, obsdate: Optional[str], username: Optional[str],
                      password: Optional[str]) -> tuple[Optional[str], bool]:
        """``(antab, replace)``: the ``.antab`` to take the Tsys and gain curves from (None: use the embedded ones)
        and whether it replaces embedded tables."""
        already_has_tsys = fitsidi.has_tsys(files[0])
        replace = already_has_tsys and (replace_tsys or not use_embedded_tsys)
        antab = self.get_antab_file(project_code, directory)
        if not antab and fetch and (replace or not already_has_tsys):
            try:
                antab = self.fetch_apriori_files(project_code, directory, obsdate=obsdate, username=username,
                                                 password=password).get("antab")
            except Exception as exc:  # noqa: BLE001 - offline or proprietary: reported below
                logger.warning("{}: could not fetch the .antab from the archive ({})", project_code, exc)
        if not antab:
            if not already_has_tsys:
                warnings.anomaly(f"{project_code}: no .antab file found and the FITS-IDI files carry "
                                 "no Tsys tables — amplitude calibration will be wrong")
            elif replace:
                warnings.warn(f"{project_code}: no archive .antab found; using the Tsys/GC tables embedded in the "
                              "FITS-IDI files, which had appending issues — download the .antab to replace them")
            return None, False
        if already_has_tsys and not replace:
            logger.info("keeping the Tsys/GC tables embedded in the FITS-IDI files ([import].use_embedded_tsys)")
            return None, False
        if replace:
            logger.info("Tsys and gain curves from {}, not from the tables embedded in the FITS-IDI files (which had "
                        "appending issues; [import].use_embedded_tsys keeps them)", antab)
        return antab, replace

    def _attach_antab(self, files: list[str], directory: str, project_code: str, **kwargs) -> None:
        """Put the archive ``.antab`` Tsys/GC tables in the FITS-IDI files (see :meth:`prepare_for_import`)."""
        antab, replace = self._choose_antab(files, directory, project_code, **kwargs)
        if not antab:
            return
        cvt = _import_casavlbitools()
        if cvt is None:
            if not replace:
                warnings.anomaly(f"{project_code}: FITS-IDI files lack Tsys and casavlbitools is "
                                 "unavailable — amplitude calibration will be wrong")
            return
        # Each correlator pass has a measurement set of its own, so it needs the tables too (in its first file).
        for group in separate_passes(files):
            logger.info("appending Tsys and gain curves from {} to {}", antab, Path(group[0]).name)
            cvt.append_tsys(str(antab), group, replace=replace or fitsidi.has_tsys(group[0]))
            cvt.append_gc(str(antab), group[0], replace=replace or fitsidi.has_gain_curve(group[0]))

    def _convert_flags(self, files: list[str], uvflg: Path, flagfile: Path, project_code: str) -> None:
        """Convert the AIPS ``uvflg`` file into the CASA flag-command file ``flagfile``.

        Uses the tolerant :func:`vlbipy.uvflg.uvflg_to_casa`, not the strict SCHED key-file parser: the
        ``.uvflg`` of a global experiment carries the sections of non-EVN stations in their own dialect
        (``ant_name ='PA', timerang=...``), which the strict parser rejects. Flags of stations absent from
        the FITS-IDI ANTENNA list are dropped (one unknown antenna makes ``flagdata`` reject the whole list).
        Nothing is written when the observing date cannot be read from ``files[0]``.
        """
        meta = fitsidi.inspect_fitsidi(files[0], project_code)
        if meta.obs_date is None:
            warnings.warn(f"{project_code}: cannot date {Path(files[0]).name}; a-priori flags not converted")
            return
        logger.info("converting AIPS flags {} -> {}", uvflg.name, flagfile.name)
        # Written aside and renamed once complete: a conversion that fails must not leave an empty
        # flag file behind, which the next run would take for the converted flags.
        partial = flagfile.with_name(flagfile.name + ".partial")
        try:
            result = uvflg_to_casa(uvflg, partial, meta.obs_date.year, antennas=list(meta.antennas) or None)
            partial.replace(flagfile)
        finally:
            partial.unlink(missing_ok=True)
        if not result["written"]:
            warnings.warn(f"{project_code}: {uvflg.name} holds no usable flag")

    def manual_download_instructions(self) -> str:
        return ("EVN data are retrieved from the JIVE archive at https://archive.jive.eu/ "
                "(FITS-IDI files under <PROJECT>_<YYMMDD>/fits/, .antab/.uvflg under pipe/).")
