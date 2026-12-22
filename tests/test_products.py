"""The role of a source in the names of its files (:mod:`vlbipy.products`)."""
from types import SimpleNamespace

import pytest

from vlbipy import products
from vlbipy.config import load_config
from vlbipy.models import SourceType
from vlbipy.observation import Observation
from vlbipy.solvers.phase_centres import save_record


def touch(directory, *names):
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        (directory / name).mkdir() if name.endswith(".ms") else (directory / name).write_text(name)


def names(directory):
    return sorted(path.name for path in directory.iterdir())


@pytest.mark.parametrize("role, name", [
    (SourceType.TARGET, "c_target_S"), (SourceType.PHASE_CALIBRATOR, "c_pcal_S"), ("phasecal", "c_pcal_S"),
    (SourceType.FRINGE_FINDER, "c_fringefinder_S"), (SourceType.CHECK_SOURCE, "c_check_S"), ("checksource", "c_check_S"),
    (SourceType.AMPLITUDE_CALIBRATOR, "c_ampcal_S"), (SourceType.POLARIZATION_CALIBRATOR, "c_polcal_S"),
    (SourceType.OTHER, "c_S"), (None, "c_S")])
def test_the_name_says_what_the_source_is(role, name):
    assert products.product_name("c", "S", role) == name


def test_a_product_is_found_under_the_name_it_has(tmp_path):
    def found(role):
        return products.find(tmp_path, "c", "S", ".ms", role).name

    assert found(SourceType.TARGET) == "c_target_S.ms"                     # none yet: the name it will get
    touch(tmp_path, "c_S.ms")
    assert found(SourceType.TARGET) == found(None) == "c_S.ms"             # of an older version
    touch(tmp_path, "c_check_S.ms")
    assert found(SourceType.TARGET) == found(None) == "c_check_S.ms"       # its role was another one
    touch(tmp_path, "c_target_S.ms")
    assert found(SourceType.TARGET) == "c_target_S.ms"


def test_what_is_written_replaces_the_product_of_another_name(tmp_path):
    touch(tmp_path, "c_S.ms", "c_S.ms.flags0.npz", "c_S.uvfits", "c_S.joint.ms", "c_S2.ms", "c_S.5.ms", "c_S.txt", "cc_S.uvfits")
    kept = ["c_S.5.ms", "c_S.txt", "c_S2.ms", "cc_S.uvfits"]               # other sources, projects and files
    assert products.claim(tmp_path, "c", "S", "phasecal") == tmp_path / "c_pcal_S"
    assert names(tmp_path) == sorted(kept + ["c_pcal_S.joint.ms", "c_pcal_S.ms", "c_pcal_S.ms.flags0.npz", "c_pcal_S.uvfits"])
    assert products.claim(tmp_path, "c", "S", "checksource") == tmp_path / "c_check_S"
    assert not any("pcal" in name for name in names(tmp_path))
    # A command that does not know the role leaves the name as it is.
    assert products.claim(tmp_path, "c", "S") == tmp_path / "c_check_S"
    assert products.claim(tmp_path / "missing", "c", "S", "target") == tmp_path / "missing" / "c_target_S"


def test_a_product_is_never_renamed_over_another(tmp_path):
    touch(tmp_path, "c_S.uvfits", "c_target_S.uvfits")
    products.claim(tmp_path, "c", "S", "target")
    assert (tmp_path / "c_target_S.uvfits").read_text() == "c_target_S.uvfits" and (tmp_path / "c_S.uvfits").exists()


def test_a_source_called_as_a_role_does_not_take_the_files_of_another(tmp_path):
    touch(tmp_path, "c_target_A.ms")                                       # of the target "A"
    products.claim(tmp_path, "c", "target_A", "phasecal")
    assert products.find(tmp_path, "c", "target_A", ".ms", "phasecal").name == "c_pcal_target_A.ms"
    assert names(tmp_path) == ["c_target_A.ms"]


def test_images_by_robust(tmp_path):
    touch(tmp_path, "c_S.robust0.fits", "c_S.robust-2.fits", "c_S.robust0.5.fits", "c_S.robust0.image", "c_S.phaseref.fits",
          "c_S.search.json", "c_S+1.robust0.fits")
    before = products.images(tmp_path, "c", "S", "target")
    assert list(before) == [-2.0, 0.0, 0.5] and before[0.5].name == "c_S.robust0.5.fits"
    products.claim(tmp_path, "c", "S", "target")
    assert [path.name for path in products.images(tmp_path, "c", "S", "target").values()] == [
        "c_target_S.robust-2.fits", "c_target_S.robust0.fits", "c_target_S.robust0.5.fits"]
    assert names(tmp_path)[0] == "c_S+1.robust0.fits" and len(names(tmp_path)) == 7
    assert products.images(tmp_path, "c", "S+1")[0.0].name == "c_S+1.robust0.fits"


@pytest.fixture
def obs(tmp_path):
    return Observation("c", load_config({
        "global": {"work_dir": str(tmp_path), "backend": "dask-ms", "observatory": "EVN"},
        "sources": {"targets": ["T"], "phase_calibrators": ["P"], "check_sources": ["C"]}}))


def test_another_phase_centre_is_what_it_was_declared_or_what_its_reference_is(tmp_path, obs):
    save_record(tmp_path, {name: {"ms": f"c_{name}.mms", "reference": "T"} for name in ("C", "OTHER")})
    obs.sources.restrict_to(["T", "P"])                                    # as reading the metadata does
    assert [obs.source_role(name) for name in ("T", "P", "C", "OTHER", "UNKNOWN")] == [
        SourceType.TARGET, SourceType.PHASE_CALIBRATOR, SourceType.CHECK_SOURCE, SourceType.TARGET, None]


def test_the_split_of_an_older_project_is_used_and_replaced(tmp_path, obs, monkeypatch):
    """Used as it is, renamed when it is written again: never two splits of one source."""
    data, written = tmp_path / "calibrated_data", []
    touch(data, "c_P.ms", "c_P.uvfits")
    monkeypatch.setattr(obs._backend.export, "ms", lambda code, source, *, outputvis, **k: written.append(outputvis) or outputvis)
    monkeypatch.setattr("vlbipy.namespaces._flag_split_subarrays", lambda *a: 0)
    obs._metadata = SimpleNamespace(source_names=["P", "T"])
    assert obs.clean.split_ms("P") == str(data / "c_P.ms") and not written
    assert obs.clean.split_ms("P", force=True) == written[0] == str(data / "c_pcal_P.ms")
    assert names(data) == ["c_pcal_P.ms", "c_pcal_P.uvfits"]
    assert obs.export.per_source() == {"P": str(data / "c_pcal_P.ms"), "T": str(data / "c_target_T.ms")}
