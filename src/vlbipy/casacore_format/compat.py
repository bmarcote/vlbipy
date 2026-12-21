"""A drop-in for ``casatools.table`` on the native table layer, for code written against casatools.

Same conventions as casatools: arrays come back with their axes reversed (``(ncorr, nchan, nrow)``) and promoted
(int -> int64, float -> float64, complex -> complex128), strings as numpy ``<U`` arrays, subtables in keywords
as ``"Table: <absolute path>"``, ``open`` returning True. Values given to ``putcol``/``putcell`` are in the same
reversed order.

Rows are added, removed and copied, and cells that cannot be overwritten in place (strings, arrays of another
shape) are changed, by writing a small table again (:func:`vlbipy.casacore_format.writer.edit_table`). Calls this
module does not implement natively (TaQL beyond integer comparisons, rows of tables with tiled columns, ...) are handed
to a real ``casatools.table`` opened on the same table at that moment: the native handle is closed first and every
later call goes to casatools, so mixing the two can never show different contents. That needs CASA and is logged.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import numpy as np

from .aipsio import TableRef
from .table import Table
from .tabledat import UnsupportedTable

#: Promotion casatools applies to what it returns.
_PROMOTE = {"i": np.int64, "u": np.int64, "f": np.float64, "c": np.complex128}


def _promote(values):
    """casatools' types for a value read natively."""
    if isinstance(values, list):
        if not values or isinstance(values[0], str):
            return np.array(values, dtype=str)
        return values
    array = np.asarray(values)
    if array.dtype == object:
        return array.astype(str)
    target = _PROMOTE.get(array.dtype.kind)
    return array.astype(target) if target is not None and array.dtype != target else array


def _reverse(array: np.ndarray) -> np.ndarray:
    """Reverse all axes (row-major -> casatools' Fortran view)."""
    return np.ascontiguousarray(np.transpose(array)) if array.ndim > 1 else array


def _scalar(value):
    if isinstance(value, np.generic):
        value = value.item()
    return value


#: One comparison of a selection :meth:`table.query` evaluates itself: ``COLUMN == 3``, ``ANTENNA1 != ANTENNA2``.
_COMPARISON = re.compile(r"\s*([A-Z_][A-Z0-9_]*)\s*(==|!=)\s*([A-Z_][A-Z0-9_]*|-?\d+)\s*")


class _Selection:
    """Rows of a table, as ``casatools.table.query`` returns them (reading only)."""

    def __init__(self, path: Path, rows: np.ndarray) -> None:
        self._table, self._rows = Table(path), rows

    def nrows(self) -> int:
        return int(self._rows.size)

    def rownumbers(self) -> np.ndarray:
        return self._rows.copy()

    def colnames(self) -> list:
        return self._table.colnames()

    def getcol(self, columnname: str):
        return _reverse(_promote(self._table.getrows(columnname, self._rows)))

    def rows_first(self, columnname: str) -> np.ndarray:
        """The column as stored, ``(nrow, nchan, ncorr)`` and in its own type: no copy into casatools' order.
        Not in casatools: difmapy's MS reader uses it when it is there (``difmapy.io.tables.rows_first``)."""
        return self._table.getrows(columnname, self._rows)

    def close(self) -> bool:
        self._table.close()
        return True


class table:  # noqa: N801 - mirrors casatools.table
    """casatools-compatible table tool backed by :class:`vlbipy.casacore_format.table.Table`."""

    def __init__(self, tablename: str = "", nomodify: bool = True, **_) -> None:
        self._table: Optional[Table] = None
        self._casa = None
        self._path: Optional[Path] = None
        self._nomodify = True
        if tablename:
            self.open(tablename, nomodify=nomodify)

    # -- life cycle --
    def open(self, tablename: str = "", lockoptions=None, nomodify: bool = True) -> bool:
        """Open a table (read-only unless ``nomodify=False``)."""
        self.close()
        self._path = Path(str(tablename))
        self._nomodify = bool(nomodify)
        if not (self._path / "table.dat").is_file():
            raise RuntimeError(f"Table {self._path} does not exist")          # casatools raises RuntimeError
        try:
            self._table = Table(self._path, readonly=self._nomodify)
        except UnsupportedTable:
            self._promote_to_casatools()
        return True

    def close(self) -> bool:
        if self._table is not None:
            self._table.close()
            self._table = None
        if self._casa is not None:
            self._casa.close()
            self._casa = None
        return True

    def done(self) -> bool:
        return self.close()

    def flush(self) -> bool:
        if self._table is not None:
            self._table.flush()
        elif self._casa is not None:
            self._casa.flush()
        return True

    def lock(self, write: bool = True, nattempts: int = 0) -> bool:
        return True

    def name(self) -> str:
        return str(self._path.absolute()) if self._path is not None else ""

    def _promote_to_casatools(self, reason: str = ""):
        """Hand this table over to a real casatools table tool from now on."""
        from ..logging_utils import get_logger
        from ..tools import ensure_casa_data_dir
        get_logger().debug("table {}: {} is not native; using casatools", self._path, reason or "the table")
        ensure_casa_data_dir()
        import casatools
        if self._table is not None:
            self._table.close()
            self._table = None
        self._casa = casatools.table()
        self._casa.open(str(self._path), nomodify=self._nomodify)
        return self._casa

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        casa = self._casa or self._promote_to_casatools(name)
        return getattr(casa, name)

    # -- description --
    def nrows(self) -> int:
        return self._casa.nrows() if self._casa is not None else self._table.nrows()

    def colnames(self) -> list:
        return self._casa.colnames() if self._casa is not None else self._table.colnames()

    def getkeywords(self) -> dict:
        if self._casa is not None:
            return self._casa.getkeywords()
        return {key: _keyword(value) for key, value in self._table.getkeywords().items()}

    def getkeyword(self, keyword):
        return self.getkeywords()[keyword]

    def getcolkeywords(self, columnname: str) -> dict:
        if self._casa is not None:
            return self._casa.getcolkeywords(columnname)
        return {key: _keyword(value) for key, value in self._table.getcolkeywords(columnname).items()}

    def getcolkeyword(self, columnname: str, keyword: str):
        return self.getcolkeywords(columnname)[keyword]

    def info(self) -> dict:
        return self._casa.info() if self._casa is not None else self._table.info()

    def getdesc(self) -> dict:
        if self._casa is not None:
            return self._casa.getdesc()
        return {name: self._table.getcoldesc(name) for name in self._table.colnames()}

    def getcoldesc(self, columnname: str) -> dict:
        return self._casa.getcoldesc(columnname) if self._casa is not None else self._table.getcoldesc(columnname)

    # -- reads --
    def getcol(self, columnname: str, startrow: int = 0, nrow: int = -1, rowincr: int = 1):
        if self._casa is not None:
            return self._casa.getcol(columnname, startrow, nrow, rowincr)
        values = self._table.getcol(columnname, int(startrow), int(nrow))
        if not len(values):                                                   # casatools: a flat empty array
            from .aipsio import SCALAR_DTYPES, TP_STRING
            code = self._table.coldesc(columnname).dtype
            return _promote(np.zeros(0, dtype=str if code == TP_STRING else SCALAR_DTYPES.get(code, np.float64)))
        if isinstance(values, list) and not isinstance(values[0], str):
            raise RuntimeError(f"getcol: column {columnname} has cells of different shapes or undefined cells")
        values = _promote(values)
        if rowincr != 1:
            values = values[::int(rowincr)]
        return _reverse(values)

    def getcell(self, columnname: str, rownr: int = 0):
        if self._casa is not None:
            return self._casa.getcell(columnname, rownr)
        value = self._table.getcell(columnname, int(rownr))
        if value is None:
            raise RuntimeError(f"getcell: no array in row {rownr} of column {columnname}")
        if isinstance(value, (str, bool)) or np.isscalar(value):
            return _scalar(value)
        return _reverse(_promote(value))

    def iscelldefined(self, columnname: str, rownr: int = 0) -> bool:
        if self._casa is not None:
            return self._casa.iscelldefined(columnname, rownr)
        try:
            return self._table.getcell(columnname, int(rownr)) is not None
        except (ValueError, IndexError):
            return False

    def getcolslice(self, columnname: str, blc, trc, incr=None, startrow: int = 0, nrow: int = -1, rowincr: int = 1):
        if self._casa is not None:
            return self._casa.getcolslice(columnname, blc, trc, incr, startrow, nrow, rowincr)
        incr = incr or [1] * len(blc)
        values = self._table.getcolslice(columnname, list(blc)[::-1], list(trc)[::-1], list(incr)[::-1],
                                         int(startrow), int(nrow))
        values = _promote(values)
        return _reverse(values[::int(rowincr)] if rowincr != 1 else values)

    # -- writes --
    def putcol(self, columnname: str, value, startrow: int = 0, nrow: int = -1, rowincr: int = 1) -> bool:
        if self._casa is not None:
            return self._casa.putcol(columnname, value, startrow, nrow, rowincr)
        if rowincr != 1:
            return self._promote_to_casatools("putcol(rowincr)").putcol(columnname, value, startrow, nrow, rowincr)
        column = self._table.coldesc(columnname)
        array = np.asarray(value)
        array = np.transpose(array) if array.ndim > 1 else array
        from .aipsio import SCALAR_DTYPES
        if column.dtype in SCALAR_DTYPES:
            array = np.ascontiguousarray(array, dtype=SCALAR_DTYPES[column.dtype])
        try:
            self._table.putcol(columnname, array, int(startrow))
        except UnsupportedTable:
            def replace_cells(values, total):
                cells = list(values[columnname])
                cells[int(startrow):int(startrow) + len(array)] = list(array)
                return dict(values, **{columnname: cells}), total
            if self._edit(replace_cells):
                return True
            return self._promote_to_casatools("putcol").putcol(columnname, value, startrow, nrow, rowincr)
        return True

    def _edit(self, transform) -> bool:
        """Change the rows of this table with ``transform(values, nrow) -> (values, nrow)`` by writing it again
        (:func:`vlbipy.casacore_format.writer.edit_table`); False when the table is not one to write again."""
        from .writer import edit_table
        if self._nomodify:
            raise RuntimeError(f"Table {self._path} was opened read-only")
        self._table.close()
        try:
            edit_table(self._path, transform)
            return True
        except UnsupportedTable:
            return False
        finally:
            self._table = Table(self._path, readonly=False)

    def query(self, query: str = "", *args, **kwargs):
        """The rows fulfilling ``query``: integer comparisons joined by ``&&`` are evaluated here, any other TaQL
        by casatools."""
        terms = [_COMPARISON.fullmatch(term) for term in query.split("&&")]
        if self._casa is not None or args or kwargs or not all(terms):
            return (self._casa or self._promote_to_casatools("query")).query(query, *args, **kwargs)
        keep = np.ones(self._table.nrows(), dtype=bool)
        for term in terms:
            left, operator, right = term.groups()
            a = np.asarray(self._table.getcol(left))
            b = int(right) if right.lstrip("-").isdigit() else np.asarray(self._table.getcol(right))
            keep &= (a == b) if operator == "==" else (a != b)
        self._table.flush()
        return _Selection(self._path, np.flatnonzero(keep))

    def getrows(self, columnname: str, rows) -> np.ndarray:
        """The cells at the sorted row numbers ``rows``, rows first (not in casatools)."""
        if self._casa is None:
            try:
                return self._table.getrows(columnname, rows)
            except UnsupportedTable:
                self._promote_to_casatools("getcol")
        return np.stack([_reverse(np.asarray(self._casa.getcell(columnname, int(row)))) for row in rows])

    def putrows(self, columnname: str, rows, values) -> bool:
        """Overwrite the cells at the sorted row numbers ``rows`` with ``values``, rows first (not in casatools)."""
        if self._casa is None:
            try:
                self._table.putrows(columnname, rows, values)
                return True
            except UnsupportedTable:
                self._promote_to_casatools("putcol")
        for group in np.split(np.arange(len(rows)), np.flatnonzero(np.diff(rows) != 1) + 1):
            if group.size:
                self._casa.putcol(columnname, _reverse(np.asarray(values)[group]), int(rows[group[0]]), group.size)
        return True

    def new_like(self, dest: str, nrow: int, values: dict, cells: dict, drop=()) -> bool:
        """Write at ``dest`` a measurement set like the open one with ``nrow`` new rows
        (:func:`~vlbipy.casacore_format.writer.create_ms_like`; values rows first; not in casatools: difmapy's
        ``save_averaged_ms`` uses it when it is there)."""
        from .writer import create_ms_like
        self.flush()
        create_ms_like(self._path, dest, nrow, values, cells, drop=drop)
        return True

    def addcols(self, desc: dict, *args, **kwargs) -> bool:
        """Add columns; natively one described like a column the table has (CORRECTED_DATA like DATA), zero-filled."""
        if self._casa is None and not args and not kwargs:
            like = {name: next((other for other in self._table.colnames() if self._table.coldesc(other).is_array
                                and all(self._table.getcoldesc(other).get(key) == value[key]
                                        for key in ("valueType", "dataManagerType", "ndim") if key in value)), None)
                    for name, value in desc.items()}
            if all(like.values()):
                for name, template in like.items():
                    self._table.add_column_like(name, template)
                return True
        return (self._casa or self._promote_to_casatools("addcols")).addcols(desc, *args, **kwargs)

    def create(self, tablename: str, tabledesc: dict, **other) -> bool:
        """Create an empty table (no rows) from casacore's dict description of its columns, open for writing."""
        if other:                                                         # storage managers, tiling, ...: CASA
            import casatools
            self.close()
            self._path, self._nomodify, self._casa = Path(str(tablename)), False, casatools.table()
            return self._casa.create(str(tablename), tabledesc, **other)
        from .writer import columns_from_desc, create_table
        self.close()
        create_table(tablename, columns_from_desc(tabledesc), 0, {}, manager_name="MSMTAB")
        return self.open(str(tablename), nomodify=False)

    def putkeyword(self, keyword: str, value, makesubrecord: bool = False) -> bool:
        if self._casa is not None:
            return self._casa.putkeyword(keyword, value, makesubrecord)
        self._table.put_keywords({keyword: value})
        return True

    def putcolkeyword(self, columnname: str, keyword: str, value) -> bool:
        if self._casa is not None:
            return self._casa.putcolkeyword(columnname, keyword, value)
        self._table.put_keywords({keyword: value}, column=columnname)
        return True

    def putinfo(self, value: dict) -> bool:
        if self._casa is not None:
            return self._casa.putinfo(value)
        from .writer import write_table_info
        write_table_info(self._path, value.get("type", ""), value.get("subType", ""), value.get("readme", ""))
        return True

    def copy(self, newtablename: str, deep: bool = False, valuecopy: bool = False, **other) -> "table":
        """A copy of this table at ``newtablename``, opened (with its values, for a table without subtables; other
        copies go to casatools)."""
        if self._casa is not None or other or any(isinstance(v, TableRef) for v in self._table.dat.keywords.values()):
            casa = self._casa or self._promote_to_casatools("copy")
            return casa.copy(newtablename, deep=deep, valuecopy=valuecopy, **other)
        from .writer import copy_table
        self._table.flush()
        copy_table(self._path, newtablename)
        copied = table()
        copied.open(str(newtablename))
        return copied

    def addrows(self, nrow: int = 1) -> bool:
        """Append ``nrow`` rows of default values (zeros, empty strings, undefined variable-shape cells)."""
        if self._casa is not None:
            return self._casa.addrows(nrow)
        from .writer import _default_values, join_rows
        described = {name: self._table.coldesc(name) for name in self._table.colnames()}

        def append(values, total):
            return ({name: join_rows(values[name], _default_values(column, int(nrow)))
                     for name, column in described.items()}, total + int(nrow))
        return self._edit(append) or self._promote_to_casatools("addrows").addrows(nrow)

    def removerows(self, rownrs) -> bool:
        """Remove the rows ``rownrs``."""
        if self._casa is not None:
            return self._casa.removerows(rownrs)
        from .writer import select_rows
        dropped = {int(row) for row in rownrs}

        def keep_others(values, total):
            rows = [row for row in range(total) if row not in dropped]
            return select_rows(values, rows), len(rows)
        return self._edit(keep_others) or self._promote_to_casatools("removerows").removerows(rownrs)

    def copyrows(self, outtable: str, startrowin: int = 0, startrowout: int = -1, nrow: int = -1) -> bool:
        """Append every row of this table to the table ``outtable`` (other uses of casatools' ``copyrows``, which
        overwrites rows or copies part of them, go to casatools)."""
        if self._casa is not None or (startrowin, startrowout, nrow) != (0, -1, -1):
            casa = self._casa or self._promote_to_casatools("copyrows")
            return casa.copyrows(outtable, startrowin, startrowout, nrow)
        from .writer import edit_table, join_rows, read_table_values
        self._table.flush()
        _, mine, count, _, _ = read_table_values(self._path)

        def append(values, total):
            if set(values) != set(mine):
                raise UnsupportedTable("the two tables have different columns")
            return {name: join_rows(values[name], mine[name]) for name in values}, total + count
        try:
            edit_table(outtable, append)
        except UnsupportedTable:
            return self._promote_to_casatools("copyrows").copyrows(outtable, startrowin, startrowout, nrow)
        return True

    def putcell(self, columnname: str, rownr, thevalue) -> bool:
        if self._casa is not None:
            return self._casa.putcell(columnname, rownr, thevalue)
        rows = [int(rownr)] if np.isscalar(rownr) else [int(r) for r in rownr]
        for row in rows:
            value = np.asarray(thevalue)
            self.putcol(columnname, value[..., None] if value.ndim else np.asarray([value]), row, 1)
        return True


def _keyword(value):
    """A keyword value as casatools returns it (lists of str as numpy string arrays, recursively)."""
    if isinstance(value, dict):
        return {key: _keyword(item) for key, item in value.items()}
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return np.array(value, dtype=str)
    if isinstance(value, np.generic):
        return value.item()
    return value


class LazyModule:
    """A CASA module imported on first attribute access (``on_import(module)`` is then called once)."""

    def __init__(self, name: str, on_import=None) -> None:
        self._name = name
        self._module = None
        self._on_import = on_import

    def _load(self):
        if self._module is None:
            import importlib

            from ..errors import BackendError
            from ..logging_utils import get_logger
            from ..tools import ensure_casa_data_dir
            ensure_casa_data_dir()                     # casatools does not import without it
            try:
                self._module = importlib.import_module(self._name)
            except ImportError as exc:
                raise BackendError(f"this step has no native version and needs {self._name}: "
                                   "pip install vlbipy[casa]") from exc
            get_logger().info("{} loaded: a step without a native version needs CASA", self._name)
            if self._on_import is not None:
                self._on_import(self._module)
        return self._module

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self._load(), name)


class NativeTools:
    """``casatools`` with :class:`table` replaced by the native tool; every other tool (``ms``, ``msmetadata``,
    ``image``, ...) is casatools', imported the first time one is asked for."""

    table = table
    #: Tables may be read from several threads at once (each with its own ``table()``); casatools' may not. difmapy,
    #: which reads through these tools when casatools is missing, checks it.
    parallel_reads = True

    def __init__(self, casatools=None) -> None:
        self._casatools = casatools if casatools is not None else LazyModule("casatools")

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self._casatools, name)


def with_native_tables(function):
    """``function`` of another package, with the ``import casatools`` inside it answered by :class:`NativeTools` when
    the native table engine is selected (difmapy's readers and writers import casatools where they use it).

    The function runs with builtins of its own, so nothing other code sees changes: not ``sys.modules``, not the
    package's module.
    """
    import builtins
    import functools
    import types

    from ..solvers.msio import table_engine
    tools = NativeTools()

    def importer(name, *args, **kwargs):
        return tools if name == "casatools" else builtins.__import__(name, *args, **kwargs)

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        if table_engine() != "native":
            return function(*args, **kwargs)
        scope = dict(function.__globals__, __builtins__=dict(vars(builtins), __import__=importer))
        native = types.FunctionType(function.__code__, scope, function.__name__, function.__defaults__,
                                    function.__closure__)
        native.__kwdefaults__ = function.__kwdefaults__
        return native(*args, **kwargs)

    wrapper.native_tables = True
    return wrapper
