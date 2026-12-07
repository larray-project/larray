.. py:currentmodule:: larray


Syntax changes
^^^^^^^^^^^^^^

* setting a single cell of an array to an array whose axes all have length 1 (e.g.
  ``arr['a0', 'b1'] = value`` where ``value`` has only an axis ``a`` with the single label
  ``'a0'``) now emits a FutureWarning. Numpy deprecated it (and will make it an error) but its
  warning was hidden because it came from inside larray. Use a scalar value instead, for example
  by also selecting a single cell of the value (``value['a0']``). Values with longer axes always
  raised an error.


Miscellaneous improvements
^^^^^^^^^^^^^^^^^^^^^^^^^^

* closing a workbook opened by :py:obj:`open_excel()` with ``visible=True`` now also quits the
  Excel instance started for it, unless other workbooks are open in it. It used to stay open, as
  an empty Excel window.

* improved the error message when using (e.g. ``ses.arr['a0'] = 0``) a variable of a
  :py:obj:`CheckedSession` declared without a default value, when no value was given for it.

* improved the error message for a missing metadata attribute (e.g. ``arr.meta.title``).

* the error raised when reading a missing item from an HDF file now quotes the item name.

* loading an HDF file written using Python 2 with pandas 3 or later (which cannot read such files)
  now raises a clear error message explaining how to convert the file, instead of an obscure
  ``TypeError``.


Fixes
^^^^^

* setting a subset of an integer array to NaN, an infinite value or a float outside the range of
  its dtype (e.g. ``arr[arr == 0] = nan``, ``arr['a0'] = 1e300`` or a negative value in an
  unsigned integer array) raises an error again, instead of silently storing a meaningless
  (usually huge negative) number. This was a regression in larray 0.35.1. Setting a subset of an
  integer array to **an array** containing such values now also raises an error. This variant
  already silently stored meaningless numbers (and produced a misleading division by 0 warning).

* loading an Excel range (or using :py:obj:`from_lists()`) with numbers and an entirely empty
  column now returns an array of floats (with NaN for empty cells) instead of an array of objects.

* fixed :py:obj:`from_frame()` and functions reading files (e.g. :py:obj:`read_excel()`)
  returning axes with the object dtype for numeric labels in some cases (e.g. when reading an Excel
  range with empty cells), instead of a numeric dtype. Among other things, this made writing them
  to HDF files emit a PerformanceWarning. This was a regression in larray 0.35.1.

* creating an axis with the same name both in the labels string and as the name argument (e.g.
  ``Axis('age=0..10', name='age')``) emits a warning instead of raising an error. It still raises
  an error when the two names differ. The error was introduced in larray 0.35.0.

* fixed aggregate methods (e.g. ``arr.sum()`` or ``arr.min('a')``) keeping the aggregated array
  in memory until Python's garbage collector ran, which could use huge amounts of memory when
  aggregating large arrays repeatedly.

* fixed importing larray when pydantic 1.x is installed. Only CheckedArray,
  CheckedSession and CheckedParameters require pydantic (>= 2). This was a
  regression in larray 0.35.0.

* fixed setting a subset of an array with an array with the same shape but
  only anonymous wildcard axes, such as one created from a numpy array
  (e.g. ``Array(ndarray)``) or by calling ``.astype()`` on an Excel range
  (closes :issue:`1202`).

* fixed binary operations (e.g. ``arr + other``) when the right operand has the
  same shape as the left one but only anonymous wildcard axes
  (see :issue:`1202`).

* fixed the warning emitted when setting a subset of an array with a value
  which can be converted to a numpy array (e.g. an Excel range) but is not one
  already. It mentioned the type of the value (e.g. "Range dtype") instead of
  the dtype of its data, even if converting it was safe (see :issue:`1202`).

* fixed indexing an array which has an axis with the object dtype using an
  array key with more than one dimension (closes :issue:`1203`).
  This was a regression in larray 0.35.1.

* fixed taking a subset by position of a group defined by a slice (e.g.
  ``axis['a1':'a4'][-1]``). It returned wrong labels or failed in many cases (negative
  positions, slices without a start or stop, groups without an end, numpy integers, ...).

* fixed saving arrays with labels of mixed types (e.g. strings and numbers) to HDF files: these
  labels were read back as strings (see :issue:`1195`), and arrays with labels which are equal
  in Python (e.g. ``1`` and ``True``) failed to save or were read back wrong. Labels of mixed
  types (also those of axes and groups) are now stored with their types, instead of being
  pickled, which made files unsafe to load from untrusted sources. Older larray versions can
  still read these files, but get such labels as strings. Files written by older larray versions
  still give such labels as strings.

* strings and bytes saved to HDF files, either as single values in a session or as arrays of
  strings, are no longer pickled. Each such value or array used to take at least 1 MB in the file
  (1 MB per column for arrays with pandas 3, see :issue:`1184`). Older larray versions can still
  read these files, but get such strings as bytes.

* fixed saving numpy scalars (e.g. a single value taken from an array) in a session to an HDF or
  pickle file: integers and booleans were silently not saved, and the other types made the whole
  file fail to load.

* fixed writing to an Excel sheet an array of objects containing scalar (0-dimensional) numpy
  arrays (closes :issue:`873`).

* fixed displaying arrays with too many columns to fit the display width: some columns which
  could have been shown were hidden, and no data at all was shown when even a single column on
  each side did not fit. In that case, the first and last columns are now shown anyway
  (closes :issue:`1010`).

* fixed :py:obj:`Group.equals()` (and thus :py:obj:`Session.equals()`) raising an error instead
  of returning False when comparing groups of different lengths, one of which has an array key
  (e.g. a group loaded from a file).

* fixed :py:obj:`Array.ptp()` along several (but not all) axes. It raised an error.

* indexing an array with a key of an unsupported type (e.g. ``arr[None]``) now raises a
  TypeError instead of an AssertionError (closes :issue:`1095`).

* fixed the error message when the ``layout`` given to :py:obj:`Array.plot()` has fewer cells
  than the number of subplots. It complained about an ``ax`` argument the user did not give.

* the warning about an invalid value (NaN) emitted by :py:obj:`Array.ratio()` and
  :py:obj:`Array.percent()` (e.g. when dividing 0 by a sum of 0) now points to the line calling
  them instead of a line inside larray.

* removed the broken links to an interactive online version (on Binder) of the tutorial
  notebooks in the documentation (closes :issue:`1133`).

* fixed looking up labels of an axis after replacing its labels in place
  (``axis.labels = new_labels``): the positions of the old labels were used if some labels had
  already been looked up. Note that replacing the labels of an axis in place is discouraged: use
  ``arr.set_labels()`` instead.

* fixed :py:obj:`Group.equals()` raising an error when comparing a group of a single label with
  one using a numpy scalar instead (e.g. ``year[2021].equals(year[np.int64(2021)])``).


Dependencies
^^^^^^^^^^^^

* added support for pandas 3.1.

* the larrayenv metapackage now allows pandas 3.0 and 3.1, and numpy 2.4 and 2.5.

* larray now requires numpy >= 1.25 and pandas >= 2.0.3. Earlier versions did
  not work anyway.
