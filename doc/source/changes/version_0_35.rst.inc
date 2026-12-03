.. py:currentmodule:: larray


Syntax changes
^^^^^^^^^^^^^^

* renamed ``stacked`` argument of :py:obj:`Array.plot()` to ``stack``. This
  also impacts all the relevant kind-specific sub-methods
  (:py:obj:`Array.plot.area()`, :py:obj:`Array.plot.bar()`,
  :py:obj:`Array.plot.barh()`, and :py:obj:`Array.plot.line()`).

* all align() methods (:py:obj:`Axis.align()`, :py:obj:`AxisCollection.align()`
  and :py:obj:`Array.align()`) only take options (``join``, ``axes`` and/or
  ``fill_value``) as keywords arguments. Extra positional arguments will be
  considered as more objects to align (see below).


Backward incompatible changes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* Plots made with :py:obj:`Array.plot()` in a Python script will be shown by
  default, unless either the filepath (see below) or ax arguments are used.
  Shown plots will open a window and pause the running script until the window
  is closed by the user. To revert to the previous behavior, use show=False.

* Using :py:obj:`CheckedSession`, :py:obj:`CheckedParameters` or
  :py:obj:`CheckedArray` now requires installing pydantic >= 2
  (closes :issue:`1075`).

* the warning introduced in LArray 0.34 (see :issue:`994`) when targeting a
  label in an aggregated array using the group that created it, has been
  changed to an error. The aggregated array label should be used instead.
  This was a seldom used feature which was complex to keep working and had a
  significant performance cost in some cases, even when the feature is not
  used.

* creating an axis with both a name in the labels string and a name argument (e.g.
  ``Axis('age=0..10', name='age')``) now raises an error. The name argument used to be silently
  ignored.


Future breaking changes
^^^^^^^^^^^^^^^^^^^^^^^

* array[slice_group_from_an_incompatible_axis],
  array.sum(slice_group_from_an_incompatible_axis) and
  axis[slice_group_from_an_incompatible_axis] will change behavior in a future
  release.

  It currently evaluates the slice on the array axis instead of first
  evaluating the slice on the axis it was created on, then take the
  corresponding labels from the array axis. For example:

    >>> arr = ndtest(3)
    >>> arr
    a  a0  a1  a2
        0   1   2
    >>> other_axis_a = Axis('a=a0,a1')
    >>> group = other_axis_a[:]
    >>> print(group)
    ['a0' 'a1']
    >>> arr[group]  # <-- current
    a  a0  a1  a2
        0   1   2
    >>> arr[group]  # <-- future
    a  a0  a1
        0   1

  Even though this behavior is considered a bug, some of our users actually
  relied on this behavior. As a consequence, only a (loud) warning is issued for
  this release and the behavior was NOT changed yet. We will turn that warning
  to an error in larray 0.36 and change the behavior in an even more distant
  release (larray 0.37 at the earliest). See :issue:`1117`, :issue:`1146`
  and :issue:`1154` for more details.


New features
^^^^^^^^^^^^

* added support for Python 3.13 (closes :issue:`1128`).

* :py:obj:`Array.plot()` now has an ``animate`` argument to produce animated
  plots. The argument takes an axis (it also supports several axes but that is
  rarely useful) and will create an animation, with one image per label of that
  axis. For example,

    >>> arr.plot.bar(animate='year')

  will create an animated bar plot with one frame per year.

* implemented :py:obj:`Array.plot()` ``filepath`` argument to save plots to a
  file directly, without having to use the matplotlib API.

* implemented :py:obj:`Array.plot()` ``show`` argument to display plots
  directly, without having to use the matplotlib API. This is the new default
  behavior, unless a ``filepath`` is given.

* implemented a new kind of plot: ``heatmap``. It can be used like this:

    >>> arr.plot.heatmap()

* implemented :py:obj:`Session.align()` to align all the arrays in several
  sessions at once. Closes :issue:`501`.


Miscellaneous improvements
^^^^^^^^^^^^^^^^^^^^^^^^^^

* :py:obj:`Array.plot()` ``stack`` argument (previously called ``stacked``) can
  now take an axis (or several axes) to specify which axes to stack, instead of
  always stacking the last axis. For example, a plot with genders stacked
  could be specified as:

    >>> arr.plot.bar(stack='gender')

* :py:obj:`from_frame()` and :py:obj:`asarray()` now support Pandas DataFrames
  with more than one level (row) of columns (closes :issue:`466`).

* :py:obj:`Array.to_frame()` gained an ``ncolaxes`` argument to control how many
  axes should be used as columns (defaults to 1, as before).

* made :py:obj:`ipfp()` slightly faster when display_progress is False.

* all align() methods (:py:obj:`Axis.align()`, :py:obj:`AxisCollection.align()`
  and :py:obj:`Array.align()`) now support aligning more than two objects at
  once by passing them as positional arguments. For example:

    >>> array1.align(array2, array3, join='outer')


Fixes
^^^^^

* fixed error message when trying to take a subset of an array with an array
  key which has ndim > 1 and some bad values in the key. The message was also
  improved (see the issue for details). Closes :issue:`1134`.

* added support for Pandas Series in :py:obj:`asarray()`. This is considered a
  fix because it kind of worked but silently ignored the index and name of the
  series (closes :issue:`895`).

* fixed evaluating operations involving X.axis and an array when
  that operation is only valid in the context of a larger array by delaying
  the evaluation until the larger array is known (closes :issue:`1129`).
