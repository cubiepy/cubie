Expression engine
=================

.. module:: cubie.odesystems.symbolic.engine

In :mod:`cubie.odesystems.symbolic.engine`, cubie represents symbolic
expressions as interned DAG nodes and runs the pipeline passes that turn
parsed equations into Numba-CUDA source: SymPy conversion, algebraic
folding, substitution, differentiation, common-subexpression
elimination, dependency ordering, dead-assignment pruning and CUDA
printing.

You should build expression nodes through the constructor functions
(:func:`num`, :func:`sym`, :func:`add`, and so on) rather than
instantiating node classes directly so that cubie can intern identical
subexpressions.

Expression nodes
----------------

.. autoclass:: Expr
   :members:
   :show-inheritance:

.. autoclass:: Num
   :members:
   :show-inheritance:

.. autoclass:: Sym
   :members:
   :show-inheritance:

.. autoclass:: Local
   :members:
   :show-inheritance:

.. autoclass:: Arr
   :members:
   :show-inheritance:

.. autoclass:: Add
   :members:
   :show-inheritance:

.. autoclass:: Mul
   :members:
   :show-inheritance:

.. autoclass:: Pow
   :members:
   :show-inheritance:

.. autoclass:: Call
   :members:
   :show-inheritance:

.. autoclass:: Piecewise
   :members:
   :show-inheritance:

.. autoclass:: Rel
   :members:
   :show-inheritance:

.. autoclass:: BoolOp
   :members:
   :show-inheritance:

.. autoclass:: BoolConst
   :members:
   :show-inheritance:

Constants
---------

.. py:data:: ZERO
   :type: Num

   Interned integer literal ``0``.

.. py:data:: ONE
   :type: Num

   Interned integer literal ``1``.

.. py:data:: NEG_ONE
   :type: Num

   Interned integer literal ``-1``.

.. py:data:: TRUE
   :type: BoolConst

   Interned boolean literal ``True``.

.. py:data:: FALSE
   :type: BoolConst

   Interned boolean literal ``False``.

Constructors and predicates
---------------------------

.. autofunction:: num

.. autofunction:: sym

.. autofunction:: local

.. autofunction:: arr

.. autofunction:: add

.. autofunction:: mul

.. autofunction:: sub

.. autofunction:: div

.. autofunction:: neg

.. autofunction:: pow_

.. autofunction:: call

.. autofunction:: piecewise

.. autofunction:: rel

.. autofunction:: bool_op

.. autofunction:: is_zero

.. autofunction:: is_one

.. autofunction:: int_value

Transforms, differentiation and cost estimation
-----------------------------------------------

.. autofunction:: xreplace

.. autofunction:: expand

.. autofunction:: rationalize

.. autofunction:: diff

.. autofunction:: free_atoms

.. autofunction:: count_ops

.. autofunction:: count_device_ops

SymPy conversion
----------------

.. autofunction:: from_sympy

.. autofunction:: to_sympy

.. autofunction:: convert_assignments

.. autofunction:: derivative_name_map

Assignment passes
-----------------

.. autofunction:: topological_sort

.. autofunction:: prune_unused

.. autofunction:: cse_and_stack

.. currentmodule:: cubie.odesystems.symbolic.engine.assignments

.. autofunction:: dfs_order

CUDA printing
-------------

.. currentmodule:: cubie.odesystems.symbolic.engine

.. autoclass:: IRPrinter
   :members:
   :show-inheritance:

.. py:data:: CUDA_FUNCTIONS
   :type: dict[str, str]

   Mapping from engine IR function names (such as ``"exp"``, ``"Abs"``
   and ``"ceiling"``) to the Numba-CUDA ``math.*`` or builtin names
   that cubie emits during source printing.

.. autofunction:: print_cuda

.. autofunction:: print_cuda_multiple

.. currentmodule:: cubie.odesystems.symbolic.engine.printer

.. autofunction:: indent_lines

System-IR adapters
------------------

.. module:: cubie.odesystems.symbolic.engine.adapter

.. autoclass:: BufferMaps
   :members:
   :show-inheritance:

.. autoclass:: SystemIR
   :members:
   :show-inheritance:

.. autofunction:: buffer_maps

.. autofunction:: system_ir

Exceptions
----------

.. currentmodule:: cubie.odesystems.symbolic.engine

.. autoexception:: ConversionError
   :show-inheritance:

.. autoexception:: DifferentiationError
   :show-inheritance:
