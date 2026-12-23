Symbolic utilities
==================

.. currentmodule:: cubie.odesystems.symbolic.sym_utils

.. py:data:: RESERVED_CODEGEN_PREFIX
   :type: str

   Prefix (``"_cubie_codegen_"``) that cubie reserves for generated
   identifiers. Cubie rejects user variable or function names starting
   with this prefix.

.. autofunction:: hash_system_definition

.. autofunction:: topological_sort

.. autofunction:: cse_and_stack

.. autofunction:: prune_unused_assignments
