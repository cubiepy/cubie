"""Patch ``numba-cuda-mlir`` with the open pull requests cubie uses.

Each pull-request section replaces the functions, methods, and classes
changed by that pull request with their source as merged onto the
upstream base of the pinned ``cubie-numba-cuda-mlir`` wheel. Defining
a decorated lowering registers it again for its signatures, replacing
the stock lowering. The remaining sections hold cubie's own patches.
Importing this module applies every section and registers cubie's
typed-IR block scheduler.

Modified numba-cuda-mlir source: (c) NVIDIA CORPORATION; Apache 2.0.
"""

import ast
import contextvars
import copy
import inspect
import math
import operator
import warnings
from typing import Any, Callable, Dict

from numba_cuda_mlir import ast_transforms as _ast_transforms
from numba_cuda_mlir import descriptor as _descriptor
from numba_cuda_mlir import lowering_utilities as _lu
from numba_cuda_mlir import mlir_compiler as _mlir_compiler
from numba_cuda_mlir import mlir_lowering as _ml
from numba_cuda_mlir import models as _models
from numba_cuda_mlir import numbair_transforms as _numbair_transforms
from numba_cuda_mlir.ast_transforms import common as _ast_common
from numba_cuda_mlir.ast_transforms import consteval as _ast_consteval
from numba_cuda_mlir.cuda import experimental as _cuda_experimental
from numba_cuda_mlir.extending import register_typed_planner
from numba_cuda_mlir.lowering import builtins as _lbuiltins
from numba_cuda_mlir.lowering import math as _lmath
from numba_cuda_mlir.lowering_utilities import context as _lu_context
from numba_cuda_mlir.numba_cuda import types
from numba_cuda_mlir.numba_cuda import utils as _nb_utils
from numba_cuda_mlir.numba_cuda.core import (
    compiler as _nb_core_compiler,
)
from numba_cuda_mlir.numba_cuda.core import (
    errors as _nb_errors,
)
from numba_cuda_mlir.numba_cuda.core import (
    inline_closurecall as _nb_icc,
)
from numba_cuda_mlir.numba_cuda.core import (
    ir_utils as _nb_ir_utils,
)
from numba_cuda_mlir.numba_cuda.core import (
    typed_passes as _nb_typed_passes,
)
from numba_cuda_mlir.numba_cuda.core import (
    untyped_passes as _nb_untyped_passes,
)
from numba_cuda_mlir.numba_cuda.datamodel import (
    models as _nb_datamodel_models,
)
from numba_cuda_mlir.numba_cuda.types import functions as _nb_functions
from numba_cuda_mlir.numba_cuda.typing import context as _nb_context
from numba_cuda_mlir.numba_cuda.typing import templates as _nb_templates
from numba_cuda_mlir.typing import math as _tmath

# ------------------------------------------------------------------ #
# mixed-bool-float                                                   #
# ------------------------------------------------------------------ #


@_lmath.lower(operator.ne, types.Number, types.Number)
@_lmath.lower(operator.ne, types.Boolean, types.Boolean)
@_lmath.lower(operator.ne, types.Boolean, types.Number)
@_lmath.lower(operator.ne, types.Number, types.Boolean)
def ne_cg(builder, target, args, kwargs):
    return _lmath._bin_op_cg(operator.ne, builder, target, args, kwargs)


@_lmath.lower(operator.eq, types.Number, types.Number)
@_lmath.lower(operator.eq, types.Boolean, types.Boolean)
@_lmath.lower(operator.eq, types.Boolean, types.Number)
@_lmath.lower(operator.eq, types.Number, types.Boolean)
def eq_cg(builder, target, args, kwargs):
    return _lmath._bin_op_cg(operator.eq, builder, target, args, kwargs)


@_lmath.lower(operator.lt, types.Number, types.Number)
@_lmath.lower(operator.lt, types.Boolean, types.Boolean)
@_lmath.lower(operator.lt, types.Boolean, types.Number)
@_lmath.lower(operator.lt, types.Number, types.Boolean)
def lt_cg(builder, target, args, kwargs):
    return _lmath._bin_op_cg(operator.lt, builder, target, args, kwargs)


@_lmath.lower(operator.le, types.Number, types.Number)
@_lmath.lower(operator.le, types.Boolean, types.Boolean)
@_lmath.lower(operator.le, types.Boolean, types.Number)
@_lmath.lower(operator.le, types.Number, types.Boolean)
def le_cg(builder, target, args, kwargs):
    return _lmath._bin_op_cg(operator.le, builder, target, args, kwargs)


@_lmath.lower(operator.gt, types.Number, types.Number)
@_lmath.lower(operator.gt, types.Boolean, types.Boolean)
@_lmath.lower(operator.gt, types.Boolean, types.Number)
@_lmath.lower(operator.gt, types.Number, types.Boolean)
def gt_cg(builder, target, args, kwargs):
    return _lmath._bin_op_cg(operator.gt, builder, target, args, kwargs)


@_lmath.lower(operator.ge, types.Number, types.Number)
@_lmath.lower(operator.ge, types.Boolean, types.Boolean)
@_lmath.lower(operator.ge, types.Boolean, types.Number)
@_lmath.lower(operator.ge, types.Number, types.Boolean)
def ge_cg(builder, target, args, kwargs):
    return _lmath._bin_op_cg(operator.ge, builder, target, args, kwargs)


def apply_mixed_bool_float() -> None:
    """Install the comparison lowerings that accept Boolean/Number pairs."""
    _lmath.ne_cg = ne_cg
    _lmath.eq_cg = eq_cg
    _lmath.lt_cg = lt_cg
    _lmath.le_cg = le_cg
    _lmath.gt_cg = gt_cg
    _lmath.ge_cg = ge_cg


apply_mixed_bool_float()


# ------------------------------------------------------------------ #
# value-form-stack-slots                                             #
# ------------------------------------------------------------------ #


def _data_model_get_stack_slot_type(self):
    return self.get_data_type()


def _data_model_as_stack_slot(self, builder, value):
    return self.as_data(builder, value)


def _data_model_from_stack_slot(self, builder, value):
    return self.from_data(builder, value)


def _struct_model_init(self, dmm, fe_type, members):
    super(_models.StructModel, self).__init__(dmm, fe_type)
    if members:
        self._fields, self._members = zip(*members)
    else:
        self._fields = self._members = ()
    self._models = tuple([self._dmm.lookup(t) for t in self._members])
    self._value_type = None
    self._data_type = None
    self._stack_slot_type = None
    self.be_type = self.get_value_type()


def _struct_model_get_stack_slot_type(self):
    if self._stack_slot_type is None:
        self._stack_slot_type = _models.llvm.StructType.get_literal(
            [model.get_stack_slot_type() for model in self._models]
        )
    return self._stack_slot_type


def _struct_model_from(self, methname, builder, value, in_type):
    out = _models.llvm.UndefOp(self.get_value_type()).result
    for i, model in enumerate(self._models):
        field = _models.llvm.extractvalue(in_type.body[i], value, [i])
        converted = getattr(model, methname)(builder, field)
        out = _models.llvm.insertvalue(out, converted, [i])
    return out


def _struct_model_from_data(self, builder, value):
    return self._from("from_data", builder, value, self.get_data_type())


def _struct_model_as_stack_slot(self, builder, value):
    return self._as(
        "as_stack_slot", builder, value, self.get_stack_slot_type()
    )


def _struct_model_from_stack_slot(self, builder, value):
    return self._from(
        "from_stack_slot", builder, value, self.get_stack_slot_type()
    )


def _storage_primitive_model_get_stack_slot_type(self):
    return self.get_value_type()


def _storage_primitive_model_as_stack_slot(self, builder, value):
    return value


def _storage_primitive_model_from_stack_slot(self, builder, value):
    return value


def _allocate_stack_slot_for_type(self, var_type):
    if isinstance(var_type, types.BaseTuple):
        return tuple(
            self._allocate_stack_slot_for_type(elem_type)
            for elem_type in self._tuple_element_types(var_type)
        )

    mlir_type = self.get_stack_slot_type(var_type)
    if not _ml._is_valid_memref_element_type(mlir_type):
        return self.alloca(mlir_type, count=1)

    memref_type = _ml.ir.MemRefType.get(shape=[1], element_type=mlir_type)
    return _ml.memref.alloca(
        memref=memref_type, dynamic_sizes=[], symbol_operands=[]
    )


def _allocate_stack_slot(self, var_type):
    if isinstance(var_type, types.UniTuple):
        elem_mlir_type = self.get_stack_slot_type(var_type.dtype)
        memref_type = _ml.ir.MemRefType.get(
            shape=[var_type.count], element_type=elem_mlir_type
        )
        return _ml.memref.alloca(
            memref=memref_type, dynamic_sizes=[], symbol_operands=[]
        )
    return self._allocate_stack_slot_for_type(var_type)


def allocate_stack_space_for_vars_with_multiple_assigns(
    self, var_assign_count
):
    _ml.trace()
    for var_name, count in var_assign_count.items():
        if count > 1:
            var_type = self.get_numba_type(var_name)
            if isinstance(var_type, types.NoneType):
                continue
            slot = self._allocate_stack_slot(var_type)
            self.varmap[var_name] = slot
            if not isinstance(slot, tuple) and isinstance(
                slot.type, _ml.MemRefType
            ):
                self._tag_alloca_for_deferred_dbg_declare(var_name, slot)
    if (
        self._debug_full
        and self._di_builder is not None
        and self._di_builder.valid
    ):
        self._allocate_poly_dbg_slots()


def _decref_stack_slot(self, var_type, slot):
    if isinstance(var_type, types.BaseTuple):
        assert isinstance(slot, tuple)
        for elem_type, elem_slot in zip(
            self._tuple_element_types(var_type), slot
        ):
            if self.nrt.type_has_nrt_meminfo(elem_type):
                self._decref_stack_slot(elem_type, elem_slot)
        return

    self.decref(var_type, self._load_stack_slot(var_type, slot))
    null = _ml.llvm.mlir_zero(res=self.get_stack_slot_type(var_type))
    self._write_stack_slot(slot, null)


def _load_stack_slot(self, var_type, slot):
    # UniTuple multi-assign uses a packed memref; heterogeneous
    # BaseTuple multi-assign uses per-element stack slots.
    if isinstance(var_type, types.UniTuple) and not isinstance(slot, tuple):
        return tuple(
            self.from_stack_slot(
                var_type.dtype,
                _ml.memref.load(memref=slot, indices=[_ml.index_of(i)]),
            )
            for i in range(var_type.count)
        )

    if isinstance(var_type, types.BaseTuple):
        assert isinstance(slot, tuple)
        return tuple(
            self._load_stack_slot(elem_type, elem_slot)
            for elem_type, elem_slot in zip(
                self._tuple_element_types(var_type), slot
            )
        )

    if isinstance(slot.type, _ml.MemRefType):
        _ml.trace("")
        index = _ml.index_of(0)
        _ml.trace("index=%s", index)
        loadOp = _ml.memref.load(memref=slot, indices=[index])
        _ml.trace("loadOp=%s", loadOp)
        return self.from_stack_slot(var_type, loadOp)

    _ml.trace("Loading %s from LLVM stack slot", type(var_type).__name__)
    stored = _ml.llvm.load(res=self.get_stack_slot_type(var_type), addr=slot)
    return self.from_stack_slot(var_type, stored)


def _load_var(self, var: _ml.numba_ir.Var) -> Any:
    """
    Load the value from the given numba variable.
    """
    _ml.trace("var=%s", var)
    if isinstance(var, (list, tuple)):
        return [self.load_var(v) for v in var]

    assert self.var_lowered(var), f"Var {var.name} not found in varmap."

    if self._is_poly_debug_var(var.name):
        return self._load_poly_debug_var(var.name)

    if (
        var.name in self.var_assign_count
        and self.var_assign_count[var.name] > 1
    ):
        # if variable is stack allocated (multiple assigned),
        # load the variable from stack
        var_type = self.get_numba_type(var.name)
        return self._load_stack_slot(var_type, self.varmap[var.name])
    elif var.name in self._debug_forced_alloca:
        # variable forced to memref.alloca for debug info.
        return _ml.memref.load(
            memref=self.varmap[var.name], indices=[_ml.index_of(0)]
        )
    else:
        _ml.trace("")
        # the variable is promoted to register,
        # load the value from varmap
        return self.varmap[var.name]


def _store_stack_slot(self, var_type, slot, value):
    # UniTuple multi-assign uses a packed memref; heterogeneous
    # BaseTuple multi-assign uses per-element stack slots.
    if isinstance(var_type, types.UniTuple) and not isinstance(slot, tuple):
        assert isinstance(value, (tuple, list))
        for i, elem in enumerate(value):
            stored = self.as_stack_slot(var_type.dtype, elem)
            _ml.memref.store(
                value=stored, memref=slot, indices=[_ml.index_of(i)]
            )
        return

    if isinstance(var_type, types.BaseTuple):
        assert isinstance(slot, tuple)
        assert isinstance(value, (tuple, list))
        for elem_type, elem_slot, elem_value in zip(
            self._tuple_element_types(var_type), slot, value
        ):
            self._store_stack_slot(elem_type, elem_slot, elem_value)
        return

    if isinstance(var_type, types.Optional) and not isinstance(
        value, (_ml.ir.Value, _ml.ir.OpView)
    ):
        value = self._cast_to_optional(types.NoneType("none"), var_type, None)

    if self.nrt.type_has_nrt_meminfo(var_type) and isinstance(
        value, _ml.ir.Value
    ):
        self.decref(var_type, self._load_stack_slot(var_type, slot))

    stored_value = (
        self.as_stack_slot(var_type, value)
        if isinstance(value, (_ml.ir.Value, _ml.RangeObject))
        else value
    )
    self._write_stack_slot(slot, stored_value)


def _write_stack_slot(self, slot, stored_value):
    if isinstance(slot.type, _ml.MemRefType):
        _ml.memref.store(
            value=stored_value, memref=slot, indices=[_ml.index_of(0)]
        )
    else:
        _ml.trace("Storing to LLVM stack slot")
        _ml.llvm.store(value=stored_value, addr=slot)


def store_var(self, var, value):
    """
    Store the value (MLIR Op) into the given variable.
    """
    _ml.trace("var=%s value=%s", var, value)
    if self._debug_full:
        base_name = self._canonical_dbg_var_name(var.name)
        if self._poly_dbg_alloca.get(base_name) is not None:
            self._store_poly_dbg_var(var.name, value)
            return
    if (
        var.name in self.var_assign_count
        and self.var_assign_count[var.name] > 1
    ):
        # if variable is stack allocated (multiple assigned),
        # store the value to stack
        assert self.var_lowered(var), (
            f"Stack allocated var {var.name} not found in varmap."
        )

        var_type = self.get_numba_type(var.name)
        self._store_stack_slot(var_type, self.varmap[var.name], value)
    else:
        # the value can be safely stored in register,
        # register the value in varmap
        assert not self.var_lowered(var) or isinstance(
            self.get_numba_type(var.name), types.BaseTuple
        ), f"Var {var.name} already defined in varmap."
        numba_type = self._get_numba_type_for_dbg_var(var.name)
        if (
            self._debug_full
            and isinstance(numba_type, types.Complex)
            and isinstance(value, (_ml.ir.Value, _ml.ir.OpView))
        ):
            # Force single-assign complex vars onto stack so deferred dbg.declare
            # has a stable pointer location after memref->LLVM lowering.
            mlir_value = (
                value.result if isinstance(value, _ml.ir.OpView) else value
            )
            memref_type = _ml.ir.MemRefType.get(
                shape=[1], element_type=mlir_value.type
            )
            alloca_op = _ml.memref.alloca(
                memref=memref_type, dynamic_sizes=[], symbol_operands=[]
            )
            _ml.memref.store(
                value=mlir_value, memref=alloca_op, indices=[_ml.index_of(0)]
            )
            self.varmap[var.name] = alloca_op
            self._debug_forced_alloca.add(var.name)
            self._tag_alloca_for_deferred_dbg_declare(var.name, alloca_op)
        else:
            self.varmap[var.name] = value

    self._emit_dbg_value(var.name, value)


def _lower_get_stack_slot_type(self, ty):
    return self._lookup_model(ty).get_stack_slot_type()


def _lower_as_stack_slot(self, ty, value):
    return self._lookup_model(ty).as_stack_slot(self, value)


def _lower_from_stack_slot(self, ty, value):
    return self._lookup_model(ty).from_stack_slot(self, value)


def apply_value_form_stack_slots() -> None:
    """Keep multiply-assigned locals in their value form on the stack."""
    data_model = _nb_datamodel_models.DataModel
    data_model.__doc__ = """
    DataModel describe how a FE type is represented in the LLVM IR at
    different contexts.

    Contexts are:

    - value: representation inside function body.  Maybe stored in stack.
    The representation here are flexible.

    - data: representation used when storing into containers (e.g. arrays).

    - argument: representation used for function argument.  All composite
    types are unflattened into multiple primitive types.

    - return: representation used for return argument.

    - stack slot: representation used for a local variable held in a stack slot.

    Throughput the compiler pipeline, a LLVM value is usually passed around
    in the "value" representation.  All "as_" prefix function converts from
    "value" representation.  All "from_" prefix function converts to the
    "value"  representation.

    """
    data_model.get_stack_slot_type = _data_model_get_stack_slot_type
    data_model.as_stack_slot = _data_model_as_stack_slot
    data_model.from_stack_slot = _data_model_from_stack_slot

    struct_model = _models.StructModel
    struct_model.__init__ = _struct_model_init
    struct_model.get_stack_slot_type = _struct_model_get_stack_slot_type
    struct_model._from = _struct_model_from
    struct_model.from_data = _struct_model_from_data
    struct_model.as_stack_slot = _struct_model_as_stack_slot
    struct_model.from_stack_slot = _struct_model_from_stack_slot

    storage_model = _models.StoragePrimitiveModel
    storage_model.get_stack_slot_type = (
        _storage_primitive_model_get_stack_slot_type
    )
    storage_model.as_stack_slot = _storage_primitive_model_as_stack_slot
    storage_model.from_stack_slot = _storage_primitive_model_from_stack_slot

    lower_class = _ml.MLIRLower
    lower_class._allocate_stack_slot_for_type = _allocate_stack_slot_for_type
    lower_class._allocate_stack_slot = _allocate_stack_slot
    lower_class.allocate_stack_space_for_vars_with_multiple_assigns = (
        allocate_stack_space_for_vars_with_multiple_assigns
    )
    lower_class._decref_stack_slot = _decref_stack_slot
    lower_class._load_stack_slot = _load_stack_slot
    lower_class._load_var = _load_var
    lower_class._store_stack_slot = _store_stack_slot
    lower_class._write_stack_slot = _write_stack_slot
    lower_class.store_var = store_var
    lower_class.get_stack_slot_type = _lower_get_stack_slot_type
    lower_class.as_stack_slot = _lower_as_stack_slot
    lower_class.from_stack_slot = _lower_from_stack_slot


apply_value_form_stack_slots()


# ------------------------------------------------------------------ #
# perf-inline-callee-ir-cache                                        #
# ------------------------------------------------------------------ #


def _compiler_base_init(
    self,
    typingctx,
    targetctx,
    library,
    args,
    return_type,
    flags,
    locals,
    call_conv=None,
    abi_info=None,
):
    # Make sure the environment is reloaded
    _nb_core_compiler.config.reload_config()

    self.state = _nb_core_compiler.StateDict()

    self.state.typingctx = typingctx
    self.state.targetctx = _nb_core_compiler._make_subtarget(targetctx, flags)
    self.state.library = library
    self.state.args = args
    self.state.return_type = return_type
    self.state.flags = flags
    self.state.locals = locals

    # Results of various steps of the compilation pipeline
    self.state.bc = None
    self.state.func_id = None
    self.state.func_ir = None
    self.state.lifted = None
    self.state.lifted_from = None
    self.state.typemap = None
    self.state.calltypes = None
    self.state.type_annotation = None
    # holds arbitrary inter-pipeline stage meta data
    self.state.metadata = {}
    self.state.reload_init = []
    # hold this for e.g. with_lifting, null out on exit
    self.state.pipeline = self
    # InlineWorker.inline_function keeps each callee's untyped IR here for this compilation
    self.inline_callee_irs = {}

    if call_conv is None:
        call_conv = _nb_core_compiler.CUDACallConv(self.state.targetctx)
    if abi_info is None:
        abi_info = {}

    self.state.call_conv = call_conv
    self.state.abi_info = abi_info

    self.state.status = _nb_core_compiler._CompileStatus(
        can_fallback=self.state.flags.enable_pyobject
    )


def _loc_deepcopy(self, memo):
    return self


def _inst_deepcopy(self, memo):
    new = object.__new__(type(self))
    memo[id(self)] = new
    new.__dict__.update(copy.deepcopy(self.__dict__, memo))
    return new


def _inline_worker_inline_ir(
    self, caller_ir, block, i, callee_ir, callee_freevars, arg_typs=None
):
    """Inlines the callee_ir in the caller_ir at statement index i of block
    `block`, callee_freevars are the free variables for the callee_ir. If
    the callee_ir is derived from a function `func` then this is
    `func.__code__.co_freevars`. If `arg_typs` is given and the InlineWorker
    instance was initialized with a typemap and calltypes then they will be
    appropriately updated based on the arg_typs.
    """

    # Always copy the callee IR, it gets mutated
    callee_ir_original = callee_ir
    callee_ir = callee_ir.copy()
    callee_ir.blocks = copy.deepcopy(callee_ir_original.blocks)

    # check that the contents of the callee IR is something that can be
    # inlined if a validator is present
    if self.validator is not None:
        self.validator(callee_ir)
    scope = block.scope
    instr = block.body[i]
    call_expr = instr.value
    callee_blocks = callee_ir.blocks
    from numba_cuda_mlir.numba_cuda.core import ir_utils

    # 1. relabel callee_ir by adding an offset
    max_label = max(
        ir_utils._the_max_label.next(),
        max(caller_ir.blocks.keys()),
    )
    callee_blocks = _nb_icc.add_offset_to_labels(callee_blocks, max_label + 1)
    callee_blocks = _nb_icc.simplify_CFG(callee_blocks)
    callee_ir.blocks = callee_blocks
    min_label = min(callee_blocks.keys())
    max_label = max(callee_blocks.keys())
    #    reset globals in ir_utils before we use it
    ir_utils._the_max_label.update(max_label)
    self.debug_print("After relabel")
    _nb_icc._debug_dump(callee_ir)

    # 2. rename all local variables in callee_ir with new locals created in
    # caller_ir
    callee_scopes = _nb_icc._get_all_scopes(callee_blocks)
    self.debug_print("callee_scopes = ", callee_scopes)
    #    one function should only have one local scope
    assert len(callee_scopes) == 1
    callee_scope = callee_scopes[0]
    var_dict = {}
    for var in tuple(callee_scope.localvars._con.values()):
        if var.name not in callee_freevars:
            inlined_name = _nb_icc._created_inlined_var_name(
                callee_ir.func_id.unique_name, var.name
            )
            # Update the caller scope with the new names
            new_var = scope.redefine(inlined_name, loc=var.loc)
            # Also update the callee scope with the new names. Should the
            # type and call maps need updating (which requires SSA form) the
            # transformation to SSA is valid as the IR object is internally
            # consistent.
            callee_scope.redefine(inlined_name, loc=var.loc)
            var_dict[var.name] = new_var
    self.debug_print("var_dict = ", var_dict)
    _nb_icc.replace_vars(callee_blocks, var_dict)
    self.debug_print("After local var rename")
    _nb_icc._debug_dump(callee_ir)

    # 3. replace formal parameters with actual arguments
    callee_func = callee_ir.func_id.func
    args = _nb_icc._get_callee_args(
        call_expr, callee_func, block.body[i].loc, caller_ir
    )

    # 4. Update typemap
    if self._permit_update_type_and_call_maps:
        if arg_typs is None:
            raise TypeError("arg_typs should have a value not None")
        self.update_type_and_call_maps(callee_ir, arg_typs)
        # update_type_and_call_maps replaces blocks
        callee_blocks = callee_ir.blocks

    self.debug_print("After arguments rename: ")
    _nb_icc._debug_dump(callee_ir)

    _nb_icc._replace_args_with(callee_blocks, args)
    # 5. split caller blocks into two
    new_blocks = []
    new_block = _nb_icc.ir.Block(scope, block.loc)
    new_block.body = block.body[i + 1 :]
    new_label = _nb_icc.next_label()
    caller_ir.blocks[new_label] = new_block
    new_blocks.append((new_label, new_block))
    block.body = block.body[:i]
    block.body.append(_nb_icc.ir.Jump(min_label, instr.loc))

    # 6. replace Return with assignment to LHS
    topo_order = _nb_icc.find_topo_order(callee_blocks)
    _nb_icc._replace_returns(callee_blocks, instr.target, new_label)

    # remove the old definition of instr.target too
    if (
        instr.target.name in caller_ir._definitions
        and call_expr in caller_ir._definitions[instr.target.name]
    ):
        # NOTE: target can have multiple definitions due to control flow
        caller_ir._definitions[instr.target.name].remove(call_expr)

    # 7. insert all new blocks, and add back definitions
    for label in topo_order:
        # block scope must point to parent's
        block = callee_blocks[label]
        block.scope = scope
        _nb_icc._add_definitions(caller_ir, block)
        caller_ir.blocks[label] = block
        new_blocks.append((label, block))
    self.debug_print("After merge in")
    _nb_icc._debug_dump(caller_ir)

    return callee_ir_original, callee_blocks, var_dict, new_blocks


def _cached_inline_function(
    self, caller_ir, block, i, function, arg_typs=None
):
    """Inlines the function in the caller_ir at statement index i of block
    `block`. If `arg_typs` is given and the InlineWorker instance was
    initialized with a typemap and calltypes then they will be appropriately
    updated based on the arg_typs. It runs the untyped passes over `function`
    once per compilation and reuses the resulting IR at later call sites.
    """
    callee_irs = self.pipeline.inline_callee_irs
    if function not in callee_irs:
        callee_irs[function] = self.run_untyped_passes(function)
    freevars = function.__code__.co_freevars
    return self.inline_ir(
        caller_ir, block, i, callee_irs[function], freevars, arg_typs=arg_typs
    )


def compile_to_numba_ir(
    mk_func,
    glbls,
    typingctx=None,
    targetctx=None,
    arg_typs=None,
    typemap=None,
    calltypes=None,
):
    """
    Compile a function or a make_function node to Numba IR.

    Rename variables and
    labels to avoid conflict if inlined somewhere else. Perform type inference
    if typingctx and other typing inputs are available and update typemap and
    calltypes.
    """
    from numba_cuda_mlir.numba_cuda.core import typed_passes

    # mk_func can be actual function or make_function node, or a njit function
    if hasattr(mk_func, "code"):
        code = mk_func.code
    elif hasattr(mk_func, "__code__"):
        code = mk_func.__code__
    else:
        raise NotImplementedError(
            "function type not recognized {}".format(mk_func)
        )
    f_ir = _nb_ir_utils.get_ir_of_code(glbls, code)
    _nb_ir_utils.remove_dels(f_ir.blocks)

    # relabel by adding an offset
    f_ir.blocks = _nb_ir_utils.add_offset_to_labels(
        f_ir.blocks, _nb_ir_utils._the_max_label.next()
    )
    max_label = max(f_ir.blocks.keys())
    _nb_ir_utils._the_max_label.update(max_label)

    # rename all variables to avoid conflict
    var_table = _nb_ir_utils.get_name_var_table(f_ir.blocks)
    new_var_dict = {}
    for name, var in var_table.items():
        new_var_dict[name] = var.scope.redefine(
            _nb_ir_utils.mk_unique_var(name), var.loc
        ).name
    _nb_ir_utils.replace_var_names(f_ir.blocks, new_var_dict)

    # perform type inference if typingctx is available and update type
    # data structures typemap and calltypes
    if typingctx:
        f_typemap, f_return_type, f_calltypes, _ = (
            typed_passes.type_inference_stage(
                typingctx, targetctx, f_ir, arg_typs, None
            )
        )
        # remove argument entries like arg.a from typemap
        arg_names = [vname for vname in f_typemap if vname.startswith("arg.")]
        for a in arg_names:
            f_typemap.pop(a)
        typemap.update(f_typemap)
        calltypes.update(f_calltypes)
    return f_ir


def apply_perf_inline_callee_ir_cache() -> None:
    """Cache callee IR per compilation and deep-copy it per call site."""
    _nb_core_compiler.CompilerBase.__init__ = _compiler_base_init
    _nb_icc.ir.Loc.__deepcopy__ = _loc_deepcopy
    _nb_icc.ir.Inst.__deepcopy__ = _inst_deepcopy
    worker = _nb_icc.InlineWorker
    worker.inline_ir = _inline_worker_inline_ir
    worker.inline_function = _cached_inline_function
    _nb_ir_utils.compile_to_numba_ir = compile_to_numba_ir
    _nb_untyped_passes.compile_to_numba_ir = compile_to_numba_ir


apply_perf_inline_callee_ir_cache()


# ------------------------------------------------------------------ #
# inlined-callee-ast-transforms-pr                                   #
# ------------------------------------------------------------------ #


@classmethod
def _consteval_is_consteval_call(cls, node: ast.expr) -> bool:
    """Check if a node is a call to consteval or literally."""
    if not isinstance(node, ast.Call):
        return False
    if isinstance(node.func, ast.Name):
        return node.func.id in cls.CONSTEVAL_NAMES
    elif isinstance(node.func, ast.Attribute):
        return node.func.attr in cls.CONSTEVAL_NAMES
    return False


def reads_parameters(func: Callable) -> bool:
    """Return whether a consteval in ``func`` reads one of its parameters."""
    tree = _ast_consteval.get_function_ast(func)
    if tree is None:
        return False

    is_consteval = _ast_consteval.ConstevalTransformer._is_consteval_call
    parameters = set(inspect.signature(func).parameters)
    for node in ast.walk(tree):
        if is_consteval(node):
            scanned = node.args
        elif isinstance(node, ast.With) and any(
            is_consteval(i.context_expr) for i in node.items
        ):
            scanned = node.body
        else:
            continue
        for part in scanned:
            if any(
                isinstance(n, ast.Name) and n.id in parameters
                for n in ast.walk(part)
            ):
                return True
    return False


def transform_inline_callee(
    pyfunc: Callable, targetoptions: dict, argtypes: tuple = None
) -> Callable | None:
    """Apply AST transforms to an inlinee under the caller's options and its call's argument types.

    Return None if a consteval in the inlinee reads one of its parameters and no ``argtypes`` are
    given, because the transform then needs the argument types.
    """
    if not targetoptions.get("experimental_ast_transforms", False):
        return pyfunc
    if argtypes is None and _ast_transforms.reads_parameters(pyfunc):
        return None

    transformed, _ = _ast_transforms.apply_ast_transforms(
        pyfunc, targetoptions, argtypes
    )
    return transformed


def recompile_function(
    func: Callable, tree: ast.Module, stored_values: dict = None
) -> Callable:
    """Compile a modified AST back into a function object.

    Args:
        func: The original function
        tree: The modified AST
        stored_values: Dict of name -> value for complex objects that need to be
            injected into the function's globals
    """
    # Shift the dedented tree's line numbers to the function's position in its file.
    ast.increment_lineno(tree, func.__code__.co_firstlineno - 1)
    code = compile(tree, inspect.getfile(func), "exec")

    # Find the function's code object in the compiled module
    func_code = None
    for const in code.co_consts:
        if (
            isinstance(const, _ast_common.types.CodeType)
            and const.co_name == func.__name__
        ):
            func_code = const
            break

    if func_code is None:
        raise ValueError(f"Could not find compiled code for {func.__name__}")

    # Build closure for the new function - only include cells that are still needed
    new_closure = None
    if func_code.co_freevars and func.__closure__:
        old_freevars = func.__code__.co_freevars
        old_closure = dict(zip(old_freevars, func.__closure__))
        new_closure = tuple(
            old_closure[name] for name in func_code.co_freevars
        )

    # Create a new globals dict with closure variables and stored values injected
    new_globals = func.__globals__.copy()

    # Add closure variables to globals - the recompiled code may treat them as globals
    # since it was compiled from source without the original closure context.
    # Skip empty cells (e.g. recursive self-references at decoration time).
    if func.__closure__ is not None:
        for name, cell in zip(func.__code__.co_freevars, func.__closure__):
            try:
                new_globals[name] = cell.cell_contents
            except ValueError:
                pass

    if stored_values:
        new_globals.update(stored_values)

    # Create new function with the modified code
    new_func = _ast_common.types.FunctionType(
        func_code,
        new_globals,
        func.__name__,
        func.__defaults__,
        new_closure,
    )
    new_func.__kwdefaults__ = func.__kwdefaults__
    new_func.__annotations__ = func.__annotations__
    new_func.__doc__ = func.__doc__
    new_func.__module__ = func.__module__
    new_func.__qualname__ = func.__qualname__

    return new_func


def get_compiler_class(
    targetoptions: Dict[str, Any],
    launch_config_tracker=None,
    backend_pass=_mlir_compiler.MLIRBackend,
):
    class MLIRCompiler(_mlir_compiler.CompilerBase):
        def define_pipelines(self):
            dpb = _mlir_compiler.DefaultPassBuilder
            pm = _mlir_compiler.PassManager("mlir")

            untyped_passes = dpb.define_untyped_pipeline(self.state)
            # Replace passes with numba_cuda_mlir-specific versions:
            # - LiteralUnroll -> NumbaCudaMlirLiteralUnroll (supports both literal_unroll versions)
            # - InlineInlinables -> NumbaCudaMlirInlineInlinables (skips self-recursive functions)
            modified_passes = []
            for impl, desc in untyped_passes.passes:
                if impl is _mlir_compiler.LiteralUnroll:
                    modified_passes.append(
                        (_mlir_compiler.NumbaCudaMlirLiteralUnroll, desc)
                    )
                elif impl is _mlir_compiler.InlineInlinables:
                    modified_passes.append(
                        (_mlir_compiler.NumbaCudaMlirInlineInlinables, desc)
                    )
                    modified_passes.append(
                        (
                            _mlir_compiler.PostInlineWholeFunctionPlanners,
                            "post-inline whole-function extension planners",
                        )
                    )
                    # An inlined device function's parameters are now locals of the caller, which
                    # the rewrite before inlining never saw. Fold their len()/ndim again so the
                    # dead branch pruning that follows inlining can drop a branch that does not
                    # type-check for the actual arguments (#109).
                    if not self.state.flags.no_rewrites:
                        modified_passes.append(
                            (
                                _mlir_compiler.RewriteSemanticConstants,
                                "rewrite semantic constants after inlining",
                            )
                        )
                else:
                    modified_passes.append((impl, desc))
            pm.passes.extend(modified_passes)

            typed_passes = dpb.define_typed_pipeline(self.state)

            def replace_type_inference_pass(implementation, description):
                if implementation is _mlir_compiler.NopythonTypeInference:
                    return (_mlir_compiler.MLIRTypeInference, "mlir frontend")
                else:
                    return (implementation, description)

            mlir_typed_passes = [
                replace_type_inference_pass(implementation, description)
                for implementation, description in typed_passes.passes
            ]

            pm.passes.extend(mlir_typed_passes)

            lowering_passes = self.define_mlir_lowering_pipeline(self.state)
            pm.passes.extend(lowering_passes.passes)

            pm.finalize()
            return [pm]

        def define_mlir_lowering_pipeline(self, state):
            pm = _mlir_compiler.PassManager("mlir_lowering")
            # Numba legalization
            pm.add_pass(
                _mlir_compiler.IRLegalization,
                "ensure IR is legal prior to lowering",
            )
            pm.add_pass(_mlir_compiler.AnnotateTypes, "annotate types")

            # Typed whole-function extensions see the final typed Numba IR,
            # including overload bodies inlined by InlineOverloads, and run at
            # the last possible point before Numba-to-MLIR lowering.
            pm.add_pass(
                _mlir_compiler.TypedWholeFunctionPlanners,
                "typed whole-function extension planners",
            )

            # Lowering to MLIR
            pm.add_pass(backend_pass, "Run MLIR backend")

            pm.finalize()
            return pm

        # Capture user targetoptions from the active stack into compiler metadata
        def __init__(
            self,
            typingctx,
            targetctx,
            library,
            args,
            return_type,
            flags,
            locals,
            call_conv=None,
            abi_info=None,
        ):
            # These are added to work with the vendored Numba/Numba-CUDA code.
            # They will eventually need implementing, as part of the
            # requirement to support them in line with Numba-CUDA, but for now
            # we accept these parameters if they are None so that callees can
            # correctly call it.
            if call_conv is not None:
                raise RuntimeError("MLIR compiler does not support call_conv")
            if abi_info is not None:
                raise RuntimeError("MLIRCompiler does not support abi_info")
            super().__init__(
                typingctx, targetctx, library, args, return_type, flags, locals
            )
            # Attach options early so all passes can see them via state.metadata
            self.state.metadata["targetoptions"] = targetoptions
            self.state.metadata["inlinee_transform"] = (
                _mlir_compiler.transform_inline_callee
            )
            if launch_config_tracker is not None:
                self.state.metadata[
                    _mlir_compiler._LAUNCH_CONFIG_TRACKER_METADATA_KEY
                ] = launch_config_tracker

    return MLIRCompiler


def compile_mlir(pyfunc, return_type, args, targetoptions: Dict[str, Any]):
    from numba_cuda_mlir.install_registry import register_lowering
    from numba_cuda_mlir.tools import resolve_gpu_target

    register_lowering()
    launch_config_tracker = targetoptions.pop(
        _mlir_compiler._LAUNCH_CONFIG_TRACKER_OPTION, None
    )
    gpu_target = resolve_gpu_target(targetoptions)
    targetoptions["chip"] = gpu_target["chip"]

    # Apply AST transforms at compile time with argtypes available
    # This allows consteval to access argument types and target options
    pyfunc, transformed_source = _mlir_compiler.apply_ast_transforms(
        pyfunc, targetoptions, args
    )

    typingctx = _mlir_compiler.mlir_target.typing_context
    targetctx = _mlir_compiler.mlir_target.target_context

    # Do not compile to native code
    flags = _mlir_compiler.CUDAFlags()
    flags.compute_capability = gpu_target["arch_specific_cc"]
    flags.no_compile = True
    flags.no_cpython_wrapper = True
    flags.no_cfunc_wrapper = True

    from numba_cuda_mlir.memory_management.config import is_nrt_enabled

    flags.nrt = is_nrt_enabled()

    flags.auto_parallel = _mlir_compiler.ParallelOptions(
        targetoptions.get("parallel", False)
    )
    flags.nvvm_options = {}
    is_lto = (
        targetoptions.get("lto", False)
        or targetoptions.get("_compile_output") == "ltoir"
    )
    if is_lto:
        flags.nvvm_options["gen-lto"] = None

    # Both debug and lineinfo turn on debug information in the compiled code,
    # but we keep them separate arguments in case we later want to overload
    # some other behavior on the debug flag. In particular, -opt=3 is not
    # supported with debug enabled, and enabling only lineinfo should not
    # affect the error model.
    flags.dbg_directives_only = targetoptions.get("lineinfo", False)
    flags.debuginfo = (
        targetoptions.get("debug", False) or flags.dbg_directives_only
    )

    if flags.debuginfo:
        try:
            inspect.getsource(pyfunc)
        except OSError:
            warnings.warn(
                _mlir_compiler.NumbaDebugInfoWarning(
                    f"Could not find source for function: {pyfunc}. "
                    "Debug line information may be inaccurate."
                )
            )

    # Debug kernels get the Python error model, which raises on numerical
    # errors such as division by zero; everything else gets the NumPy model,
    # which leaves the hardware result alone. Keyed on ``debug`` rather than
    # ``flags.debuginfo`` so that ``lineinfo`` stays free of error checks, per
    # the comment above.
    flags.error_model = (
        "python" if targetoptions.get("debug", False) else "numpy"
    )

    # Run compilation pipeline
    from numba_cuda_mlir.numba_cuda.core.target_extension import (
        target_override,
    )
    from numba_cuda_mlir.lowering_utilities import context as mlir_ctx
    from numba_cuda_mlir._mlir import ir as mlir_ir

    flags.lto = is_lto

    options_token = mlir_ctx.set_compilation_options(targetoptions)
    inlined_token = mlir_ctx._inlined_overloads.set({})
    try:
        with (
            target_override("numba_cuda_mlir"),
            mlir_ctx.get_context(),
            mlir_ir.Location.unknown(),
        ):
            cres = _mlir_compiler.compiler.compile_extra(
                typingctx=typingctx,
                targetctx=targetctx,
                func=pyfunc,
                args=args,
                return_type=return_type,
                flags=flags,
                locals={},
                pipeline_class=_mlir_compiler.get_compiler_class(
                    targetoptions, launch_config_tracker
                ),
            )
    finally:
        mlir_ctx._inlined_overloads.reset(inlined_token)
        mlir_ctx._compilation_options.reset(options_token)

    cres.metadata.pop(_mlir_compiler._LAUNCH_CONFIG_TRACKER_METADATA_KEY, None)
    cres.metadata["targetoptions"] = targetoptions
    cres.metadata.setdefault("gpu_target", gpu_target)
    cres.metadata["transformed_source"] = transformed_source

    return cres


def _lower_to_mlir(self):
    with _lu_context.get_context(), self.mlir_loc:
        self._mlir_module = _ml.ir.Module.create()
        self.setup_func_op()
        self.lower_function_body()
        self.lower_capi_thunks()
        needs_nrt = self._function_needs_nrt()
        if needs_nrt:
            self._emit_nrt_function_bodies()
        self._materialize_deferred_dbg_declare_attrs()
        assert self.metadata
        self.metadata["mlir_module"] = self.mlir_module
        self.metadata["_mlir_has_debug_info"] = self._di_subprogram is not None
        if self._mlir_gpu_module is not None:
            self.metadata["linker"] = self._create_resolved_linker()
        self.metadata["needs_nrt"] = needs_nrt
        self.metadata["nrt_inline"] = needs_nrt
        if self._setup_callbacks or self._teardown_callbacks:
            self.metadata["setup_callbacks"] = self._setup_callbacks
            self.metadata["teardown_callbacks"] = self._teardown_callbacks


_inlined_overloads = contextvars.ContextVar("inlined_overloads", default=None)

# InlineInlinables sets this while it partially types a caller.
inlinee_typer = contextvars.ContextVar("inlinee_typer", default=None)


class InlineeNeedsArgTypes(Exception):
    """Raised inside an inlinee's untyped run to ask the enclosing InlineInlinables
    to type the call and inline the callee again. Never reaches the user.
    """


def _inline_worker_init(
    self,
    typingctx=None,
    targetctx=None,
    locals=None,
    pipeline=None,
    flags=None,
    validator=_nb_icc.callee_ir_validator,
    typemap=None,
    calltypes=None,
    targetoptions=None,
    inlinee_transform=None,
):
    """
    Instantiate a new InlineWorker, all arguments are optional though some
    must be supplied together for certain use cases. The methods will refuse
    to run if the object isn't configured in the manner needed. Args are the
    same as those in a numba.core.Compiler.state, except the validator which
    is a function taking Numba IR and validating it for use when inlining
    (this is optional and really to just provide better error messages about
    things which the inliner cannot handle like yield in closure).
    inlinee_transform(function, targetoptions, argtypes) transforms each
    function before it is inlined.
    """

    def check(arg, name):
        if arg is None:
            raise TypeError("{} must not be None".format(name))

    from numba_cuda_mlir.numba_cuda.compiler import DefaultPassBuilder

    # check the stuff needed to run the more advanced compilation pipeline
    # is valid if any of it is provided
    compiler_args = (targetctx, locals, pipeline, flags)
    compiler_group = [x is not None for x in compiler_args]
    if any(compiler_group) and not all(compiler_group):
        check(targetctx, "targetctx")
        check(locals, "locals")
        check(pipeline, "pipeline")
        check(flags, "flags")
    elif all(compiler_group):
        check(typingctx, "typingctx")

    self._compiler_pipeline = DefaultPassBuilder.define_untyped_pipeline

    self.typingctx = typingctx
    self.targetctx = targetctx
    self.locals = locals
    self.pipeline = pipeline
    self.flags = flags
    self.validator = validator
    self.targetoptions = targetoptions
    self.inlinee_transform = inlinee_transform
    self.debug_print = _nb_icc._make_debug_print("InlineWorker")

    # check whether this inliner can also support typemap and calltypes
    # update and if what's provided is valid
    pair = (typemap, calltypes)
    pair_is_none = [x is None for x in pair]
    if any(pair_is_none) and not all(pair_is_none):
        msg = "typemap and calltypes must both be either None or have a value, got: %s, %s"
        raise TypeError(msg % pair)
    self._permit_update_type_and_call_maps = not all(pair_is_none)
    self.typemap = typemap
    self.calltypes = calltypes


# perf-inline-callee-ir-cache and inlined-callee-ast-transforms-pr merged.
def _inline_worker_inline_function(
    self, caller_ir, block, i, function, arg_typs=None
):
    """Inlines the function in the caller_ir at statement index i of block
    `block`. If `arg_typs` is given and the InlineWorker instance was
    initialized with a typemap and calltypes then they will be appropriately
    updated based on the arg_typs. It runs the untyped passes over `function`
    once per compilation and argument types, and reuses the resulting IR at
    later call sites.
    """
    callee_irs = self.pipeline.inline_callee_irs
    key = (function, arg_typs)
    if key not in callee_irs:
        callee_irs[key] = self.run_untyped_passes(function, arg_typs=arg_typs)
    freevars = function.__code__.co_freevars
    return self.inline_ir(
        caller_ir, block, i, callee_irs[key], freevars, arg_typs=arg_typs
    )


def _inline_worker_type_callee(self, function, arg_typs):
    """Return the callee's IR in SSA form and its type inference results for ``arg_typs``."""
    from numba_cuda_mlir.numba_cuda.core.typed_passes import (
        type_inference_stage,
    )

    callee_ir = self.run_untyped_passes(
        function, enable_ssa=True, arg_typs=arg_typs
    )
    typing = type_inference_stage(
        self.typingctx, self.targetctx, callee_ir, arg_typs, None
    )
    return callee_ir, typing


def _inline_worker_transform_inlinee(self, function, arg_typs=None):
    """Return ``function`` transformed by ``inlinee_transform``, or unchanged if there is none.

    Return None if the transform needs ``arg_typs`` and none were given.
    """
    if self.inlinee_transform is None:
        return function
    return self.inlinee_transform(function, self.targetoptions, arg_typs)


def _inline_worker_run_untyped_passes(
    self, func, enable_ssa=False, arg_typs=None
):
    """
    Run the compiler frontend's untyped passes over the given Python
    function, and return the function's canonical Numba IR.

    Disable SSA transformation by default, since the call site won't be in
    SSA form and self.inline_ir depends on this being the case.

    Without ``arg_typs``, every argument is typed as pyobject.
    """
    from numba_cuda_mlir.numba_cuda.core.compiler import (
        StateDict,
        _CompileStatus,
    )
    from numba_cuda_mlir.numba_cuda.core.untyped_passes import ExtractByteCode
    from numba_cuda_mlir.numba_cuda.core import bytecode

    state = StateDict()
    state.func_ir = None
    state.typingctx = self.typingctx
    state.targetctx = self.targetctx
    state.locals = self.locals
    state.pipeline = self.pipeline
    state.flags = self.flags
    state.flags.enable_ssa = enable_ssa

    state.func_id = bytecode.FunctionIdentity.from_function(func)

    state.typemap = None
    state.calltypes = None
    state.type_annotation = None
    state.status = _CompileStatus(False)
    state.return_type = None
    state.metadata = {
        "targetoptions": self.targetoptions,
        "inlinee_transform": self.inlinee_transform,
    }

    ExtractByteCode().run_pass(state)
    if arg_typs is not None:
        state.args = tuple(arg_typs)
    else:
        # This is a lie, just need *some* args for the case where an obj mode
        # with lift is needed
        state.args = len(state.bc.func_id.pysig.parameters) * (types.pyobject,)

    pm = self._compiler_pipeline(state)

    pm.finalize()
    pm.run(state)
    return state.func_ir


def _inline_info_of(template, args):
    """Return the typed IR of the overload at ``args`` that this compile built for inlining."""
    from numba_cuda_mlir.lowering_utilities.context import _inlined_overloads

    inlined = _inlined_overloads.get()
    if inlined is None:
        return template._inline_overloads[args]["iinfo"]
    return inlined[template._overload_func, args]


def _inline_overloads_run_inliner(
    self,
    state,
    inline_type,
    sig,
    template,
    arg_typs,
    expr,
    i,
    impl,
    block,
    work_list,
    is_method,
    inline_worker,
):
    do_inline = True
    if not inline_type.is_always_inline:
        from numba_cuda_mlir.numba_cuda.typing.templates import _inline_info

        caller_inline_info = _inline_info(
            state.func_ir, state.typemap, state.calltypes, sig
        )

        # must be a cost-model function, run the function
        iinfo = _nb_typed_passes._inline_info_of(template, arg_typs)
        if inline_type.has_cost_model:
            do_inline = inline_type.value(expr, caller_inline_info, iinfo)
        else:
            assert "unreachable"

    if do_inline:
        if is_method:
            if not self._add_method_self_arg(state, expr):
                return False
        arg_typs = template._inline_overloads[arg_typs]["folded_args"]
        iinfo = _nb_typed_passes._inline_info_of(template, arg_typs)
        freevars = iinfo.func_ir.func_id.func.__code__.co_freevars
        _, _, _, new_blocks = inline_worker.inline_ir(
            state.func_ir,
            block,
            i,
            iinfo.func_ir,
            freevars,
            arg_typs=arg_typs,
        )
        if work_list is not None:
            for blk in new_blocks:
                work_list.append(blk)
        return True
    else:
        return False


def _inline_inlinables_run_pass(self, state):
    """Run inlining of inlinables"""
    if self._DEBUG:
        print("before inline".center(80, "-"))
        print(state.func_ir.dump())
        print("".center(80, "-"))

    inline_worker = _nb_untyped_passes.inline_closurecall.InlineWorker(
        state.typingctx,
        state.targetctx,
        state.locals,
        state.pipeline,
        state.flags,
        validator=_nb_untyped_passes.inline_closurecall.callee_ir_validator,
        targetoptions=state.metadata["targetoptions"],
        inlinee_transform=state.metadata["inlinee_transform"],
    )

    modified = False
    # use a work list, look for call sites via `ir.Expr.op == call` and
    # then pass these to `self._do_work` to make decisions about inlining.
    work_list = list(state.func_ir.blocks.items())
    while work_list:
        label, block = work_list.pop()
        for i, instr in enumerate(block.body):
            if isinstance(instr, _nb_untyped_passes.ir.Assign):
                expr = instr.value
                if (
                    isinstance(expr, _nb_untyped_passes.ir.Expr)
                    and expr.op == "call"
                ):
                    if _nb_untyped_passes.guard(
                        self._do_work,
                        state,
                        work_list,
                        block,
                        i,
                        expr,
                        inline_worker,
                    ):
                        modified = True
                        break  # because block structure changed

    # reset type inference now we are done with the partial results
    state.typemap = None
    state.calltypes = None

    if modified:
        # clean up unconditional branches that appear due to inlined
        # functions introducing blocks
        cfg = _nb_untyped_passes.compute_cfg_from_blocks(state.func_ir.blocks)
        for dead in cfg.dead_nodes():
            del state.func_ir.blocks[dead]
        post_proc = _nb_untyped_passes.postproc.PostProcessor(state.func_ir)
        post_proc.run()
        state.func_ir.blocks = _nb_untyped_passes.simplify_CFG(
            state.func_ir.blocks
        )

    if self._DEBUG:
        print("after inline".center(80, "-"))
        print(state.func_ir.dump())
        print("".center(80, "-"))
    return True


def _inline_inlinables_callee(self, func_ir, expr):
    """Return a call expression's callee, or False if it has no definition or is a closure."""
    # try and get a definition for the call, this isn't always possible as
    # it might be a eval(str)/part generated awaiting update etc. (parfors)
    try:
        to_inline = func_ir.get_definition(expr.func)
    except Exception:
        if self._DEBUG:
            print("Cannot find definition for %s" % expr.func)
        return False
    # do not handle closure inlining here, another pass deals with that.
    if getattr(to_inline, "op", False) == "make_function":
        return False

    # see if the definition is a "getattr", in which case walk the IR to
    # try and find the python function via the module from which it's
    # imported, this should all be encoded in the IR.
    if getattr(to_inline, "op", False) == "getattr":
        return _nb_untyped_passes.resolve_func_from_module(func_ir, to_inline)
    # This is likely a freevar or global
    #
    # NOTE: getattr 'value' on a call may fail if it's an ir.Expr as
    # getattr is overloaded to look in _kws.
    try:
        return getattr(to_inline, "value", False)
    except Exception:
        raise _nb_untyped_passes.GuardException


def _inline_inlinables_do_work(
    self, state, work_list, block, i, expr, inline_worker
):
    val = self._inlinee(state.func_ir, expr)
    if val is None:
        return False
    new_blocks = self._inline(state, block, i, expr, val, inline_worker)
    for blk in new_blocks:
        work_list.append(blk)
    return True


def _inline_inlinables_inlinee(self, func_ir, expr):
    """Return the dispatcher that this pass inlines at a call, or None."""
    from numba_cuda_mlir.numba_cuda.compiler import run_frontend
    from numba_cuda_mlir.numba_cuda.core.options import InlineOptions

    val = self._callee(func_ir, expr)

    # if something was found...
    if val:
        # check it's dispatcher-like, the targetoptions attr holds the
        # kwargs supplied in the jit decorator and is where 'inline' will
        # be if it is present.
        topt = getattr(val, "targetoptions", False)
        if topt:
            inline_type = topt.get("inline", None)
            # has 'inline' been specified?
            if inline_type is not None:
                inline_opt = InlineOptions(inline_type)
                # Could this be inlinable?
                if not inline_opt.is_never_inline:
                    # yes, it could be inlinable
                    do_inline = True
                    pyfunc = val.py_func
                    # Has it got an associated cost model?
                    if inline_opt.has_cost_model:
                        # yes, it has a cost model, use it to determine
                        # whether to do the inline
                        py_func_ir = run_frontend(pyfunc)
                        do_inline = inline_type(expr, func_ir, py_func_ir)
                    if do_inline:
                        return val
    return None


def _inline_inlinables_inline(
    self, state, block, i, expr, dispatcher, inline_worker
):
    """Inline a call, and type the call first if the callee needs its argument types."""
    function = inline_worker.transform_inlinee(dispatcher.py_func)
    # None, or InlineeNeedsArgTypes from a nested callee, means the callee needs argument types.
    if function is not None:
        try:
            return inline_worker.inline_function(
                state.func_ir, block, i, function
            )[3]
        except _nb_untyped_passes.inline_closurecall.InlineeNeedsArgTypes:
            pass
    if any(isinstance(argtype, types.PyObject) for argtype in state.args):
        # Pyobject arguments mark an enclosing inlinee's untyped run, so the caller types it.
        raise _nb_untyped_passes.inline_closurecall.InlineeNeedsArgTypes(
            dispatcher.py_func.__name__
        )
    argtypes = self._call_argtypes(state, expr, dispatcher, inline_worker)
    function = inline_worker.transform_inlinee(dispatcher.py_func, argtypes)
    _, _, _, new_blocks = inline_worker.inline_function(
        state.func_ir, block, i, function, arg_typs=argtypes
    )
    return new_blocks


def _inline_inlinables_call_argtypes(
    self, state, expr, dispatcher, inline_worker
):
    """Return the callee's argument types at this call, from a partial typing of the caller."""
    from numba_cuda_mlir.numba_cuda.core.typed_passes import (
        PartialTypeInference,
    )

    # Type the caller once per run of this pass.
    if state.typemap is None:
        calls = (
            call
            for block in state.func_ir.blocks.values()
            for call in block.find_exprs("call")
        )
        callees = {
            _nb_untyped_passes.guard(self._inlinee, state.func_ir, call)
            for call in calls
        } - {None}
        typer = _nb_untyped_passes._InlineeTyper(callees, inline_worker)
        token = _nb_untyped_passes.inline_closurecall.inlinee_typer.set(typer)
        try:
            PartialTypeInference().run_pass(state)
        finally:
            _nb_untyped_passes.inline_closurecall.inlinee_typer.reset(token)
    typemap = state.typemap

    argtypes = [typemap.get(var.name, types.unknown) for var in expr.args]
    kwtypes = {
        name: typemap.get(var.name, types.unknown) for name, var in expr.kws
    }
    if types.unknown in argtypes or types.unknown in kwtypes.values():
        if state.typing_errors:
            raise state.typing_errors[0]
        raise _nb_untyped_passes.errors.TypingError(
            f"Cannot determine the argument types of the call to {dispatcher.py_func.__name__}",
            loc=expr.loc,
        )
    try:
        _, folded = dispatcher._compiler.fold_argument_types(argtypes, kwtypes)
    except _nb_untyped_passes.errors.ArgumentBindingError as e:
        # fold_argument_types has no location, so raise its error at the call.
        raise _nb_untyped_passes.errors.ArgumentBindingError(
            e.msg, loc=expr.loc
        )
    return tuple(folded)


class _InlineeTyper:
    """Type calls to the callees that InlineInlinables inlines, from their transformed IR."""

    def __init__(self, callees, inline_worker):
        self.callees = callees
        self.inline_worker = inline_worker
        self.signatures = {}

    def signature(self, dispatcher, argtypes):
        """Return the call's signature typed from the callee's IR, or None for a callee this pass
        doesn't inline.
        """
        from numba_cuda_mlir.numba_cuda.typing.templates import Signature

        if dispatcher not in self.callees:
            return None
        if (dispatcher, argtypes) not in self.signatures:
            function = self.inline_worker.transform_inlinee(
                dispatcher.py_func, argtypes
            )
            _, results = self.inline_worker.type_callee(function, argtypes)
            self.signatures[dispatcher, argtypes] = Signature(
                results.return_type, argtypes, None
            )
        return self.signatures[dispatcher, argtypes]


def _numba_cuda_mlir_inline_inlinables_inlinee(self, func_ir, expr):
    """Return the inlinee, unless it's self-recursive."""
    val = super(
        _numbair_transforms.NumbaCudaMlirInlineInlinables, self
    )._inlinee(func_ir, expr)
    if val is not None and self._is_self_recursive(val.py_func):
        return None
    return val


def _dispatcher_get_call_template(self, args, kws):
    """Resolve return type when this dispatcher is called from another
    jit function. Always compile as a device function so we don't
    emit kernel metadata for callees."""
    pysig, args = self._compiler.fold_argument_types(args, kws)
    kws = {}
    typer = _descriptor.inlinee_typer.get()
    try:
        signature = (
            None if typer is None else typer.signature(self, tuple(args))
        )
    except _descriptor.errors.ForceLiteralArg as e:

        def folded(args, kws):
            return self._compiler.fold_argument_types(args, kws)[1]

        raise e.bind_fold_arguments(folded)
    if signature is not None:
        signatures = [signature]
    else:
        if self._can_compile:
            self._compile_as_device_callee(tuple(args))
        signatures = self.nopython_signatures
    func_name = self.py_func.__name__
    name = "CallTemplate({0})".format(func_name)
    call_template = _descriptor.typing.make_concrete_template(
        name, key=func_name, signatures=signatures
    )
    return call_template, pysig, args, kws


def _overload_template_generic(self, args, kws):
    """
    Type the overloaded function by compiling the appropriate
    implementation for the given args.
    """
    from numba_cuda_mlir.numba_cuda.core.typed_passes import PreLowerStripPhis

    disp, new_args = self._get_impl(args, kws)
    if disp is None:
        return
    # Compile and type it for the given types
    disp_type = types.Dispatcher(disp)
    # Store the compiled overload for use in the lowering phase if there's
    # no inlining required (else functions are being compiled which will
    # never be used as they are inlined)
    if not self._inline.is_never_inline:
        # need to run the compiler front end up to type inference to compute
        # a signature
        from numba_cuda_mlir.numba_cuda.flags import Flags
        from numba_cuda_mlir.numba_cuda.core.inline_closurecall import (
            InlineWorker,
        )
        from numba_cuda_mlir.lowering_utilities import context as mlir_context

        fcomp = disp._compiler
        flags = Flags()

        # Updating these causes problems?!
        # fcomp.targetdescr.options.parse_as_flags(flags,
        #                                         fcomp.targetoptions)
        # flags = fcomp._customize_flags(flags)

        # spoof a compiler pipline like the one that will be in use
        tyctx = fcomp.targetdescr.typing_context
        tgctx = fcomp.targetdescr.target_context
        targetoptions = mlir_context.get_compilation_options()

        compiler_inst = fcomp.pipeline_class(
            tyctx,
            tgctx,
            None,
            None,
            None,
            flags,
            None,
        )
        inlinee_transform = compiler_inst.state.metadata["inlinee_transform"]
        inline_worker = InlineWorker(
            tyctx,
            tgctx,
            fcomp.locals,
            compiler_inst,
            flags,
            None,
            targetoptions=targetoptions,
            inlinee_transform=inlinee_transform,
        )

        # If the inlinee contains something to trigger literal arg dispatch
        # then the pipeline call will unconditionally fail due to a raised
        # ForceLiteralArg exception. Therefore `resolve` is run first, as
        # type resolution must occur at some point, this will hit any
        # `literally` calls and because it's going via the dispatcher will
        # handle them correctly i.e. ForceLiteralArg propagates. This having
        # the desired effect of ensuring the pipeline call is only made in
        # situations that will succeed. For context see #5887.
        resolve = disp_type.dispatcher.get_call_template
        template, pysig, folded_args, kws = resolve(new_args, kws)
        function = inline_worker.transform_inlinee(
            disp_type.dispatcher.py_func, folded_args
        )
        ir, (typemap, return_type, calltypes, _) = inline_worker.type_callee(
            function, folded_args
        )
        ir = PreLowerStripPhis()._strip_phi_nodes(ir)
        ir._definitions = (
            _nb_templates.numba_cuda.core.ir_utils.build_definitions(ir.blocks)
        )

        sig = _nb_templates.Signature(return_type, folded_args, None)
        # this stores a load of info for the cost model function if supplied
        # it by default is None
        self._inline_overloads[sig.args] = {"folded_args": folded_args}
        # this stores the compiled overloads, if there's no compiled
        # overload available i.e. function is always inlined, the key still
        # needs to exist for type resolution

        # NOTE: If lowering is failing on a `_EmptyImplementationEntry`,
        #       the inliner has failed to inline this entry correctly.
        impl_init = _nb_templates._EmptyImplementationEntry("always inlined")
        self._compiled_overloads[sig.args] = impl_init
        if not self._inline.is_always_inline:
            # this branch is here because a user has supplied a function to
            # determine whether to inline or not. As a result both compiled
            # function and inliner info needed, delaying the computation of
            # this leads to an internal state mess at present. TODO: Fix!
            sig = disp_type.get_call_type(self.context, new_args, kws)
            self._compiled_overloads[sig.args] = disp_type.get_overload(sig)
            # store the inliner information, it's used later in the cost
            # model function call
        iinfo = _nb_templates._inline_info(ir, typemap, calltypes, sig)
        self._inline_overloads[sig.args] = {
            "folded_args": folded_args,
            "iinfo": iinfo,
        }
        # Store a copy of the kernel's info, as a device function compiled during
        # typing can overwrite it.
        inlined = mlir_context._inlined_overloads.get()
        if inlined is not None:
            inlined[self._overload_func, sig.args] = iinfo
    else:
        sig = disp_type.get_call_type(self.context, new_args, kws)
        if sig is None:  # can't resolve for this target
            return None
        self._compiled_overloads[sig.args] = disp_type.get_overload(sig)
    # Keyed on sig.args, which the return type does not take part in, so
    # the registrations above stay addressable by the same key.
    return_type = _nb_templates.strip_star_args(sig.return_type)
    return (
        sig
        if return_type == sig.return_type
        else sig.replace(return_type=return_type)
    )


def apply_inlined_callee_ast_transforms() -> None:
    """Transform inlined callees and overloads under the calling kernel's
    options and, when a consteval reads a parameter, the call's argument
    types."""
    _cuda_experimental.consteval.__doc__ = """
    Evaluate an expression at compile time, or mark a block for compile-time
    execution.

    Usage as expression (returns the compile-time value)::

        x = consteval(GLOBAL_CONST * 2)

    Usage in a loop (unrolls each compile-time iteration)::

        for i in consteval(range(10)):
            array[i] = i

    Usage as context manager (executes block at compile time)::

        with consteval():
            config = load_config()
            N = config["block_size"]

    A parameter's name evaluates to the parameter's type, because its value
    isn't known at compile time.
    """
    _ast_consteval.get_function_ast = _ast_common.get_function_ast
    _ast_consteval.ConstevalTransformer._is_consteval_call = (
        _consteval_is_consteval_call
    )
    _ast_consteval.reads_parameters = reads_parameters

    _ast_transforms.reads_parameters = reads_parameters
    _ast_transforms.transform_inline_callee = transform_inline_callee
    if "transform_inline_callee" not in _ast_transforms.__all__:
        _ast_transforms.__all__.insert(1, "transform_inline_callee")

    _ast_common.recompile_function = recompile_function
    _ast_transforms.recompile_function = recompile_function

    _lu_context._inlined_overloads = _inlined_overloads

    _mlir_compiler.transform_inline_callee = transform_inline_callee
    _mlir_compiler.get_compiler_class = get_compiler_class
    _mlir_compiler.compile_mlir = compile_mlir

    _ml.MLIRLower.lower_to_mlir = _lower_to_mlir

    _nb_icc.inlinee_typer = inlinee_typer
    _nb_icc.InlineeNeedsArgTypes = InlineeNeedsArgTypes
    worker = _nb_icc.InlineWorker
    worker.__init__ = _inline_worker_init
    worker.inline_function = _inline_worker_inline_function
    worker.type_callee = _inline_worker_type_callee
    worker.transform_inlinee = _inline_worker_transform_inlinee
    worker.run_untyped_passes = _inline_worker_run_untyped_passes

    _nb_typed_passes._inline_info_of = _inline_info_of
    _nb_typed_passes.InlineOverloads._run_inliner = (
        _inline_overloads_run_inliner
    )

    passes = _nb_untyped_passes.InlineInlinables
    passes.run_pass = _inline_inlinables_run_pass
    passes._callee = _inline_inlinables_callee
    passes._do_work = _inline_inlinables_do_work
    passes._inlinee = _inline_inlinables_inlinee
    passes._inline = _inline_inlinables_inline
    passes._call_argtypes = _inline_inlinables_call_argtypes
    _nb_untyped_passes._InlineeTyper = _InlineeTyper

    mlir_passes = _numbair_transforms.NumbaCudaMlirInlineInlinables
    del mlir_passes._do_work
    mlir_passes._inlinee = _numba_cuda_mlir_inline_inlinables_inlinee

    _descriptor.inlinee_typer = inlinee_typer
    _descriptor.MLIRDispatcher.get_call_template = (
        _dispatcher_get_call_template
    )
    _nb_templates._OverloadFunctionTemplate.generic = (
        _overload_template_generic
    )


apply_inlined_callee_ast_transforms()


# ------------------------------------------------------------------ #
# transformed-callee-cache                                           #
# ------------------------------------------------------------------ #


# We keep a pending upstream pull request in this section. We built it
# on the callee IR cache of numba-cuda-mlir 197 and the inlinee
# transforms of numba-cuda-mlir 292, so we open it upstream as a
# follow-up once either of those merges.


def _cached_transform_inlinee(self, function, arg_typs=None):
    """Transform an inlinee once per compilation, options and argument types.

    Without a configured transform, return ``function`` unchanged.
    Otherwise run the transform once for each key, store its result in
    the compilation's callee cache, and return the stored result. Return
    the same function object for every call site of an inlinee,
    because we key the callee IR cache in ``inline_function`` on the
    function object.
    """
    if self.inlinee_transform is None:
        return function
    cache = self.pipeline.inline_callee_irs
    key = ("transform", function, id(self.targetoptions), arg_typs)
    if key not in cache:
        cache[key] = self.inlinee_transform(
            function, self.targetoptions, arg_typs
        )
    return cache[key]


def apply_transformed_callee_cache() -> None:
    """Cache each transformed inlinee in the pipeline's callee cache."""
    _nb_icc.InlineWorker.transform_inlinee = _cached_transform_inlinee


apply_transformed_callee_cache()


# ------------------------------------------------------------------ #
# float-rounding-parity-pr                                           #
# ------------------------------------------------------------------ #


# Exponent types that convert safely to int32
POW_INT32_EXPONENTS = (
    types.int8,
    types.int16,
    types.int32,
    types.uint8,
    types.uint16,
)


def _pow_result_type(base, exponent):
    if (
        isinstance(base, types.Float)
        and exponent in _tmath.POW_INT32_EXPONENTS
    ):
        return base
    return _tmath._binary_real_result_type(base, exponent)


def apply_float_rounding_parity_typing() -> None:
    """Type math functions with the pull request's return types."""
    _tmath.POW_INT32_EXPONENTS = POW_INT32_EXPONENTS
    _tmath._pow_result_type = _pow_result_type
    del _tmath._float_to_integer_return_type

    # Build the changed math templates against a scratch registry and
    # move their typing onto the registered templates, because the
    # typing context rejects a second registration of each math function.
    registry = _tmath.registry
    math_functions = _tmath._math_functions
    _tmath.registry = _tmath.Registry()
    _tmath._math_functions = {}
    try:
        # Functions that return their argument's type (matching numba-cuda)
        for func in [math.ceil, math.floor, math.trunc]:
            _tmath._make_unary_math_template(func, lambda arg_type: arg_type)

        _tmath._make_binary_math_template(math.pow, _pow_result_type)
        rebuilt = _tmath._math_functions
    finally:
        _tmath.registry = registry
        _tmath._math_functions = math_functions
    for name, template in rebuilt.items():
        math_functions[name].generic = template.generic


apply_float_rounding_parity_typing()


def _get_range_object(
    builder,
    args: list[_lbuiltins.ir.Value],
    int_type: _lbuiltins.ir.Type,
) -> tuple[_lbuiltins.ir.Value, _lbuiltins.ir.Value, _lbuiltins.ir.Value]:
    match args:
        case [stop]:
            stop_type = builder.get_mlir_type(stop)
            return (
                _lbuiltins.int_of(0, ty=int_type),
                _lbuiltins.int_of(
                    builder.load_var(stop), ty=stop_type, signed=True
                ),
                _lbuiltins.int_of(1, ty=int_type),
            )
        case [start, stop]:
            start_type = builder.get_mlir_type(start)
            stop_type = builder.get_mlir_type(stop)
            return (
                _lbuiltins.int_of(
                    builder.load_var(start), ty=start_type, signed=True
                ),
                _lbuiltins.int_of(
                    builder.load_var(stop), ty=stop_type, signed=True
                ),
                _lbuiltins.int_of(1, ty=int_type),
            )
        case [start, stop, step]:
            return (
                _lbuiltins.int_of(
                    builder.load_var(start),
                    ty=builder.get_mlir_type(start),
                    signed=True,
                ),
                _lbuiltins.int_of(
                    builder.load_var(stop),
                    ty=builder.get_mlir_type(stop),
                    signed=True,
                ),
                _lbuiltins.int_of(
                    builder.load_var(step),
                    ty=builder.get_mlir_type(step),
                    signed=True,
                ),
            )
        case _:
            raise ValueError(f"Invalid arguments for range: {args}")


@_lbuiltins.lower(range, _lbuiltins.types.Number)
@_lbuiltins.lower(range, _lbuiltins.types.Number, _lbuiltins.types.Number)
@_lbuiltins.lower(
    range,
    _lbuiltins.types.Number,
    _lbuiltins.types.Number,
    _lbuiltins.types.Number,
)
def lower_range(builder: _lbuiltins.MLIRLower, target, args, kwargs):
    dtype = builder.get_numba_type(target.name).dtype
    element_type = builder.get_mlir_type(dtype)
    start, stop, step = _lbuiltins._get_range_object(
        builder, args, element_type
    )
    source_types = [builder.get_numba_type(arg.name) for arg in args]
    if len(args) == 1:
        source_types = [dtype, source_types[0], dtype]
    elif len(args) == 2:
        source_types.append(dtype)
    start, stop, step = (
        _lbuiltins.convert(
            value,
            element_type,
            signed=_lbuiltins.get_conversion_signedness(source_type, dtype),
        )
        for value, source_type in zip(
            (start, stop, step), source_types, strict=True
        )
    )
    with builder.checked_range_step_context(step):
        ro = _lbuiltins.RangeObject(
            builder, start, stop, step, signed=dtype.signed
        )
        builder.store_var(target, ro)


@_lmath.lower(math.pow, types.Number, types.Number)
def math_pow_cg(mlir_lower, target, args, kwargs):
    """math.pow(x, y) - x raised to power y"""
    assert not kwargs, "math_pow does not accept any keyword arguments"
    assert len(args) == 2, "math_pow expects 2 arguments"
    base_type = mlir_lower.get_numba_type(args[0].name)
    if isinstance(base_type, types.Float) and (
        mlir_lower.get_numba_type(args[1].name) in _lmath.POW_INT32_EXPONENTS
    ):
        x = mlir_lower.load_var(args[0])
        y = _lmath._load_and_convert_operand(
            mlir_lower, args[1], types.int32, _lmath.T.i32()
        )
        mlir_lower.store_var(target, _lmath.math_dialect.fpowi(x, y))
        return
    x = _lmath._load_as_float(mlir_lower, args[0])
    y = _lmath._load_as_float(mlir_lower, args[1])
    unified_type = _lmath.lowering_utilities.numpy_implicit_type_promotion(
        x.type, y.type
    )
    x = _lmath.convert(x, unified_type)
    y = _lmath.convert(y, unified_type)
    result = _lmath.math_dialect.powf(x, y)
    mlir_lower.store_var(target, result)


def apply_float_rounding_parity_lowering() -> None:
    """Install the lowering helpers that the registered lowerings call."""
    _lbuiltins._get_range_object = _get_range_object
    _lbuiltins.lower_range = lower_range
    _lmath.POW_INT32_EXPONENTS = POW_INT32_EXPONENTS
    _lmath.math_pow_cg = math_pow_cg


apply_float_rounding_parity_lowering()


# ------------------------------------------------------------------ #
# range-count-up                                                     #
# ------------------------------------------------------------------ #


def _range_object_get_iterator(self, lower):
    iterator = _lu.RangeObject.from_value(self._value, signed=self._signed)
    with lower.alloca_insertion_point():
        iterator._index_memref = _lu.memref.alloca(
            _lu.T.memref(1, _lu.T.i64()), [], []
        )
        iterator._iter_memref = _lu.memref.alloca(
            _lu.T.memref(1, self._value.type.body[0]), [], []
        )
    _lu.memref.store(
        _lu.int_of(0, ty=_lu.T.i64()),
        iterator._index_memref,
        [_lu.index_of(0)],
    )
    _lu.memref.store(self.start, iterator._iter_memref, [_lu.index_of(0)])
    return iterator


def _range_object_count(self) -> _lu.ir.Value:
    return _lu.llvm.extractvalue(_lu.T.i64(), self._value, [3])


def _range_object_index(self) -> _lu.ir.Value:
    return _lu.memref.load(self._index_memref, [_lu.index_of(0)])


def _range_object_next(self) -> "_lu.IterResult":
    """
    Compute (value, is_valid) and update internal state.
    """
    one = _lu.int_of(1, _lu.T.i64())

    current_index = self.index
    count = self.count
    is_valid = _lu.arith.cmpi(
        predicate=_lu.arith.CmpIPredicate.ult, lhs=current_index, rhs=count
    )
    current_value = self.iter

    # Compute updated state (predicated without control flow)
    next_index = _lu.arith.addi(lhs=current_index, rhs=one)
    next_value = _lu.arith.addi(lhs=current_value, rhs=self.step)
    updated_index = _lu.arith.select(
        condition=is_valid, true_value=next_index, false_value=current_index
    )
    updated_iter = _lu.arith.select(
        condition=is_valid, true_value=next_value, false_value=current_value
    )

    # Store updates
    _lu.memref.store(updated_index, self._index_memref, [_lu.index_of(0)])
    _lu.memref.store(updated_iter, self._iter_memref, [_lu.index_of(0)])

    return _lu.IterResult(current_value, is_valid)


def apply_range_count_up() -> None:
    """Count range iterators up from zero to the range's trip count."""
    range_object = _lu.RangeObject
    range_object.get_iterator = _range_object_get_iterator
    range_object.count = property(_range_object_count)
    range_object.index = property(_range_object_index)
    range_object.next = _range_object_next


apply_range_count_up()


# ------------------------------------------------------------------ #
# typing-exception-frame-cycles                                      #
# ------------------------------------------------------------------ #


def resolve_value_type(self, val):
    """
    Return the numba type of a Python value that is being used
    as a runtime constant.
    ValueError is raised for unsupported types.
    """
    try:
        ty = _nb_context.typeof(val, _nb_context.Purpose.constant)
    except ValueError as e:
        # Make sure the exception doesn't hold a reference to the user
        # value.
        typeof_exc = _nb_utils.erase_traceback(e)
    else:
        return ty

    if isinstance(val, types.ExternalFunction):
        return val

    # Try to look up target specific typing information
    ty = self._get_global_type(val)
    if ty is not None:
        return ty

    try:
        raise typeof_exc
    finally:
        # Delete the exception so that Python can free this frame at once.
        del typeof_exc


def get_call_type(self, context, args, kws):
    prefer_lit = [True, False]  # old behavior preferring literal
    prefer_not = [False, True]  # new behavior preferring non-literal
    failures = _nb_functions._ResolutionFailures(
        context, self, args, kws, depth=self._depth
    )

    order = _nb_utils.order_by_target_specificity(
        self.templates, fnkey=self.key[0]
    )

    self._depth += 1

    for temp_cls in order:
        temp = temp_cls(context)
        # The template can override the default and prefer literal args
        choice = prefer_lit if temp.prefer_literal else prefer_not
        for uselit in choice:
            try:
                if uselit:
                    sig = temp.apply(args, kws)
                else:
                    nolitargs = tuple(
                        [_nb_functions._unlit_non_poison(a) for a in args]
                    )
                    nolitkws = {
                        k: _nb_functions._unlit_non_poison(v)
                        for k, v in kws.items()
                    }
                    sig = temp.apply(nolitargs, nolitkws)
            except Exception as e:  # noqa: PERF203
                if not isinstance(e, _nb_errors.NumbaError):
                    raise e
                sig = None
                failures.add_error(temp, False, e, uselit)
            else:
                if sig is not None:
                    self._impl_keys[sig.args] = temp.get_impl_key(sig)
                    self._depth -= 1
                    # Delete the failures so that Python can free this frame at once.
                    del failures
                    return sig
                else:
                    registered_sigs = getattr(temp, "cases", None)
                    if registered_sigs is not None:
                        msg = "No match for registered cases:\n%s"
                        msg = msg % "\n".join(
                            " * {}".format(x) for x in registered_sigs
                        )
                    else:
                        msg = "No match."
                    failures.add_error(temp, True, msg, uselit)

    failures.raise_error()


def apply_typing_exception_frame_cycles() -> None:
    """Install the typing methods that delete their caught exceptions."""
    _nb_context.BaseContext.resolve_value_type = resolve_value_type
    _nb_functions.BaseFunction.get_call_type = get_call_type


apply_typing_exception_frame_cycles()


# ------------------------------------------------------------------ #
# Typed-IR block scheduler                                           #
# ------------------------------------------------------------------ #


def register_typed_block_scheduler() -> None:
    """Register cubie's typed-IR block scheduler with the backend.

    Skip registration when ``CUBIE_BLOCK_SCHEDULE`` is ``"source"``.

    Notes
    -----
    Cubie folds the active policy into the kernel-cache fingerprint.
    """
    from cubie._env import (
        block_schedule_default,
        set_active_block_schedule,
    )
    from cubie.backend._block_schedule_policies import (
        BLOCK_SCHEDULE_POLICIES,
    )

    policy = block_schedule_default()
    if policy == "source":
        return
    if policy not in BLOCK_SCHEDULE_POLICIES:
        raise ValueError(
            f"CUBIE_BLOCK_SCHEDULE={policy!r} is not recognised; "
            f"valid values: {sorted(BLOCK_SCHEDULE_POLICIES)}"
        )
    from cubie.backend._typed_block_scheduler import (
        TypedBlockScheduler,
    )

    TypedBlockScheduler.policy = policy
    register_typed_planner(TypedBlockScheduler)
    set_active_block_schedule(policy)


register_typed_block_scheduler()
