"""Check API reference coverage of public ``__all__`` exports.

Run this script from the repository root to verify two invariants
without importing ``cubie`` or requiring a GPU or Qt display server:

1. Every public symbol listed in ``__all__`` across non-vendored,
   public modules under ``src/cubie`` is documented on an ``.rst``
   page under ``docs/source/API_reference/``.
2. Every Python module or attribute targeted by a directive under
   ``docs/source/API_reference/`` resolves to a real module or
   attribute in ``src/cubie``.

Usage
-----
``python docs/check_api_exports.py``
    Check ``src`` against ``docs/source/API_reference`` and exit
    nonzero when any export is undocumented or any target is broken.
"""

import argparse
import ast
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

DIRECTIVE_RE = re.compile(r"^(\s*)\.\.\s+([\w:-]+)::(.*)$")
OPTION_RE = re.compile(r"^\s*:([\w-]+):(.*)$")
COMMENT_RE = re.compile(r"^(\s*)\.\.(?:\s+.*|\s*)$")

MODULE_CONTEXT_DIRECTIVES = frozenset({
    "currentmodule",
    "py:currentmodule",
    "module",
    "py:module",
})
CLASS_SCOPE_DIRECTIVES = frozenset({
    "autoclass",
    "autoexception",
    "py:class",
    "py:exception",
})
OBJECT_DIRECTIVES = frozenset({
    "autoclass",
    "autofunction",
    "autoexception",
    "autodata",
    "autoattribute",
    "automethod",
    "autoproperty",
    "autodecorator",
    "py:class",
    "py:function",
    "py:exception",
    "py:data",
    "py:attribute",
    "py:method",
    "py:property",
    "py:decorator",
})
VERBATIM_DIRECTIVES = frozenset({
    "code",
    "code-block",
    "literalinclude",
    "math",
    "parsed-literal",
    "raw",
    "sourcecode",
})


class _AllEvaluationError(Exception):
    """Raise when static AST evaluation of ``__all__`` fails."""


@dataclass
class ModuleInfo:
    """Store AST metadata extracted from one Python source file.

    Parameters
    ----------
    name
        Dotted module name relative to ``src``.
    path
        Filesystem path to the source file.
    is_package
        Whether the file is an ``__init__.py`` package module.
    local_defs
        Names bound at module scope by definitions or assignments.
    class_nodes
        Mapping from class names defined in the module to AST nodes.
    local_string_lists
        Mapping from module-level constant names to string lists.
    imports
        Mapping from local alias to ``(module_name, attr_or_none)``.
    star_imports
        Resolved module names imported with ``from ... import *``.
    all_ops
        Sequence of ``(op, expr)`` operations that build ``__all__``.
    """

    name: str
    path: Path
    is_package: bool
    local_defs: set[str] = field(default_factory=set)
    class_nodes: dict[str, ast.ClassDef] = field(default_factory=dict)
    local_string_lists: dict[str, list[str]] = field(default_factory=dict)
    imports: dict[str, tuple[str, str | None]] = field(
        default_factory=dict
    )
    star_imports: list[str] = field(default_factory=list)
    all_ops: list[tuple[str, ast.expr]] = field(default_factory=list)


@dataclass
class BrokenTarget:
    """Record an ``.rst`` directive target that does not resolve.

    Parameters
    ----------
    rst_path
        Path to the ``.rst`` file containing the directive.
    line_number
        One-based line number of the directive or entry.
    directive
        Sphinx directive name.
    target
        Qualified or raw target string from the directive.
    reason
        Short explanation of why resolution failed.
    """

    rst_path: Path
    line_number: int
    directive: str
    target: str
    reason: str


@dataclass
class ExportIssue:
    """Record a public ``__all__`` export problem.

    Parameters
    ----------
    module
        Dotted name of the module that defines ``__all__``.
    symbol
        Exported symbol name or ``"__all__"`` on parse errors.
    reason
        Short explanation of the problem.
    """

    module: str
    symbol: str
    reason: str


@dataclass
class CheckResult:
    """Store the outcome of checking ``src/cubie`` against API docs.

    Parameters
    ----------
    unresolved_exports
        ``__all__`` entries that failed static resolution.
    undocumented_exports
        Public ``__all__`` exports missing from ``API_reference``.
    broken_targets
        Directive targets that do not resolve in ``src/cubie``.
    export_count
        Total number of public ``__all__`` symbols checked.
    module_count
        Total number of public ``__all__`` modules checked.
    target_count
        Total number of ``.rst`` directive targets checked.
    """

    unresolved_exports: list[ExportIssue]
    undocumented_exports: list[ExportIssue]
    broken_targets: list[BrokenTarget]
    export_count: int
    module_count: int
    target_count: int


def _is_internal_module(module_name: str) -> bool:
    """Return whether ``module_name`` refers to non-vendored cubie.

    Parameters
    ----------
    module_name
        Dotted module name.

    Returns
    -------
    bool
        ``True`` for ``cubie`` and non-vendored ``cubie.*`` modules.
    """
    if module_name == "cubie":
        return True
    if not module_name.startswith("cubie."):
        return False
    parts = module_name.split(".")
    return "vendored" not in parts[1:]


def _is_public_module(module_name: str) -> bool:
    """Return whether every segment of ``module_name`` is public.

    Parameters
    ----------
    module_name
        Dotted module name.

    Returns
    -------
    bool
        ``True`` when no dotted segment begins with an underscore.
    """
    return all(not part.startswith("_") for part in module_name.split("."))


def _is_type_checking_guard(test: ast.expr) -> bool:
    """Return whether an ``if`` condition checks ``TYPE_CHECKING``.

    Parameters
    ----------
    test
        Condition expression from an ``ast.If`` node.

    Returns
    -------
    bool
        ``True`` for ``TYPE_CHECKING`` or ``typing.TYPE_CHECKING``.
    """
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    return isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"


def _extract_target_names(target: ast.expr) -> list[str]:
    """Return all plain variable names bound by an assignment target.

    Parameters
    ----------
    target
        Left-hand side expression of an assignment.

    Returns
    -------
    list of str
        Bound local variable names.
    """
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        names = []
        for element in target.elts:
            names.extend(_extract_target_names(element))
        return names
    if isinstance(target, ast.Starred):
        return _extract_target_names(target.value)
    return []


def _extract_literal_strings(expr: ast.expr) -> list[str] | None:
    """Return a list of strings when ``expr`` is a string sequence.

    Parameters
    ----------
    expr
        AST expression to inspect.

    Returns
    -------
    list of str or None
        Extracted string elements, or ``None`` if not a literal list.
    """
    if not isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        return None
    values = []
    for element in expr.elts:
        if isinstance(element, ast.Constant) and isinstance(
            element.value, str
        ):
            values.append(element.value)
        else:
            return None
    return values


def _resolve_relative_import(
    current_module: str,
    is_package: bool,
    level: int,
    module: str | None,
) -> str:
    """Resolve an ``ImportFrom`` target to an absolute module name.

    Parameters
    ----------
    current_module
        Dotted name of the importing module.
    is_package
        Whether the importing file is ``__init__.py``.
    level
        Number of leading dots in the import statement.
    module
        Optional relative module suffix.

    Returns
    -------
    str
        Resolved dotted module name.
    """
    if level == 0:
        return module or ""
    base = current_module.split(".")
    if not is_package:
        base = base[:-1]
    if level > 1:
        base = base[: -(level - 1)]
    if module:
        base.append(module)
    return ".".join(base)


def _record_all_call(
    stmt: ast.Expr,
    all_ops: list[tuple[str, ast.expr]],
) -> None:
    """Record ``__all__.append(...)`` or ``__all__.extend(...)`` calls.

    Parameters
    ----------
    stmt
        Expression statement at module scope.
    all_ops
        List that accumulates ``__all__`` mutation records.
    """
    call = stmt.value
    if not isinstance(call, ast.Call):
        return
    func = call.func
    if not (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id == "__all__"
    ):
        return
    if func.attr == "extend" and len(call.args) == 1:
        all_ops.append(("+=", call.args[0]))
    elif func.attr == "append" and len(call.args) == 1:
        all_ops.append(("append", call.args[0]))


def _collect_module_statements(
    statements: Sequence[ast.stmt],
    info: ModuleInfo,
) -> None:
    """Populate ``info`` from module-level AST statements.

    Parameters
    ----------
    statements
        Sequence of AST statements to inspect.
    info
        Module metadata record updated in place.
    """
    for node in statements:
        if isinstance(node, ast.ClassDef):
            info.local_defs.add(node.name)
            info.class_nodes[node.name] = node
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            info.local_defs.add(node.name)
        elif isinstance(node, ast.Assign):
            literal_strings = _extract_literal_strings(node.value)
            for target in node.targets:
                for name in _extract_target_names(target):
                    info.local_defs.add(name)
                    if literal_strings is not None:
                        info.local_string_lists[name] = literal_strings
                if isinstance(target, ast.Name) and target.id == "__all__":
                    info.all_ops.append(("=", node.value))
        elif isinstance(node, ast.AnnAssign):
            literal_strings = (
                _extract_literal_strings(node.value)
                if node.value is not None
                else None
            )
            for name in _extract_target_names(node.target):
                info.local_defs.add(name)
                if literal_strings is not None:
                    info.local_string_lists[name] = literal_strings
            if (
                isinstance(node.target, ast.Name)
                and node.target.id == "__all__"
                and node.value is not None
            ):
                info.all_ops.append(("=", node.value))
        elif isinstance(node, ast.AugAssign):
            if (
                isinstance(node.target, ast.Name)
                and node.target.id == "__all__"
                and isinstance(node.op, ast.Add)
            ):
                info.all_ops.append(("+=", node.value))
        elif isinstance(node, ast.Expr):
            _record_all_call(node, info.all_ops)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    info.imports[alias.asname] = (alias.name, None)
                else:
                    top_name = alias.name.split(".")[0]
                    info.imports[top_name] = (top_name, None)
        elif isinstance(node, ast.ImportFrom):
            target_module = _resolve_relative_import(
                info.name, info.is_package, node.level, node.module
            )
            for alias in node.names:
                if alias.name == "*":
                    info.star_imports.append(target_module)
                else:
                    local_name = alias.asname or alias.name
                    info.imports[local_name] = (target_module, alias.name)
        elif isinstance(node, ast.If):
            if _is_type_checking_guard(node.test):
                _collect_module_statements(node.orelse, info)
            else:
                _collect_module_statements(node.body, info)
                _collect_module_statements(node.orelse, info)
        elif isinstance(node, ast.Try):
            _collect_module_statements(node.body, info)
            for handler in node.handlers:
                _collect_module_statements(handler.body, info)
            _collect_module_statements(node.orelse, info)
            _collect_module_statements(node.finalbody, info)
        elif isinstance(node, (ast.With, ast.For)):
            _collect_module_statements(node.body, info)
            if isinstance(node, ast.For):
                _collect_module_statements(node.orelse, info)


class ModuleIndex:
    """Index AST metadata for all non-vendored ``src/cubie`` modules.

    Parameters
    ----------
    src_root
        Path to the ``src`` directory containing the ``cubie`` package.
    """

    def __init__(self, src_root: Path) -> None:
        self.src_root = src_root
        self.modules = {}
        self._all_cache = {}
        self._build_index()

    def _build_index(self) -> None:
        """Parse every non-vendored Python file under ``src/cubie``."""
        cubie_root = self.src_root / "cubie"
        for py_path in sorted(cubie_root.rglob("*.py")):
            rel_path = py_path.relative_to(self.src_root)
            if "vendored" in rel_path.parts[1:]:
                continue
            is_package = py_path.name == "__init__.py"
            parts = list(rel_path.with_suffix("").parts)
            if is_package:
                parts = parts[:-1]
            module_name = ".".join(parts)
            source = py_path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(py_path))
            info = ModuleInfo(
                name=module_name,
                path=py_path,
                is_package=is_package,
            )
            _collect_module_statements(tree.body, info)
            self.modules[module_name] = info

    def get_all(
        self,
        module_name: str,
        seen: set[str] | None = None,
    ) -> list[str] | None:
        """Evaluate ``__all__`` for ``module_name`` from its AST.

        Parameters
        ----------
        module_name
            Dotted module name in the index.
        seen
            Module names already on the active recursion stack.

        Returns
        -------
        list of str or None
            Ordered export names, or ``None`` when the module does not
            define ``__all__``.
        """
        if module_name in self._all_cache:
            return self._all_cache[module_name]
        info = self.modules.get(module_name)
        if info is None or not info.all_ops:
            return None
        if seen is None:
            seen = set()
        if module_name in seen:
            raise _AllEvaluationError(
                f"Cyclic __all__ reference involving {module_name}"
            )
        seen.add(module_name)
        result = []
        for op, expr in info.all_ops:
            if op == "append":
                if isinstance(expr, ast.Constant) and isinstance(
                    expr.value, str
                ):
                    result.append(expr.value)
                else:
                    raise _AllEvaluationError(
                        f"Unsupported __all__.append in {module_name}: "
                        f"{ast.unparse(expr)}"
                    )
            else:
                values = self._eval_all_expr(info, expr, seen)
                if op == "=":
                    result = values
                else:
                    result.extend(values)
        seen.remove(module_name)
        self._all_cache[module_name] = result
        return result

    def _eval_all_expr(
        self,
        info: ModuleInfo,
        expr: ast.expr,
        seen: set[str],
    ) -> list[str]:
        """Evaluate one AST expression contributing to ``__all__``.

        Parameters
        ----------
        info
            Metadata for the module that defines ``__all__``.
        expr
            AST expression to evaluate.
        seen
            Module names already on the active recursion stack.

        Returns
        -------
        list of str
            Exported symbol names from ``expr``.
        """
        if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
            items = []
            for element in expr.elts:
                if isinstance(element, ast.Constant) and isinstance(
                    element.value, str
                ):
                    items.append(element.value)
                elif isinstance(element, ast.Starred):
                    items.extend(
                        self._eval_all_expr(info, element.value, seen)
                    )
                else:
                    raise _AllEvaluationError(
                        f"Unsupported __all__ element in {info.name}: "
                        f"{ast.unparse(element)}"
                    )
            return items
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
            left = self._eval_all_expr(info, expr.left, seen)
            right = self._eval_all_expr(info, expr.right, seen)
            return left + right
        if isinstance(expr, ast.Name) and expr.id in info.local_string_lists:
            return list(info.local_string_lists[expr.id])
        if (
            isinstance(expr, ast.Attribute)
            and expr.attr == "__all__"
            and isinstance(expr.value, ast.Name)
        ):
            imported = info.imports.get(expr.value.id)
            if imported is not None:
                target_mod, target_attr = imported
                submodule = (
                    f"{target_mod}.{target_attr}"
                    if target_attr
                    else target_mod
                )
                sub_all = self.get_all(submodule, seen)
                if sub_all is not None:
                    return list(sub_all)
        raise _AllEvaluationError(
            f"Unsupported __all__ expression in {info.name}: "
            f"{ast.unparse(expr)}"
        )

    def star_exported_names(self, module_name: str) -> set[str]:
        """Return names exposed by a star import of ``module_name``.

        Parameters
        ----------
        module_name
            Dotted module name in the index.

        Returns
        -------
        set of str
            Names visible to ``from module_name import *``.
        """
        info = self.modules.get(module_name)
        if info is None:
            return set()
        if info.all_ops:
            all_names = self.get_all(module_name)
            return set(all_names or [])
        names = set(info.local_defs) | set(info.imports)
        return {name for name in names if not name.startswith("_")}

    def canonical_origin(
        self,
        module_name: str,
        symbol_name: str,
        visited: set[tuple[str, str]] | None = None,
    ) -> tuple[str, str | None] | None:
        """Trace ``(module_name, symbol_name)`` to its defining origin.

        Parameters
        ----------
        module_name
            Dotted module name where the lookup starts.
        symbol_name
            Attribute name to resolve inside ``module_name``.
        visited
            Lookup keys already on the active recursion stack.

        Returns
        -------
        tuple of (str, str or None) or None
            Canonical ``(origin_module, origin_symbol)`` pair,
            ``(submodule_name, None)`` for a submodule reference, or
            ``None`` when the attribute does not exist.
        """
        if visited is None:
            visited = set()
        key = (module_name, symbol_name)
        if key in visited:
            return key
        visited.add(key)

        info = self.modules.get(module_name)
        if info is None:
            if _is_internal_module(module_name):
                return None
            return (module_name, symbol_name)

        if symbol_name in info.local_defs:
            return (module_name, symbol_name)

        imported = info.imports.get(symbol_name)
        if imported is not None:
            target_mod, target_attr = imported
            if target_attr is None:
                if (
                    _is_internal_module(target_mod)
                    and target_mod not in self.modules
                ):
                    return None
                return (target_mod, None)
            if target_mod in self.modules:
                resolved = self.canonical_origin(
                    target_mod, target_attr, visited
                )
                if resolved is not None:
                    return resolved
                submodule = f"{target_mod}.{target_attr}"
                if submodule in self.modules:
                    return (submodule, None)
                return None
            if _is_internal_module(target_mod):
                return None
            return (target_mod, target_attr)

        for star_mod in info.star_imports:
            if (
                star_mod in self.modules
                and symbol_name in self.star_exported_names(star_mod)
            ):
                return self.canonical_origin(star_mod, symbol_name, visited)

        if info.is_package:
            submodule = f"{module_name}.{symbol_name}"
            if submodule in self.modules:
                return (submodule, None)

        return None

    def _resolve_base_class(
        self,
        module_name: str,
        base_expr: ast.expr,
    ) -> tuple[str, str | None] | None:
        """Resolve a class base expression to its canonical origin.

        Parameters
        ----------
        module_name
            Dotted module name containing the subclass.
        base_expr
            Base class AST expression from ``ClassDef.bases``.

        Returns
        -------
        tuple of (str, str or None) or None
            Canonical origin of the base class, or ``None``.
        """
        if isinstance(base_expr, ast.Subscript):
            base_expr = base_expr.value
        if isinstance(base_expr, ast.Name):
            return self.canonical_origin(module_name, base_expr.id)
        if isinstance(base_expr, ast.Attribute):
            parts = []
            current = base_expr
            while isinstance(current, ast.Attribute):
                parts.append(current.attr)
                current = current.value
            if not isinstance(current, ast.Name):
                return None
            parts.append(current.id)
            parts.reverse()
            head = self.canonical_origin(module_name, parts[0])
            if head is None or head[1] is not None:
                return None
            target_mod = ".".join([head[0], *parts[1:-1]])
            return self.canonical_origin(target_mod, parts[-1])
        return None

    def class_has_member(
        self,
        module_name: str,
        class_name: str,
        member_name: str,
        visited: set[tuple[str, str]] | None = None,
    ) -> bool:
        """Return whether ``class_name`` defines or inherits a member.

        Parameters
        ----------
        module_name
            Dotted module name where ``class_name`` is defined.
        class_name
            Class name in ``module_name``.
        member_name
            Attribute or method name to look up.
        visited
            Classes already checked during base traversal.

        Returns
        -------
        bool
            ``True`` when the member is found in the class hierarchy.
        """
        if visited is None:
            visited = set()
        key = (module_name, class_name)
        if key in visited:
            return False
        visited.add(key)

        info = self.modules.get(module_name)
        if info is None:
            return False
        cls_node = info.class_nodes.get(class_name)
        if cls_node is None:
            return False

        if member_name in _class_direct_members(cls_node):
            return True

        for base_expr in cls_node.bases:
            base_origin = self._resolve_base_class(module_name, base_expr)
            if base_origin is None:
                continue
            base_mod, base_cls = base_origin
            if (
                base_cls is not None
                and base_mod in self.modules
                and self.class_has_member(
                    base_mod, base_cls, member_name, visited
                )
            ):
                return True
        return False

    def resolve_object_target(
        self,
        full_target: str,
    ) -> tuple[str | None, str | None, tuple[str, str | None] | None]:
        """Resolve a dotted Sphinx object target against ``src/cubie``.

        Try the longest matching module prefix strictly shorter than
        ``full_target`` first, falling back to shorter prefixes so a
        re-exported class that shares a submodule's name resolves both
        its module constants and its class attributes.

        Parameters
        ----------
        full_target
            Fully qualified dotted target path.

        Returns
        -------
        tuple
            ``(module_name, attr_path, canonical_origin)`` where
            ``canonical_origin`` is ``None`` if resolution failed.
        """
        parts = full_target.split(".")
        first_module = None
        for split_at in range(len(parts) - 1, 0, -1):
            mod_candidate = ".".join(parts[:split_at])
            if mod_candidate not in self.modules:
                continue
            if first_module is None:
                first_module = mod_candidate
            rest = parts[split_at:]
            origin = self.canonical_origin(mod_candidate, rest[0])
            if origin is None:
                continue
            if len(rest) == 1:
                return (mod_candidate, rest[0], origin)
            orig_mod, orig_cls = origin
            if (
                orig_cls is not None
                and orig_mod in self.modules
                and self._resolve_nested_member(orig_mod, orig_cls, rest[1:])
            ):
                nested = f"{orig_cls}.{'.'.join(rest[1:])}"
                return (mod_candidate, ".".join(rest), (orig_mod, nested))
        return (first_module, full_target, None)

    def _resolve_nested_member(
        self,
        module_name: str,
        class_name: str,
        member_parts: Sequence[str],
    ) -> bool:
        """Verify a nested attribute chain starting at ``class_name``.

        Parameters
        ----------
        module_name
            Dotted module name where ``class_name`` is defined.
        class_name
            Outer class name.
        member_parts
            Remaining attribute path segments after ``class_name``.

        Returns
        -------
        bool
            ``True`` when the attribute chain resolves in AST.
        """
        if len(member_parts) == 1:
            return self.class_has_member(
                module_name, class_name, member_parts[0]
            )
        info = self.modules.get(module_name)
        if info is None:
            return False
        cls_node = info.class_nodes.get(class_name)
        if cls_node is None:
            return False
        for item in cls_node.body:
            if (
                isinstance(item, ast.ClassDef)
                and item.name == member_parts[0]
            ):
                return _nested_class_has_member(item, member_parts[1:])
        return False


def _nested_class_has_member(
    cls_node: ast.ClassDef,
    member_parts: Sequence[str],
) -> bool:
    """Return whether a nested ``ClassDef`` holds ``member_parts``.

    Parameters
    ----------
    cls_node
        AST node for the nested class.
    member_parts
        Remaining attribute path segments.

    Returns
    -------
    bool
        ``True`` when the final member exists on the nested class.
    """
    if len(member_parts) == 1:
        return member_parts[0] in _class_direct_members(cls_node)
    for item in cls_node.body:
        if isinstance(item, ast.ClassDef) and item.name == member_parts[0]:
            return _nested_class_has_member(item, member_parts[1:])
    return False


def _class_direct_members(cls_node: ast.ClassDef) -> set[str]:
    """Collect attribute and method names defined directly on a class.

    Parameters
    ----------
    cls_node
        AST node for the class definition.

    Returns
    -------
    set of str
        Direct method, class-attribute, and instance-attribute names.
    """
    members = set()
    for item in cls_node.body:
        if isinstance(
            item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            members.add(item.name)
            if (
                isinstance(item, ast.FunctionDef)
                and item.name in ("__init__", "__attrs_post_init__")
            ):
                for subnode in ast.walk(item):
                    if isinstance(subnode, ast.Assign):
                        for target in subnode.targets:
                            if _is_self_attribute(target):
                                members.add(target.attr)
                    elif isinstance(
                        subnode, ast.AnnAssign
                    ) and _is_self_attribute(subnode.target):
                        members.add(subnode.target.attr)
        elif isinstance(item, ast.Assign):
            for target in item.targets:
                members.update(_extract_target_names(target))
        elif isinstance(item, ast.AnnAssign):
            members.update(_extract_target_names(item.target))
    return members


def _is_self_attribute(expr: ast.expr) -> bool:
    """Return whether ``expr`` is ``self.<attr>``.

    Parameters
    ----------
    expr
        AST target expression.

    Returns
    -------
    bool
        ``True`` for ``ast.Attribute`` targeting ``self``.
    """
    return (
        isinstance(expr, ast.Attribute)
        and isinstance(expr.value, ast.Name)
        and expr.value.id == "self"
    )


def _line_indent(line: str) -> int:
    """Return the number of leading spaces on ``line``.

    Parameters
    ----------
    line
        Single line of text.

    Returns
    -------
    int
        Count of leading whitespace characters.
    """
    return len(line) - len(line.lstrip())


def _skip_indented_block(
    lines: Sequence[str],
    start_index: int,
    parent_indent: int,
) -> int:
    """Return the line index after a block indented past the header.

    Parameters
    ----------
    lines
        All lines in the ``.rst`` file.
    start_index
        Line index immediately after the block header.
    parent_indent
        Indentation column of the block header.

    Returns
    -------
    int
        First line index at or below ``parent_indent``.
    """
    index = start_index
    while index < len(lines):
        line = lines[index]
        if not line.strip():
            index += 1
            continue
        if _line_indent(line) <= parent_indent:
            break
        index += 1
    return index


def _parse_directive_options(
    lines: Sequence[str],
    start_index: int,
    directive_indent: int,
) -> tuple[dict[str, str], int]:
    """Parse ``:option: value`` lines immediately under a directive.

    Parameters
    ----------
    lines
        All lines in the ``.rst`` file.
    start_index
        Line index immediately after the directive header.
    directive_indent
        Indentation column of the directive header.

    Returns
    -------
    tuple of (dict, int)
        Parsed option mapping and the index of the first non-option
        line.
    """
    options = {}
    index = start_index
    while index < len(lines):
        line = lines[index]
        if not line.strip():
            break
        if _line_indent(line) <= directive_indent:
            break
        match = OPTION_RE.match(line)
        if not match:
            break
        options[match.group(1)] = match.group(2).strip()
        index += 1
    return options, index


def _clean_target_token(raw_arg: str) -> str:
    """Extract the bare target identifier from a directive argument.

    Parameters
    ----------
    raw_arg
        Raw text after ``::`` on a directive or autosummary line.

    Returns
    -------
    str
        Target name with leading ``~`` and signature text removed.
    """
    token = raw_arg.strip()
    if not token:
        return ""
    token = token.split("(", 1)[0].strip()
    token = token.split(":", 1)[0].strip()
    token = token.split("=", 1)[0].strip()
    token = token.split()[0].strip()
    return token.removeprefix("~")


def _qualify_target(
    token: str,
    current_module: str | None,
    enclosing_class: str | None = None,
) -> str:
    """Qualify ``token`` with the active class or module scope.

    Parameters
    ----------
    token
        Cleaned directive target name.
    current_module
        Active ``.. currentmodule::`` or ``.. module::`` value.
    enclosing_class
        Fully qualified enclosing class when indented under a class
        directive.

    Returns
    -------
    str
        Fully qualified dotted target string.
    """
    if token == "cubie" or token.startswith("cubie."):
        return token
    if enclosing_class and "." not in token:
        return f"{enclosing_class}.{token}"
    if current_module:
        return f"{current_module}.{token}"
    return token


def _parse_member_list(value: str) -> list[str]:
    """Split a Sphinx ``:members:`` or ``:exclude-members:`` list.

    Parameters
    ----------
    value
        Raw option text.

    Returns
    -------
    list of str
        Cleaned member names.
    """
    cleaned = value.replace(",", " ")
    return [item.strip() for item in cleaned.split() if item.strip()]


def inspect_api_reference(
    api_root: Path,
    index: ModuleIndex,
) -> tuple[
    set[tuple[str, str]],
    set[tuple[str, str | None]],
    list[BrokenTarget],
    int,
]:
    """Scan ``docs/source/API_reference`` for targets and coverage.

    Parameters
    ----------
    api_root
        Path to ``docs/source/API_reference``.
    index
        AST module index built from ``src/cubie``.

    Returns
    -------
    tuple
        ``(documented_direct, documented_canonical, broken_targets,
        target_count)``.
    """
    documented_direct = set()
    documented_canonical = set()
    broken_targets = []
    target_count = 0

    def record_object(
        rst_path: Path,
        line_number: int,
        directive: str,
        raw_token: str,
        current_module: str | None,
        enclosing_class: str | None = None,
        allow_module: bool = False,
    ) -> str | None:
        nonlocal target_count
        token = _clean_target_token(raw_token)
        if not token:
            return None
        full_target = _qualify_target(
            token, current_module, enclosing_class
        )
        target_count += 1
        mod_found, attr_found, origin = index.resolve_object_target(
            full_target
        )
        if origin is None and allow_module and full_target in index.modules:
            documented_canonical.add((full_target, None))
            return full_target
        if origin is None:
            if mod_found is None:
                reason = "module not found under src/cubie"
            else:
                reason = f"attribute not found on {mod_found}"
            broken_targets.append(
                BrokenTarget(
                    rst_path=rst_path,
                    line_number=line_number,
                    directive=directive,
                    target=full_target,
                    reason=reason,
                )
            )
            return None
        documented_canonical.add(origin)
        if mod_found and attr_found:
            documented_direct.add((mod_found, attr_found))
        return full_target

    for rst_path in sorted(api_root.rglob("*.rst")):
        lines = rst_path.read_text(encoding="utf-8").splitlines()
        current_module = None
        class_stack = []
        line_index = 0
        while line_index < len(lines):
            line = lines[line_index]
            directive_match = DIRECTIVE_RE.match(line)
            if not directive_match:
                if COMMENT_RE.match(line):
                    line_index = _skip_indented_block(
                        lines, line_index + 1, _line_indent(line)
                    )
                    continue
                if line.rstrip().endswith("::"):
                    line_index = _skip_indented_block(
                        lines, line_index + 1, _line_indent(line)
                    )
                    continue
                line_index += 1
                continue

            indent = len(directive_match.group(1))
            directive = directive_match.group(2)
            raw_arg = directive_match.group(3).strip()
            line_number = line_index + 1

            while class_stack and class_stack[-1][0] >= indent:
                class_stack.pop()

            if directive in VERBATIM_DIRECTIVES:
                line_index = _skip_indented_block(
                    lines, line_index + 1, indent
                )
                continue

            options, next_index = _parse_directive_options(
                lines, line_index + 1, indent
            )

            if directive in MODULE_CONTEXT_DIRECTIVES:
                token = _clean_target_token(raw_arg)
                if not token:
                    current_module = None
                else:
                    current_module = token
                    target_count += 1
                    if token not in index.modules:
                        broken_targets.append(
                            BrokenTarget(
                                rst_path=rst_path,
                                line_number=line_number,
                                directive=directive,
                                target=token,
                                reason="module not found under src/cubie",
                            )
                        )
                    elif directive in ("module", "py:module"):
                        documented_canonical.add((token, None))
                line_index = next_index
                continue

            if directive == "automodule":
                token = _clean_target_token(raw_arg)
                if token:
                    current_module = token
                    target_count += 1
                    if token not in index.modules:
                        broken_targets.append(
                            BrokenTarget(
                                rst_path=rst_path,
                                line_number=line_number,
                                directive=directive,
                                target=token,
                                reason="module not found under src/cubie",
                            )
                        )
                    else:
                        documented_canonical.add((token, None))
                        if "no-members" not in options:
                            _record_automodule_members(
                                rst_path=rst_path,
                                line_number=line_number,
                                module_name=token,
                                options=options,
                                index=index,
                                documented_direct=documented_direct,
                                documented_canonical=documented_canonical,
                                broken_targets=broken_targets,
                            )
                line_index = next_index
                continue

            if directive in OBJECT_DIRECTIVES:
                enclosing = class_stack[-1][1] if class_stack else None
                resolved_target = record_object(
                    rst_path=rst_path,
                    line_number=line_number,
                    directive=directive,
                    raw_token=raw_arg,
                    current_module=current_module,
                    enclosing_class=enclosing,
                )
                if (
                    directive in CLASS_SCOPE_DIRECTIVES
                    and resolved_target is not None
                ):
                    class_stack.append((indent, resolved_target))
                line_index = next_index
                continue

            if directive == "autosummary":
                block_end = _skip_indented_block(lines, next_index, indent)
                for entry_idx in range(next_index, block_end):
                    entry = lines[entry_idx].strip()
                    if not entry or entry.startswith(":"):
                        continue
                    record_object(
                        rst_path=rst_path,
                        line_number=entry_idx + 1,
                        directive=directive,
                        raw_token=entry,
                        current_module=current_module,
                        allow_module=True,
                    )
                line_index = block_end
                continue

            line_index = next_index

    return (
        documented_direct,
        documented_canonical,
        broken_targets,
        target_count,
    )


def _record_automodule_members(
    rst_path: Path,
    line_number: int,
    module_name: str,
    options: dict[str, str],
    index: ModuleIndex,
    documented_direct: set[tuple[str, str]],
    documented_canonical: set[tuple[str, str | None]],
    broken_targets: list[BrokenTarget],
) -> None:
    """Record exports documented by an ``.. automodule::`` directive.

    Parameters
    ----------
    rst_path
        Path to the ``.rst`` file containing the directive.
    line_number
        One-based line number of the directive.
    module_name
        Target module name.
    options
        Directive options parsed from indented option lines.
    index
        AST module index built from ``src/cubie``.
    documented_direct
        Set of ``(module_name, symbol_name)`` pairs updated in place.
    documented_canonical
        Set of canonical origins updated in place.
    broken_targets
        List of broken targets updated in place.
    """
    excluded = set(_parse_member_list(options.get("exclude-members", "")))
    members_opt = options.get("members", "")
    explicit_members = _parse_member_list(members_opt) if members_opt else []

    if explicit_members:
        for member in explicit_members:
            if member in excluded:
                continue
            origin = index.canonical_origin(module_name, member)
            if origin is None:
                broken_targets.append(
                    BrokenTarget(
                        rst_path=rst_path,
                        line_number=line_number,
                        directive="automodule",
                        target=f"{module_name}.{member}",
                        reason=(
                            f"listed member not found on {module_name}"
                        ),
                    )
                )
            else:
                documented_direct.add((module_name, member))
                documented_canonical.add(origin)
        return

    info = index.modules[module_name]
    all_names = index.get_all(module_name)
    if all_names is not None:
        candidates = [
            name for name in all_names if not name.startswith("_")
        ]
    else:
        names = set(info.local_defs)
        if "imported-members" in options:
            names.update(info.imports)
        candidates = sorted(
            name for name in names if not name.startswith("_")
        )

    for member in candidates:
        if member in excluded:
            continue
        origin = index.canonical_origin(module_name, member)
        if origin is not None:
            documented_direct.add((module_name, member))
            documented_canonical.add(origin)


def check_exports(
    src_root: Path,
    api_root: Path,
) -> CheckResult:
    """Compare public ``__all__`` exports against API reference docs.

    Raise ``FileNotFoundError`` when ``src_root/cubie`` or
    ``api_root`` does not exist as a directory.

    Parameters
    ----------
    src_root
        Path to ``src`` containing the ``cubie`` package.
    api_root
        Path to ``docs/source/API_reference``.

    Returns
    -------
    CheckResult
        Collected export issues, broken targets, and counts.
    """
    cubie_root = src_root / "cubie"
    if not cubie_root.is_dir():
        raise FileNotFoundError(
            f"Source package directory not found: {cubie_root}"
        )
    if not api_root.is_dir():
        raise FileNotFoundError(
            f"API reference directory not found: {api_root}"
        )

    index = ModuleIndex(src_root)
    (
        documented_direct,
        documented_canonical,
        broken_targets,
        target_count,
    ) = inspect_api_reference(api_root, index)

    unresolved_exports = []
    undocumented_exports = []
    export_count = 0
    module_count = 0

    for module_name in sorted(index.modules):
        if not _is_public_module(module_name):
            continue
        info = index.modules[module_name]
        if not info.all_ops:
            continue
        module_count += 1
        try:
            exported = index.get_all(module_name) or []
        except _AllEvaluationError as error:
            unresolved_exports.append(
                ExportIssue(
                    module=module_name,
                    symbol="__all__",
                    reason=str(error),
                )
            )
            continue

        for symbol in exported:
            if symbol.startswith("_"):
                continue
            export_count += 1
            origin = index.canonical_origin(module_name, symbol)
            if origin is None:
                unresolved_exports.append(
                    ExportIssue(
                        module=module_name,
                        symbol=symbol,
                        reason=(
                            "exported in __all__ but not defined or imported"
                        ),
                    )
                )
                continue
            if (
                (module_name, symbol) not in documented_direct
                and origin not in documented_canonical
            ):
                undocumented_exports.append(
                    ExportIssue(
                        module=module_name,
                        symbol=symbol,
                        reason="not documented under API_reference",
                    )
                )

    return CheckResult(
        unresolved_exports=unresolved_exports,
        undocumented_exports=undocumented_exports,
        broken_targets=broken_targets,
        export_count=export_count,
        module_count=module_count,
        target_count=target_count,
    )


def format_report(
    repo_root: Path,
    result: CheckResult,
) -> str:
    """Format a human-readable report of all API reference failures.

    Parameters
    ----------
    repo_root
        Repository root used to format relative ``.rst`` paths.
    result
        Check result containing any detected issues.

    Returns
    -------
    str
        Multi-line failure report.
    """
    sections = []

    if result.unresolved_exports:
        header = (
            f"Unresolved __all__ exports "
            f"({len(result.unresolved_exports)}):"
        )
        lines = [header]
        for issue in result.unresolved_exports:
            lines.append(
                f"  - {issue.module}.{issue.symbol}: {issue.reason}"
            )
        sections.append("\n".join(lines))

    if result.undocumented_exports:
        grouped = {}
        for issue in result.undocumented_exports:
            grouped.setdefault(issue.module, []).append(issue.symbol)
        header = (
            f"Undocumented public __all__ exports "
            f"({len(result.undocumented_exports)} across "
            f"{len(grouped)} modules):"
        )
        lines = [header]
        for module_name in sorted(grouped):
            symbols = grouped[module_name]
            lines.append(f"  {module_name} ({len(symbols)}):")
            for symbol in symbols:
                lines.append(f"    - {symbol}")
        sections.append("\n".join(lines))

    if result.broken_targets:
        header = (
            f"Broken API reference directive targets "
            f"({len(result.broken_targets)}):"
        )
        lines = [header]
        for broken in result.broken_targets:
            try:
                rel_path = broken.rst_path.relative_to(repo_root)
            except ValueError:
                rel_path = broken.rst_path
            lines.append(
                f"  - {rel_path.as_posix()}:{broken.line_number}: "
                f".. {broken.directive}:: {broken.target} ({broken.reason})"
            )
        sections.append("\n".join(lines))

    return "\n\n".join(sections)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the API reference export and target check from the CLI.

    Parameters
    ----------
    argv
        Optional argument vector. Uses ``sys.argv[1:]`` when ``None``.

    Returns
    -------
    int
        ``0`` when all checks pass and ``1`` when any mismatch exists.
    """
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description=(
            "Verify that public __all__ exports under src/cubie are "
            "documented in docs/source/API_reference and that every "
            "directive target resolves."
        )
    )
    parser.add_argument(
        "--src-root",
        type=Path,
        default=repo_root / "src",
        help="Path to the src directory containing cubie.",
    )
    parser.add_argument(
        "--api-root",
        type=Path,
        default=repo_root / "docs" / "source" / "API_reference",
        help="Path to docs/source/API_reference.",
    )
    args = parser.parse_args(argv)

    try:
        result = check_exports(args.src_root, args.api_root)
    except FileNotFoundError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    if (
        result.unresolved_exports
        or result.undocumented_exports
        or result.broken_targets
    ):
        print(format_report(repo_root, result))
        return 1

    print(
        f"API reference check passed: verified {result.export_count} public "
        f"exports across {result.module_count} modules and "
        f"{result.target_count} directive targets."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
