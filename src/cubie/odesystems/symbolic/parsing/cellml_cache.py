"""Cache parsed CellML models on disk."""

from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional
import pickle
from hashlib import sha256
import json
import time

from cubie.cache_root import get_cache_root
from cubie.time_logger import default_timelogger


class CellMLCache:
    """Cache up to five parsed configurations per CellML model."""

    def __init__(self, model_name: str, cellml_path: str) -> None:
        """Initialise the on-disk cache manager for a CellML model.

        Parameters
        ----------
        model_name
            Name used for the cache subdirectory (typically the file
            stem).
        cellml_path
            Path to the source CellML file.

        Raises
        ------
        TypeError
            If ``model_name`` or ``cellml_path`` is not a string.
        ValueError
            If ``model_name`` is empty.
        FileNotFoundError
            If ``cellml_path`` does not exist.
        """
        # Validate model_name type
        if not isinstance(model_name, str):
            raise TypeError(
                f"model_name must be str, got {type(model_name).__name__}"
            )

        # Validate cellml_path type
        if not isinstance(cellml_path, str):
            raise TypeError(
                f"cellml_path must be str, got {type(cellml_path).__name__}"
            )

        # Validate model_name is not empty
        if not model_name:
            raise ValueError("model_name cannot be empty string")

        # Validate cellml_path exists
        cellml_path_obj = Path(cellml_path)
        if not cellml_path_obj.exists():
            raise FileNotFoundError(f"CellML file not found: {cellml_path}")

        self.model_name = model_name
        self.cellml_path = cellml_path
        self.cache_dir = get_cache_root() / model_name
        self.manifest_file = self.cache_dir / "cellml_cache_manifest.json"
        self.max_entries = 5  # LRU cache limit

    def get_cellml_hash(self) -> str:
        """Return the SHA-256 hex digest of the CellML file content.

        Cubie reads the file in binary mode so it produces a different
        digest on any byte change (including whitespace).

        Returns
        -------
        str
            64-character hexadecimal SHA-256 digest.

        Raises
        ------
        FileNotFoundError
            If the CellML file has been deleted since initialisation.
        OSError
            If the file cannot be read.
        """
        # Read file content in binary mode for hashing
        with open(self.cellml_path, "rb") as f:
            content = f.read()

        # Compute SHA256 hash
        hash_obj = sha256(content)
        return hash_obj.hexdigest()

    def _serialize_args(
        self,
        observables: Optional[Iterable[str]],
        name: str,
        fix_singularities: bool = True,
        voltage_variable: Optional[str] = None,
        parameter_values: Optional[Mapping[str, Any]] = None,
        initial_values: Optional[Mapping[str, Any]] = None,
    ) -> str:
        """Return a stable JSON cache-key payload."""
        args_dict = {
            "observables": sorted(observables) if observables else None,
            "name": name,
            "fix_singularities": fix_singularities,
            "voltage_variable": voltage_variable,
            "parameter_values": self._serialize_values(parameter_values),
            "initial_values": self._serialize_values(initial_values),
            "parse_format": 8,
        }
        return json.dumps(args_dict, sort_keys=True)

    @staticmethod
    def _serialize_values(
        values: Optional[Mapping[str, Any]],
    ) -> Optional[Dict[str, float]]:
        """Return sorted numeric values for the cache key."""

        if not values:
            return None
        return {
            str(key): float(values[key])
            for key in sorted(values, key=str)
        }

    def compute_cache_key(
        self,
        observables: Optional[Iterable[str]],
        name: str,
        fix_singularities: bool = True,
        voltage_variable: Optional[str] = None,
        parameter_values: Optional[Mapping[str, Any]] = None,
        initial_values: Optional[Mapping[str, Any]] = None,
    ) -> str:
        """Return the 16-character cache key for the file and arguments.

        Cubie omits precision from the key because it caches the
        unspecialised parsed system, which is identical across
        precisions.
        """
        file_hash = self.get_cellml_hash()
        args_str = self._serialize_args(
            observables, name,
            fix_singularities=fix_singularities,
            voltage_variable=voltage_variable,
            parameter_values=parameter_values,
            initial_values=initial_values,
        )
        combined = file_hash + args_str
        return sha256(combined.encode()).hexdigest()[:16]

    def _load_manifest(self) -> dict:
        """Load manifest from disk or return empty structure."""
        if not self.manifest_file.exists():
            return {"version": 1, "file_hash": None, "entries": []}
        try:
            with open(self.manifest_file, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return {"version": 1, "file_hash": None, "entries": []}

    def _save_manifest(self, manifest: dict) -> None:
        """Save ``manifest`` to disk, creating its directory first.

        Cubie logs write failures instead of raising so caching stays
        opportunistic.
        """
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            with open(self.manifest_file, "w") as f:
                json.dump(manifest, f, indent=2)
        except Exception as e:
            default_timelogger.print_message(
                f"Cache manifest save failed: {e}"
            )

    def _update_lru_order(self, manifest: dict, args_hash: str) -> dict:
        """Move ``args_hash`` to the end of entries as most recent."""
        entries = manifest.get("entries", [])
        # Remove existing entry if present
        entries = [e for e in entries if e.get("args_hash") != args_hash]
        # Add at end with updated timestamp
        new_entry = {"args_hash": args_hash, "last_used": time.time()}
        entries.append(new_entry)
        manifest["entries"] = entries
        return manifest

    def _evict_lru(self, manifest: dict) -> dict:
        """Remove oldest entry if over max_entries limit."""
        entries = manifest.get("entries", [])
        while len(entries) > self.max_entries:
            oldest = entries.pop(0)  # First entry is oldest
            # Delete the cache file
            cache_file = self.cache_dir / f"cache_{oldest['args_hash']}.pkl"
            try:
                cache_file.unlink()
            except FileNotFoundError:
                pass
        manifest["entries"] = entries
        return manifest

    def cache_valid(self, args_hash: str) -> bool:
        """Return whether a valid cache entry exists for ``args_hash``.

        Returns
        -------
        bool
            ``True`` when the file hash matches the manifest and the
            pickle file for ``args_hash`` exists on disk.
        """
        manifest = self._load_manifest()
        current_file_hash = self.get_cellml_hash()

        # If file hash changed, all caches are invalid
        if manifest.get("file_hash") != current_file_hash:
            return False

        # Check if args_hash is in entries
        entries = manifest.get("entries", [])
        for entry in entries:
            if entry.get("args_hash") == args_hash:
                cache_file = self.cache_dir / f"cache_{args_hash}.pkl"
                return cache_file.exists()
        return False

    def load_from_cache(self, args_hash: str) -> Optional[dict]:
        """Load the cached entry for ``args_hash`` and update LRU order.

        Returns
        -------
        dict or None
            Cached payload dictionary, or ``None`` if no valid entry
            exists or loading fails.
        """
        if not self.cache_valid(args_hash):
            return None

        cache_file = self.cache_dir / f"cache_{args_hash}.pkl"
        try:
            with open(cache_file, "rb") as f:
                cached_data = pickle.load(f)

            # Update LRU order
            manifest = self._load_manifest()
            manifest = self._update_lru_order(manifest, args_hash)
            self._save_manifest(manifest)

            return cached_data
        except Exception as e:
            default_timelogger.print_message(f"Cache load error: {e}")
            return None

    def save_to_cache(
        self,
        args_hash: str,
        parsed_system,
        name: str,
    ) -> None:
        """Save ``parsed_system`` under ``args_hash`` with LRU eviction.

        Cubie caches the unspecialised parsed system so it can reuse one
        entry across every choice of swept parameters and precision.

        Parameters
        ----------
        args_hash
            Cache key computed from the file digest and loader
            arguments.
        parsed_system
            Parsed system with every parameter left as a symbol.
        name
            Model name stored alongside the parsed system.
        """
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

            # Build cache dictionary
            cache_data = {
                "name": name,
                "parsed_system": parsed_system,
            }

            # Save pickle file
            cache_file = self.cache_dir / f"cache_{args_hash}.pkl"
            with open(cache_file, "wb") as f:
                pickle.dump(cache_data, f, protocol=pickle.HIGHEST_PROTOCOL)

            # Update manifest
            manifest = self._load_manifest()
            manifest["file_hash"] = self.get_cellml_hash()
            manifest = self._update_lru_order(manifest, args_hash)
            manifest = self._evict_lru(manifest)
            self._save_manifest(manifest)

        except Exception as e:
            default_timelogger.print_message(f"Cache save failed: {e}")
