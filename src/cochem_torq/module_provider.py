"""Canonical, bounded scientific operations for installed BASE consumers.

The module owns the rigid-fragment scan and named Löwdin-AO analysis. It does
not qualify general PES coverage, equilibrium structures, NBO/NAO analyses or
spectroscopic accuracy. BASE owns installation, execution containment and UI.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import tempfile
from pathlib import Path
from typing import Any

from .chem490_vpt2_bridge import (
    export_spyfy_geom_handoff as export_spyfy_geom_handoff,
)
from .chem490_vpt2_bridge import (
    parse_orca_vpt2_rotational_constants as parse_orca_vpt2_rotational_constants,
)
from .chem490_vpt2_bridge import (
    run_relaxed_1d_torsional_scan as run_relaxed_1d_torsional_scan,
)

_SYMBOL = re.compile(
    r"(?:[1-9][0-9]{0,2}[A-Z][a-z]?|[A-Z][a-z]?(?:-?[1-9][0-9]{0,2})?)\Z"
)
_MAX_ATOMS = 2000
_MAX_INPUT_BYTES = 2_000_000
_OPERATIONS = (
    "geometry_analysis",
    "research_scan",
    "wiberg_lowdin",
    "nbo_analysis",
    "wiberg_nao",
)

# Activation follows fresh bounded producer evidence and independent review.
_NAO_PROFILE_ACTIVATED = True
_NAO_PROFILE = "cochem.torq.pyscf-rhf-sto3g-nao-wiberg/1"
_NAO_CONTROLLED_EVIDENCE = {
    "id": "torq-nao-stage2-20261030",
    "phase": "preactivation_direct_producer",
    "controlled_provider_sha256": (
        "c78d50a3f918fcad37bf4e6a9bcdeddccc531d8b1601058344e2c2d114b806b3"
    ),
    "native_controls_xml_sha256": (
        "749d81dbb75514dabb76adb8b37b65d82bcf3d609b1a7f730b9a57d4d4bb2fb4"
    ),
    "actual_cases": ["H2", "H2O"],
}
_NAO_SOURCES = {
    "lo/nao.py": "84af42a10aaefc993df44d780169f5e9c4f7667567ad86c20c19b34ff97a8fb2",
    "lo/orth.py": "3f557d75ab73a0ee2c958cafc8a4e9889ed7403e8adfe3334dbda99b8bf4b342",
    "data/elements.py": (
        "a0cb75c2e6383d969f6415f02b6e3baa0ad4642eacfbfc7c1da0c368c0291338"
    ),
    "gto/basis/sto-3g.dat": (
        "0514de5da5df92e477ce69ef906c81589a310260557bcda84531b144eed00cc3"
    ),
}
_NAO_ATOMIC_CONFIGURATION = {
    1: ("0s0p0d0f", "1s0p0d0f"),
    8: ("1s0p0d0f", "2s1p0d0f"),
}


def _nao_algorithm_identity() -> dict[str, Any]:
    """Bind the qualified natural-AO implementation and its mutable shell policy."""
    import pyscf
    from pyscf import gto
    from pyscf.data import elements
    from pyscf.lo import nao, orth

    if pyscf.__version__ != "2.14.0" or platform.system() != "Linux":
        raise ValueError(
            "This NAO profile requires the qualified Linux CPU PySCF 2.14.0."
        )
    root = Path(pyscf.__file__).resolve(strict=True).parent
    basis_directory = (root / "gto/basis").resolve(strict=True)
    if (
        gto.basis.ALIAS.get("sto3g") != "sto-3g.dat"
        or Path(gto.basis._BASIS_DIR).resolve(strict=True) != basis_directory
    ):
        raise ValueError(
            "The requested STO-3G loader no longer selects its pinned basis file."
        )
    sources = {}
    for relative, module in (
        ("lo/nao.py", nao),
        ("lo/orth.py", orth),
        ("data/elements.py", elements),
        ("gto/basis/sto-3g.dat", None),
    ):
        source = (
            (root / relative).resolve(strict=True)
            if module is None
            else Path(module.__file__).resolve(strict=True)
        )
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if source != root / relative or digest != _NAO_SOURCES[relative]:
            raise ValueError("The qualified PySCF NAO algorithm source has changed.")
        sources[relative] = {"path": str(source), "sha256": digest}
    configuration = {}
    for number, expected in _NAO_ATOMIC_CONFIGURATION.items():
        try:
            actual = tuple(nao.AOSHELL[number])
            default = (
                elements.N_CORE_SHELLS[number],
                elements.N_CORE_VALENCE_SHELLS[number],
            )
        except (AttributeError, IndexError, KeyError, TypeError) as exc:
            raise ValueError(
                "The default H/O AOSHELL configuration is unavailable."
            ) from exc
        if actual != expected or default != expected:
            raise ValueError(
                "This NAO profile requires the pinned default H/O "
                "AOSHELL configuration."
            )
        configuration[str(number)] = list(actual)
    return {
        "profile": _NAO_PROFILE,
        "implementation": "pyscf.lo.nao.nao",
        "engine": "pyscf",
        "engine_version": pyscf.__version__,
        "platform": "linux-cpu",
        "source_files": sources,
        "AOSHELL": configuration,
        "restore": True,
        "basis_loader": {
            "normalized_name": "sto3g",
            "alias": "sto-3g.dat",
            "directory": str(basis_directory),
        },
    }


def _nao_options(options: dict[str, Any], symbols: list[str]) -> dict[str, Any]:
    """Admit only an explicitly requested, bounded initial RHF NAO tuple."""
    required = {"engine", "method", "charge", "multiplicity", "cores", "memory_mb"}
    if not isinstance(options, dict) or set(options) != required:
        raise ValueError(
            "NAO analysis requires exact explicit engine, method, state "
            "and resource options."
        )
    if options["engine"] != "pyscf":
        raise ValueError(
            "This NAO profile executes only an explicitly requested pyscf backend."
        )
    if options["method"] != {"name": "hf", "basis": "sto-3g"}:
        raise ValueError(
            "This NAO profile supports only explicit hf/sto-3g, "
            "without method substitution."
        )
    if (
        type(options["charge"]) is not int
        or options["charge"] != 0
        or type(options["multiplicity"]) is not int
        or options["multiplicity"] != 1
    ):
        raise ValueError(
            "This initial NAO profile requires an explicit neutral "
            "closed-shell singlet."
        )
    if not 2 <= len(symbols) <= 50 or any(
        symbol not in {"H", "O"} for symbol in symbols
    ):
        raise ValueError(
            "This initial NAO profile supports unlabelled H/O nuclei only; "
            "carbon and isotope profiles are unqualified."
        )
    if (
        type(options["cores"]) is not int
        or not 1 <= options["cores"] <= 2
        or type(options["memory_mb"]) is not int
        or not 256 <= options["memory_mb"] <= 2048
    ):
        raise ValueError(
            "The bounded NAO profile permits 1–2 cores and 256–2048 MiB total memory."
        )
    return dict(options)


def _source_digest() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def scientific_metadata() -> dict[str, Any]:
    """Observe available runtimes; installation is not accuracy qualification."""
    from cochem_torq.engines.pyscf_backend import PySCFBackend

    try:
        probe = PySCFBackend.probe()
    except (OSError, RuntimeError) as exc:
        probe = {"available": False, "engine": "PySCF", "reason": str(exc)}
    receipts = {}
    if probe.get("available"):
        import pyscf

        source = Path(pyscf.__file__).resolve(strict=True)
        receipts["pyscf"] = {
            "available": True,
            "version": probe["version"],
            "module_file": str(source),
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        }
    definitions = {
        "geometry_analysis": {
            "available": True,
            "required_engines": [],
            "supported_engines": [],
            "scope": (
                "Supplied-geometry mass, center of mass, proper "
                "principal-axis alignment, inertia and rigid-rotor "
                "constants; no stationarity or B0 claim."
            ),
        },
        "research_scan": {
            "available": bool(probe.get("available")),
            "required_engines": ["pyscf"],
            "supported_engines": ["pyscf"],
            "runtime_receipts": receipts,
            "engine": probe,
            "definition": PySCFBackend.capabilities(),
            "scan_relaxation_mode": "rigid_fragment_com_not_relaxed_barrier",
            "scope": (
                "Bounded rigid two-fragment mass-COM separation scan using "
                "actual restricted native electronic energies; no "
                "relaxation or counterpoise."
            ),
        },
        "wiberg_lowdin": {
            "available": bool(probe.get("available")),
            "required_engines": ["pyscf"],
            "supported_engines": ["pyscf"],
            "runtime_receipts": receipts,
            "population_convention": "lowdin_orthogonalized_ao_not_nao_not_nbo",
            "scope": (
                "Wiberg indices and charges in the Löwdin orthogonalized AO"
                " basis from the authenticated converged stable real "
                "restricted SCF density; not NAO or NBO."
            ),
        },
    }
    if not probe.get("available"):
        for name in ("research_scan", "wiberg_lowdin"):
            definitions[name]["reason"] = probe.get("reason", "PySCF is unavailable.")
    for name in ("nbo_analysis",):
        definitions[name] = {
            "available": False,
            "required_engines": ["pyscf", "nbo"],
            "supported_engines": ["pyscf", "orca"],
            "scope": "Native NBO analysis"
            if name == "nbo_analysis"
            else "Wiberg indices in a native NAO basis",
            "reason": (
                "No qualified executable canonical producer is implemented "
                "for this named analysis. An installed engine or a "
                "differently named population analysis cannot enable it."
            ),
        }
    try:
        nao_identity = _nao_algorithm_identity() if probe.get("available") else None
        nao_reason = (
            "Fresh bounded NAO producer qualification is not yet activated."
            if probe.get("available")
            else probe.get("reason", "PySCF is unavailable.")
        )
    except (ImportError, OSError, ValueError, IndexError, TypeError) as exc:
        nao_identity, nao_reason = None, str(exc)
    definitions["wiberg_nao"] = {
        "available": bool(probe.get("available"))
        and bool(nao_identity)
        and _NAO_PROFILE_ACTIVATED,
        "required_engines": ["pyscf"],
        "supported_engines": ["pyscf"],
        "profile": _NAO_PROFILE,
        "activation_status": "locally_validated"
        if _NAO_PROFILE_ACTIVATED
        else "experimental",
        "population_convention": (
            "pyscf_natural_ao_wiberg_pair_descriptors_not_lowdin_not_npa_not_nbo"
        ),
        "scope": (
            "Experimental H/O-only neutral real RHF/STO-3G PySCF NAO-basis "
            "Wiberg pair descriptors; no NPA, NBO, organic bonding or "
            "chemical-accuracy qualification."
        ),
        "required_options": [
            "engine",
            "method",
            "charge",
            "multiplicity",
            "cores",
            "memory_mb",
        ],
        "method": {"name": "hf", "basis": "sto-3g"},
        "electronic_state": {"charge": 0, "multiplicity": 1},
        "reference": "real_closed_shell_rhf",
        "basis_convention": "all_electron_spherical",
        "platform": "linux-cpu",
        "input_elements": ["H", "O"],
        "isotope_profiles": "unqualified",
        "local_validation_cases": ["H2", "H2O"] if _NAO_PROFILE_ACTIVATED else [],
        "local_validation_evidence": _NAO_CONTROLLED_EVIDENCE,
        "experimental_descriptor": True,
        "method_matrix_recipe_activated": False,
        "independent_scientific_qualification": False,
        "validated_allocation": {"cores": 1, "memory_mb_advisory": 512},
        "algorithm": nao_identity,
        "runtime_receipts": receipts,
    }
    if not definitions["wiberg_nao"]["available"]:
        definitions["wiberg_nao"]["reason"] = nao_reason
    return {
        "scientific_api_version": "cochem.module-provider/1",
        "execute_handoff": "cochem_torq.module_provider:execute_handoff",
        "operations": list(_OPERATIONS),
        "scientific_apis": definitions,
    }


def read_xyz(path: Path) -> tuple[list[str], list[list[float]], str]:
    """Read one complete Cartesian XYZ geometry, with coordinates in angstrom."""
    if path.is_symlink() or not path.is_file():
        raise ValueError("The input artifact must be a regular XYZ file.")
    if path.stat().st_size > _MAX_INPUT_BYTES:
        raise ValueError("The XYZ artifact exceeds the 2 MB input limit.")
    raw = path.read_bytes()
    lines = raw.decode("utf-8-sig").splitlines()
    if len(lines) < 3 or not re.fullmatch(r"[1-9][0-9]*", lines[0].strip()):
        raise ValueError(
            "XYZ must start with a positive atom count and a comment line."
        )
    count = int(lines[0].strip())
    if count < 2 or count > _MAX_ATOMS:
        raise ValueError(f"Rigid-rotor analysis requires 2 to {_MAX_ATOMS} atoms.")
    if len(lines) < count + 2 or any(line.strip() for line in lines[count + 2 :]):
        raise ValueError("XYZ must contain exactly the declared number of atom rows.")
    symbols: list[str] = []
    coordinates: list[list[float]] = []
    for number, line in enumerate(lines[2 : count + 2], start=3):
        fields = line.split()
        if len(fields) != 4 or not _SYMBOL.fullmatch(fields[0]):
            raise ValueError(
                f"Invalid XYZ atom row {number}; expected symbol and three coordinates."
            )
        try:
            position = [float(value) for value in fields[1:]]
        except ValueError as exc:
            raise ValueError(
                f"Invalid numeric coordinate on XYZ row {number}."
            ) from exc
        if not all(math.isfinite(value) for value in position):
            raise ValueError(f"Nonfinite coordinate on XYZ row {number}.")
        label = fields[0]
        suffix = re.fullmatch(r"([A-Z][a-z]?)-?([1-9][0-9]{0,2})", label)
        symbols.append(
            suffix.group(2) + suffix.group(1)
            if suffix
            else {"D": "2H", "T": "3H"}.get(label, label)
        )
        coordinates.append(position)
    for index, position in enumerate(coordinates):
        for previous in coordinates[:index]:
            if math.dist(position, previous) < 1e-8:
                raise ValueError(
                    "Two atoms occupy the same position; rigid-rotor input is invalid."
                )
    return symbols, coordinates, hashlib.sha256(raw).hexdigest()


def _publish_json(path: Path, payload: dict[str, Any]) -> None:
    """Publish a complete strict JSON file atomically, without overwriting one."""
    encoded = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=".torq-", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        # An atomic link fails if the destination already exists, including a
        # dangling symlink. It cannot replace an artifact created concurrently.
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def analyze(artifact: Path) -> dict[str, Any]:
    symbols, positions, digest = read_xyz(artifact)
    import mendeleev
    import numpy as np
    from scipy.constants import atomic_mass, h

    import Libraries.cochem_torq_alignment as provider

    geometry = np.asarray(positions, dtype=np.float64)
    native = provider.EckartAligner.align_molecule(
        symbols,
        geometry,
        metadata={"input_sha256": digest, "coordinate_unit": "angstrom"},
    )
    result = native.to_dict()
    masses = np.asarray(result["exact_masses"], dtype=np.float64)
    aligned = np.asarray(result["aligned_geometry"], dtype=np.float64)
    rotation = np.asarray(result["rotation_matrix"], dtype=np.float64)
    center = np.asarray(result["com_vector"], dtype=np.float64)
    moments = np.asarray(result["principal_moments"], dtype=np.float64)
    if (
        result["symbols"] != symbols
        or masses.shape != (len(symbols),)
        or not np.isfinite(masses).all()
        or not (masses > 0).all()
        or aligned.shape != geometry.shape
        or not np.isfinite(aligned).all()
        or rotation.shape != (3, 3)
        or not np.isfinite(rotation).all()
        or center.shape != (3,)
        or not np.isfinite(center).all()
        or moments.shape != (3,)
        or not np.isfinite(moments).all()
        or (moments < -1e-9).any()
    ):
        raise ValueError(
            "TORQ returned invalid geometry, masses, or principal-axis data."
        )
    isotope_masses: dict[str, float] = {}
    for symbol, observed_mass in zip(symbols, masses, strict=True):
        if symbol not in isotope_masses:
            normalized = {"D": "2H", "T": "3H"}.get(symbol, symbol)
            match = re.fullmatch(r"([0-9]*)([A-Z][a-z]?)", normalized)
            assert match is not None
            mass_number, element_symbol = match.groups()
            isotopes = getattr(mendeleev, "element")(element_symbol).isotopes
            if mass_number:
                candidates = [
                    item for item in isotopes if item.mass_number == int(mass_number)
                ]
            else:
                candidates = [
                    item
                    for item in isotopes
                    if item.abundance is not None and item.abundance > 0
                ]
                candidates.sort(
                    key=lambda item: (item.abundance, item.mass_number), reverse=True
                )
            if not candidates or candidates[0].mass is None:
                raise ValueError(
                    f"An explicitly documented isotope is required for {symbol}."
                )
            isotope_masses[symbol] = float(candidates[0].mass)
        if not math.isclose(
            float(observed_mass), isotope_masses[symbol], rel_tol=1e-12, abs_tol=1e-12
        ):
            raise ValueError(f"TORQ mass differs from requested isotope {symbol}.")
    if not np.allclose(rotation @ rotation.T, np.eye(3), rtol=0, atol=1e-10):
        raise ValueError("TORQ returned a nonorthogonal frame transformation.")
    if not math.isclose(float(np.linalg.det(rotation)), 1.0, rel_tol=0, abs_tol=1e-10):
        raise ValueError("TORQ returned a frame that is not right-handed.")
    roundtrip_error = float(np.max(np.abs(aligned @ rotation + center - geometry)))
    if roundtrip_error > 1e-9:
        raise ValueError(
            "TORQ's frame transformation did not preserve the input geometry."
        )
    if not np.allclose(
        center, np.average(geometry, axis=0, weights=masses), rtol=0, atol=1e-9
    ):
        raise ValueError("TORQ returned an inconsistent center of mass.")
    distance_error = 0.0
    for index in range(len(symbols)):
        before = np.linalg.norm(geometry[index + 1 :] - geometry[index], axis=1)
        after = np.linalg.norm(aligned[index + 1 :] - aligned[index], axis=1)
        if before.size:
            distance_error = max(distance_error, float(np.max(np.abs(before - after))))
    if distance_error > 1e-9:
        raise ValueError("TORQ's alignment changed interatomic distances.")
    centered = geometry - center
    inertia = sum(
        mass * (np.dot(position, position) * np.eye(3) - np.outer(position, position))
        for mass, position in zip(masses, centered, strict=True)
    )
    independent_moments = np.linalg.eigvalsh(inertia)
    if not np.allclose(moments, independent_moments, rtol=1e-10, atol=1e-9):
        raise ValueError(
            "TORQ's principal moments do not reproduce the supplied mass geometry."
        )
    if float(np.max(moments)) < 1e-10:
        raise ValueError(
            "All principal inertias are below the provider's numerical rotor threshold."
        )

    # A linear molecule has no finite rotational constant about its zero-inertia
    # axis. Preserve that absence explicitly; all other nonfinite data fail.
    undefined: list[dict[str, Any]] = []
    for field, unit in (
        ("rotational_constants_mhz", "MHz"),
        ("rotational_constants_ghz", "GHz"),
        ("rotational_constants_cm1", "cm^-1"),
    ):
        values = list(result[field])
        if len(values) != 3:
            raise ValueError("TORQ returned an invalid rotational-constant vector.")
        for axis, value in enumerate(values):
            if not math.isfinite(value):
                if value != math.inf or not -1e-9 <= moments[axis] < 1e-10:
                    raise ValueError(
                        "TORQ returned an unexpected nonfinite rotational constant."
                    )
                values[axis] = None
                undefined.append(
                    {
                        "field": field,
                        "axis": "ABC"[axis],
                        "unit": unit,
                        "reason": (
                            "No finite rigid-rotor constant for an axis with principal "
                            "inertia below TORQ's 1e-10 Da angstrom^2 threshold."
                        ),
                    }
                )
            elif value <= 0:
                raise ValueError("TORQ returned a nonpositive rotational constant.")
        result[field] = values
    a_value, b_value, c_value = result["rotational_constants_mhz"]
    if a_value is not None and c_value is not None and a_value == c_value:
        result["ray_kappa"] = None
        undefined.append(
            {
                "field": "ray_kappa",
                "reason": (
                    "Ray's asymmetry parameter has a zero denominator for a "
                    "spherical top (A = B = C)."
                ),
            }
        )
    elif a_value is not None and b_value is not None and c_value is not None:
        expected_kappa = (b_value - c_value) / (a_value - c_value) - (
            a_value - b_value
        ) / (a_value - c_value)
        if (
            not isinstance(result.get("ray_kappa"), (int, float))
            or not math.isfinite(result["ray_kappa"])
            or not math.isclose(
                result["ray_kappa"], expected_kappa, rel_tol=1e-10, abs_tol=1e-10
            )
        ):
            raise ValueError(
                "TORQ's Ray parameter does not reproduce the finite "
                "observed rotational constants."
            )
    prefactor_mhz = h / (8 * np.pi**2 * atomic_mass * 1e-20) / 1e6
    for axis, value in enumerate(result["rotational_constants_mhz"]):
        if value is not None and not math.isclose(
            value,
            float(prefactor_mhz / independent_moments[axis]),
            rel_tol=1e-10,
            abs_tol=1e-7,
        ):
            raise ValueError(
                "TORQ's rotational constants fail the independent inertia/unit check."
            )
    payload = {
        "schema_version": "cochem.module-operation/1",
        "module_id": "torq",
        "operation": "geometry_analysis",
        "status": "succeeded",
        "input_sha256": digest,
        "input_coordinate_unit": "angstrom",
        "scope": (
            "Rigid-geometry center of mass, principal inertia, "
            "principal-axis (Eckart) alignment and rotor properties of "
            "the supplied geometry. No optimization, electronic energy,"
            " vibrational correction, or measured spectral constants."
        ),
        "provider_file": str(Path(__file__).resolve()),
        "provider_sha256": _source_digest(),
        "provider_distribution": "CoChem-TORQ",
        "provider_version": importlib.metadata.version("CoChem-TORQ"),
        "mass_database": {
            "name": "mendeleev",
            "version": importlib.metadata.version("mendeleev"),
            "selection": (
                "Explicit isotopes when supplied; otherwise most abundant isotope."
            ),
        },
        "validation": {
            "coordinate_roundtrip_max_error_angstrom": roundtrip_error,
            "pair_distance_max_error_angstrom": distance_error,
            "independent_inertia_and_mhz_check": "passed",
        },
        "undefined_observables": undefined,
        "result": result,
    }
    json.dumps(payload, allow_nan=False)
    return payload


def _load_handoff(
    path: Path,
) -> tuple[dict[str, Any], Path, list[str], list[list[float]]]:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 2_000_000:
        raise ValueError("The handoff must be a bounded retained JSON file.")

    def unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON handoff fields are prohibited.")
            result[key] = value
        return result

    record = json.loads(path.read_bytes(), object_pairs_hook=unique)
    json.dumps(record, allow_nan=False)
    allowed_fields = {
        "schema_version",
        "handoff_id",
        "created_at",
        "module_id",
        "operation",
        "status",
        "capability",
        "artifact",
        "options",
        "scientific_execution_performed",
        "validation_scope",
    }
    if (
        not isinstance(record, dict)
        or set(record) - allowed_fields
        or record.get("schema_version") != "cochem.module-handoff/1"
        or record.get("module_id") != "torq"
        or record.get("operation") not in _OPERATIONS
        or record.get("scientific_execution_performed") is not False
    ):
        raise ValueError("Unsupported TORQ research handoff.")
    if not isinstance(record.get("options"), dict):
        raise ValueError("Scientific options must be an explicit JSON object.")
    reference = record.get("artifact", {})
    if not isinstance(reference, dict):
        raise ValueError("A geometry artifact reference is required.")
    filename = reference.get("filename", "")
    if (
        not isinstance(filename, str)
        or filename in {"", ".", ".."}
        or Path(filename).name != filename
        or reference.get("kind") != "geometry_xyz"
    ):
        raise ValueError("TORQ scans require an immutable XYZ handoff.")
    artifact = path.parent / filename
    if (
        artifact.is_symlink()
        or not artifact.is_file()
        or artifact.stat().st_size != reference.get("size_bytes")
    ):
        raise ValueError("The handoff geometry is absent or has changed.")
    symbols, positions, digest = read_xyz(artifact)
    if digest != reference.get("sha256"):
        raise ValueError("The handoff geometry checksum has changed.")
    metadata = reference.get("metadata", {})
    if (
        not isinstance(metadata, dict)
        or metadata.get("coordinates_unit", "angstrom") != "angstrom"
        or metadata.get("atom_count", len(symbols)) != len(symbols)
    ):
        raise ValueError(
            "The geometry metadata differs from its supplied angstrom XYZ."
        )
    return record, artifact, symbols, positions


def _scan_options(options: dict[str, Any], atom_count: int) -> dict[str, Any]:
    allowed = {
        "method",
        "charge",
        "multiplicity",
        "fragments",
        "distances_angstrom",
        "cores",
        "memory_mb",
    }
    if (
        not isinstance(options, dict)
        or set(options) - allowed
        or not 2 <= atom_count <= 50
    ):
        raise ValueError("Unsupported or oversized scan request.")
    method = options.get("method")
    if (
        not isinstance(method, dict)
        or set(method) != {"name", "basis"}
        or method["name"] not in {"hf", "pbe-d4", "b3lyp-d4", "mp2"}
        or not isinstance(method["basis"], str)
        or not method["basis"].strip()
        or re.fullmatch(r"[A-Za-z0-9+*(),_. -]{1,100}", method["basis"]) is None
    ):
        raise ValueError("Choose an explicit supported scan method and basis.")
    if (
        type(options.get("charge")) is not int
        or abs(options["charge"]) > 4
        or type(options.get("multiplicity")) is not int
        or options["multiplicity"] != 1
    ):
        raise ValueError(
            "The bounded scan requires an integer charge and "
            "closed-shell singlet state."
        )
    fragments = options.get("fragments")
    if (
        not isinstance(fragments, list)
        or len(fragments) != 2
        or any(not isinstance(part, list) or not part for part in fragments)
    ):
        raise ValueError("Two complete, nonempty fragments are required.")
    indices = [index for part in fragments for index in part]
    if any(type(index) is not int for index in indices) or sorted(indices) != list(
        range(atom_count)
    ):
        raise ValueError("Each atom must appear in exactly one fragment.")
    distances = options.get("distances_angstrom")
    if (
        not isinstance(distances, list)
        or not 1 <= len(distances) <= 20
        or any(
            isinstance(value, bool)
            or not isinstance(value, (float, int))
            or not math.isfinite(value)
            or not 0.2 <= value <= 100
            for value in distances
        )
        or len(set(distances)) != len(distances)
    ):
        raise ValueError(
            "Choose 1–20 distinct finite mass-COM separations between "
            "0.2 and 100 angstrom."
        )
    cores, memory = options.get("cores", 1), options.get("memory_mb", 1500)
    if (
        type(cores) is not int
        or not 1 <= cores <= 2
        or type(memory) is not int
        or not 256 <= memory <= 2048
    ):
        raise ValueError(
            "The bounded scan permits 1–2 cores and 256–2048 MiB total memory."
        )
    return {**options, "cores": cores, "memory_mb": memory}


def _scan_nuclear_masses(symbols: list[str]) -> tuple[list[str], list[float]]:
    """Resolve measured nuclear masses with the BASE handoff convention.

    Natural atomic weights describe isotope mixtures. A scan of one molecular
    geometry must retain its explicit isotopes or use the measured principal
    isotope, matching the mass-COM coordinate shown before submission.
    """
    import mendeleev

    element = getattr(mendeleev, "element")

    elements, masses = [], []
    for symbol in symbols:
        normalized = {"D": "2H", "T": "3H"}.get(symbol, symbol)
        match = re.fullmatch(r"([0-9]*)([A-Z][a-z]?)", normalized)
        if match is None:
            raise ValueError("Unsupported nuclear identity.")
        number, label = match.groups()
        nucleus = element(label)
        measured = [
            isotope
            for isotope in nucleus.isotopes
            if isotope.mass is not None
            and math.isfinite(float(isotope.mass))
            and isotope.mass > 0
        ]
        if number:
            selected = next(
                (isotope for isotope in measured if isotope.mass_number == int(number)),
                None,
            )
        else:
            natural = [
                isotope
                for isotope in measured
                if isotope.abundance is not None and isotope.abundance > 0
            ]
            selected = (
                max(
                    natural,
                    key=lambda isotope: (isotope.abundance, -isotope.mass_number),
                )
                if natural
                else None
            )
        if selected is None:
            raise ValueError(
                "The scan requires a measured explicit isotope or a "
                "measured principal natural isotope."
            )
        elements.append(label)
        masses.append(float(selected.mass))
    return elements, masses


def research_scan(handoff_path: Path, directory: Path) -> dict[str, Any]:
    """Run authentic provider evaluations at rigid translated fragment geometries."""
    record, artifact, symbols, positions = _load_handoff(handoff_path)
    options = _scan_options(record["options"], len(symbols))
    import numpy as np
    from scipy.constants import physical_constants

    from cochem_torq.engines import pyscf_backend as provider

    if not scientific_metadata()["scientific_apis"]["research_scan"]["available"]:
        raise ValueError("The installed TORQ native scan producer is not available.")
    elements, nuclear_masses = _scan_nuclear_masses(symbols)
    masses = np.asarray(nuclear_masses)
    geometry = np.asarray(positions)
    a, b = options["fragments"]
    center_a = np.average(geometry[a], axis=0, weights=masses[a])
    center_b = np.average(geometry[b], axis=0, weights=masses[b])
    vector = center_b - center_a
    initial = float(np.linalg.norm(vector))
    if initial < 1e-8:
        raise ValueError(
            "Fragment mass centers coincide; a separation direction is required."
        )
    direction = vector / initial
    conversion = 1e-10 / physical_constants["Bohr radius"][0]
    planned = []
    for distance in options["distances_angstrom"]:
        shifted = geometry.copy()
        shifted[b] += (distance - initial) * direction
        pair = np.linalg.norm(shifted[:, None] - shifted[None, :], axis=2)
        np.fill_diagonal(pair, np.inf)
        if np.min(pair) < 0.1:
            raise ValueError("The scan places nuclei less than 0.1 angstrom apart.")
        planned.append((float(distance), shifted))
    points: list[dict[str, Any]] = []
    provider_path = Path(__file__).resolve()

    def snapshot() -> dict[str, Any]:
        published_points = list(points) + [
            {
                "coordinate_angstrom": distance,
                "geometry_angstrom": shifted.tolist(),
                "status": "not_run",
                "energy_hartree": None,
                "reason": "This planned point has no completed native evaluation.",
            }
            for distance, shifted in planned[len(points) :]
        ]
        status = (
            "completed"
            if all(point["status"] == "computed" for point in published_points)
            else "partial"
        )
        return {
            "schema_version": "cochem.module-operation/1",
            "module_id": "torq",
            "operation": "research_scan",
            "input_sha256": record["artifact"]["sha256"],
            "status": status,
            "provider_file": str(provider_path),
            "provider_sha256": hashlib.sha256(provider_path.read_bytes()).hexdigest(),
            "provider_distribution": "CoChem-TORQ",
            "provider_version": importlib.metadata.version("CoChem-TORQ"),
            "scan_relaxation_mode": "rigid_fragment_com_not_relaxed_barrier",
            "scope": (
                "Actual native electronic energies along a rigid "
                "two-fragment mass-COM separation coordinate; "
                "intramolecular geometries and orientation remain fixed. No"
                " relaxation, counterpoise, barrier/minimum verification or"
                " universal chemical-accuracy claim."
            ),
            "result": {
                "schema_version": "cochem.torq-rigid-scan/1",
                "scan_relaxation_mode": "rigid_fragment_com_not_relaxed_barrier",
                "points": published_points,
                "elements": elements,
                "nuclides": symbols,
                "method": options["method"],
                "fragments": options["fragments"],
                "electronic_state": {"charge": options["charge"], "multiplicity": 1},
                "initial_mass_com_separation_angstrom": initial,
                "masses_u": masses.tolist(),
                "mass_source": (
                    "dynamic_mendeleev_explicit_isotope_else_principal_isotope_mass"
                ),
                "mass_convention": "explicit_isotope_mass_else_principal_isotope_mass",
                "resources": {
                    "cores": options["cores"],
                    "memory_mb": options["memory_mb"],
                },
            },
        }

    for index, (distance, shifted) in enumerate(planned):
        point_directory = directory / f"scan-point-{index:03d}"
        native = None
        request = {
            "molecule": {
                "symbols": symbols,
                "geometry_bohr": (shifted * conversion).tolist(),
                "charge": options["charge"],
                "multiplicity": 1,
            },
            "method": options["method"],
            "properties": ["energy"],
            "settings": {
                "threads": options["cores"],
                "memory_mb": options["memory_mb"],
                "check_stability": True,
            },
        }
        try:
            native = provider.PySCFBackend().evaluate(request, point_directory)
            energy = native.get("energy_hartree")
            if (
                native.get("status") != "complete"
                or isinstance(energy, bool)
                or not isinstance(energy, (float, int))
                or not math.isfinite(energy)
            ):
                raise ValueError(
                    f"Native TORQ calculation did not complete: {native.get('errors')}"
                )
            result_path = point_directory / "result.json"
            points.append(
                {
                    "coordinate_angstrom": distance,
                    "geometry_angstrom": shifted.tolist(),
                    "status": "computed",
                    "energy_hartree": energy,
                    "result_path": str(result_path.relative_to(directory)),
                    "result_sha256": hashlib.sha256(
                        result_path.read_bytes()
                    ).hexdigest(),
                    "native_manifest_path": str(
                        Path(native["manifest_path"]).relative_to(directory)
                    ),
                    "native_manifest_sha256": native["manifest_sha256"],
                    "engine_version": native["engine_version"],
                }
            )
        except (ValueError, RuntimeError) as exc:
            failed = {
                "coordinate_angstrom": distance,
                "geometry_angstrom": shifted.tolist(),
                "status": "failed",
                "energy_hartree": None,
                "reason": str(exc),
            }
            result_path = point_directory / "result.json"
            if result_path.is_file():
                failed.update(
                    {
                        "result_path": str(result_path.relative_to(directory)),
                        "result_sha256": hashlib.sha256(
                            result_path.read_bytes()
                        ).hexdigest(),
                    }
                )
            if native is not None:
                failed.update(
                    {
                        "native_manifest_path": str(
                            Path(native["manifest_path"]).relative_to(directory)
                        ),
                        "native_manifest_sha256": native["manifest_sha256"],
                        "engine_version": native["engine_version"],
                    }
                )
            points.append(failed)
        _publish_json(directory / f"scan-progress-{index:03d}.json", snapshot())
    return snapshot()


def _restricted_scf_density(
    symbols: list[str],
    positions: list[list[float]],
    checked: dict[str, Any],
    directory: Path,
) -> tuple[Any, ...]:
    """Return authenticated native restricted orbitals and their original AO metric."""
    import numpy as np
    from pyscf import lib
    from scipy.constants import physical_constants

    from cochem_torq.engines import pyscf_backend as provider
    from cochem_torq.engines.diagnostics import verify_native_artifacts

    conversion = 1e-10 / physical_constants["Bohr radius"][0]
    native = provider.PySCFBackend().evaluate(
        {
            "molecule": {
                "symbols": symbols,
                "geometry_bohr": (np.asarray(positions) * conversion).tolist(),
                "charge": checked["charge"],
                "multiplicity": 1,
            },
            "method": checked["method"],
            "properties": ["energy"],
            "settings": {
                "threads": checked["cores"],
                "memory_mb": checked["memory_mb"],
                "check_stability": True,
            },
        },
        directory / "native-electronic",
    )
    if (
        native.get("status") != "complete"
        or native.get("scf", {}).get("converged") is not True
        or native.get("stability", {}).get("status") != "stable"
    ):
        raise ValueError(
            "Wiberg analysis requires a real converged and stable "
            "restricted SCF calculation."
        )
    native_directory = verify_native_artifacts(native)
    checkpoint = native_directory / "wavefunction.chk"
    molecule = lib.chkfile.load_mol(str(checkpoint))
    scf = lib.chkfile.load(str(checkpoint), "scf")
    coefficients, occupations = np.asarray(scf["mo_coeff"]), np.asarray(scf["mo_occ"])
    if (
        coefficients.shape != (molecule.nao_nr(), len(occupations))
        or np.iscomplexobj(coefficients)
        or np.iscomplexobj(occupations)
        or not np.isfinite(coefficients).all()
        or not np.isfinite(occupations).all()
        or not np.isin(occupations, [0.0, 2.0]).all()
        or abs(float(np.sum(occupations)) - molecule.nelectron) > 1e-8
        or molecule.spin != 0
        or not np.allclose(
            molecule.atom_coords(unit="Bohr"),
            native["geometry_bohr"],
            atol=1e-10,
            rtol=0,
        )
        or abs(float(scf["e_tot"]) - native["scf"]["energy_hartree"]) > 1e-8
    ):
        raise ValueError(
            "The native checkpoint differs from its retained restricted"
            " density identity, energy or geometry."
        )
    overlap = molecule.intor_symmetric("int1e_ovlp")
    eigenvalues, _ = np.linalg.eigh(overlap)
    if not np.isfinite(eigenvalues).all() or np.min(eigenvalues) <= 1e-10:
        raise ValueError(
            "Restricted density analysis requires a positive, numerically "
            "independent AO overlap basis."
        )
    if not np.allclose(
        coefficients.T @ overlap @ coefficients,
        np.eye(coefficients.shape[1]),
        rtol=0,
        atol=1e-7,
    ):
        raise ValueError(
            "The native restricted orbitals fail AO overlap normalization."
        )
    return native, checkpoint, molecule, coefficients, occupations, overlap


def wiberg_lowdin(handoff_path: Path, directory: Path) -> dict[str, Any]:
    """Compute named Löwdin-AO Wiberg indices from real density/overlap matrices."""
    record, _, symbols, positions = _load_handoff(handoff_path)
    options = record["options"]
    if not isinstance(options, dict) or set(options) - {
        "method",
        "charge",
        "multiplicity",
        "cores",
        "memory_mb",
    }:
        raise ValueError("Unsupported Wiberg analysis option.")
    # Reuse the exact checked model/state/resource contract without permitting
    # scan geometry fields in this independent operation.
    checked = _scan_options(
        {
            **options,
            "fragments": [[0], list(range(1, len(symbols)))],
            "distances_angstrom": [1.0],
        },
        len(symbols),
    )
    if checked["method"]["name"] == "mp2":
        raise ValueError(
            "A correlated MP2 density is not available in the retained "
            "restricted SCF checkpoint."
        )
    import numpy as np

    native, checkpoint, molecule, coefficients, occupations, overlap = (
        _restricted_scf_density(symbols, positions, checked, directory)
    )
    eigenvalues, eigenvectors = np.linalg.eigh(overlap)
    square_root = (eigenvectors * np.sqrt(eigenvalues)) @ eigenvectors.T
    density_ao = (coefficients * occupations) @ coefficients.T
    density_lowdin = square_root @ density_ao @ square_root
    if (
        not np.isfinite(density_lowdin).all()
        or not np.allclose(density_lowdin, density_lowdin.T, atol=1e-10, rtol=0)
        or abs(float(np.trace(density_lowdin)) - molecule.nelectron) > 1e-7
    ):
        raise ValueError(
            "The orthogonalized real density failed electron-count or "
            "symmetry validation."
        )
    slices = molecule.aoslice_by_atom()
    bonds, populations, charges = [], [], []
    for i, (_, _, begin, end) in enumerate(slices):
        population = float(np.trace(density_lowdin[begin:end, begin:end]))
        populations.append(population)
        charges.append(float(molecule.atom_charge(i)) - population)
        for j in range(i + 1, len(slices)):
            other_begin, other_end = slices[j][2:]
            value = float(np.sum(density_lowdin[begin:end, other_begin:other_end] ** 2))
            bonds.append({"atom_i": i, "atom_j": j, "value": value})
    if abs(math.fsum(charges) - checked["charge"]) > 1e-7:
        raise ValueError(
            "The Löwdin atomic charges do not conserve the requested total charge."
        )
    matrices = directory / "lowdin-density-overlap.npz"
    with matrices.open("xb") as stream:
        np.savez(
            stream,
            density_ao=density_ao,
            overlap_ao=overlap,
            density_lowdin=density_lowdin,
        )
    analysis = {
        "schema_version": "cochem.wiberg-lowdin/1",
        "analysis_kind": "wiberg_lowdin",
        "population_convention": "lowdin_orthogonalized_ao_not_nao_not_nbo",
        "atoms": symbols,
        "coordinates_angstrom": positions,
        "bonds": bonds,
        "charges_e": charges,
        "populations_e": populations,
        "method": checked["method"],
        "electronic_state": {"charge": checked["charge"], "multiplicity": 1},
        "definition": (
            "W_AB = sum_(mu in A,nu in B) (P_Lowdin[mu,nu])^2; P_Lowdin"
            " = S^(1/2) P_AO S^(1/2), spin-summed restricted density."
        ),
        "scope": (
            "Löwdin orthogonalized AO Wiberg indices and charges. These"
            " are not NAO-basis Wiberg indices or Natural Bond Orbital "
            "analysis."
        ),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "native_manifest_sha256": native["manifest_sha256"],
        "matrix_sha256": hashlib.sha256(matrices.read_bytes()).hexdigest(),
        "validation": {
            "electron_count": int(molecule.nelectron),
            "density_trace": float(np.trace(density_lowdin)),
            "charge_sum": math.fsum(charges),
            "minimum_overlap_eigenvalue": float(np.min(eigenvalues)),
        },
    }
    analysis_path = directory / "bond-analysis.json"
    _publish_json(analysis_path, analysis)
    provider_path = Path(__file__).resolve()
    return {
        "schema_version": "cochem.module-operation/1",
        "module_id": "torq",
        "operation": "wiberg_lowdin",
        "status": "completed",
        "input_sha256": record["artifact"]["sha256"],
        "provider_file": str(provider_path),
        "provider_sha256": hashlib.sha256(provider_path.read_bytes()).hexdigest(),
        "population_convention": analysis["population_convention"],
        "scope": analysis["scope"],
        "result": {
            **analysis,
            "analysis_path": analysis_path.name,
            "analysis_sha256": hashlib.sha256(analysis_path.read_bytes()).hexdigest(),
        },
    }


def _nao_atom_columns(molecule: Any) -> list[dict[str, Any]]:
    """Validate original atom/shell slots preserved by pinned PySCF NAO construction."""
    import numpy as np

    locations = np.asarray(molecule.ao_loc_nr())
    slices = np.asarray(molecule.aoslice_by_atom(locations))
    if (
        locations.shape != (molecule.nbas + 1,)
        or slices.shape != (molecule.natm, 4)
        or locations[0] != 0
        or locations[-1] != molecule.nao_nr()
        or not np.issubdtype(locations.dtype, np.integer)
        or not np.issubdtype(slices.dtype, np.integer)
        or np.any(np.diff(locations) <= 0)
    ):
        raise ValueError("The native spherical atom/shell partition is incomplete.")
    mapping, covered = [], []
    previous_shell = previous_column = 0
    for atom, (shell_begin, shell_end, begin, end) in enumerate(slices):
        shell_begin, shell_end, begin, end = map(
            int, (shell_begin, shell_end, begin, end)
        )
        if (
            shell_begin != previous_shell
            or begin != previous_column
            or not shell_begin < shell_end <= molecule.nbas
            or not begin < end <= molecule.nao_nr()
            or locations[shell_begin] != begin
            or locations[shell_end] != end
            or any(
                molecule.bas_atom(shell) != atom
                for shell in range(shell_begin, shell_end)
            )
        ):
            raise ValueError("The native NAO atom-column ownership is inconsistent.")
        columns = list(range(begin, end))
        covered.extend(columns)
        mapping.append(
            {
                "atom_index": atom,
                "element": molecule.atom_pure_symbol(atom),
                "columns": columns,
                "shell_indices": list(range(shell_begin, shell_end)),
            }
        )
        previous_shell, previous_column = shell_end, end
    if (
        previous_shell != molecule.nbas
        or previous_column != molecule.nao_nr()
        or covered != list(range(molecule.nao_nr()))
    ):
        raise ValueError(
            "Every native NAO column must belong to exactly one original atom."
        )
    return mapping


def _nao_transform(
    molecule: Any,
    coefficients: Any,
    occupations: Any,
    orbital_energies: Any,
    overlap: Any,
) -> tuple[Any, ...]:
    """Transform an authenticated real RHF density; no SCF or NPA is performed here.

    The caller retains the genuine native calculation and checks its exact tuple.
    This mathematical helper also permits separate split-valence algorithm checks;
    it does not admit those tuples through the public operation's preflight.
    """
    import numpy as np
    from pyscf import scf
    from pyscf.lo import nao

    before = _nao_algorithm_identity()
    count = molecule.nao_nr()
    if (
        molecule.cart is not False
        or bool(molecule.ecp)
        or bool(molecule._ecp)
        or any(molecule.atom_nelec_core(atom) != 0 for atom in range(molecule.natm))
        or any(
            molecule.atom_charge(atom) not in {1, 8} for atom in range(molecule.natm)
        )
        or molecule.spin != 0
        or molecule.nelectron <= 0
        or molecule.nelectron % 2
    ):
        raise ValueError(
            "NAO requires an actual all-electron spherical H/O "
            "closed-shell checkpoint without ghosts."
        )
    arrays = (coefficients, occupations, orbital_energies, overlap)
    if (
        any(np.iscomplexobj(value) or not np.isfinite(value).all() for value in arrays)
        or coefficients.shape != (count, count)
        or occupations.shape != (count,)
        or orbital_energies.shape != (count,)
        or overlap.shape != (count, count)
        or not np.isin(occupations, [0.0, 2.0]).all()
        or abs(float(np.sum(occupations)) - molecule.nelectron) > 1e-8
        or not np.allclose(
            coefficients.T @ overlap @ coefficients, np.eye(count), rtol=0, atol=1e-7
        )
        or not np.allclose(overlap, overlap.T, rtol=0, atol=1e-10)
        or float(np.min(np.linalg.eigvalsh(overlap))) <= 1e-10
    ):
        raise ValueError(
            "NAO requires complete finite normalized real native RHF "
            "orbitals and AO metric."
        )
    mapping = _nao_atom_columns(molecule)
    basis_before = json.dumps(molecule._basis, sort_keys=True, allow_nan=False)
    geometry_before = np.asarray(molecule.atom_coords(unit="Bohr")).copy()
    mean_field = scf.RHF(molecule)
    mean_field.mo_coeff, mean_field.mo_occ = coefficients, occupations
    mean_field.mo_energy = orbital_energies
    transform = np.asarray(nao.nao(molecule, mean_field, s=overlap, restore=True))
    if (
        transform.shape != (count, count)
        or np.iscomplexobj(transform)
        or not np.isfinite(transform).all()
    ):
        raise ValueError(
            "The genuine PySCF NAO producer returned an incomplete "
            "or non-real transform."
        )
    metric_residual = transform.T @ overlap @ transform - np.eye(count)
    if not np.allclose(metric_residual, 0, rtol=0, atol=1e-7):
        raise ValueError(
            "The genuine NAO transform failed the existing "
            "AO metric normalization guard."
        )
    density_ao = (coefficients * occupations) @ coefficients.T
    density_nao = transform.T @ overlap @ density_ao @ overlap @ transform
    occupied = transform.T @ overlap @ coefficients[:, occupations == 2.0]
    projector_density = 2 * occupied @ occupied.T
    trace = float(np.trace(density_nao))
    if (
        not np.isfinite(density_nao).all()
        or not np.allclose(density_nao, density_nao.T, rtol=0, atol=1e-10)
        or abs(trace - molecule.nelectron) > 1e-7
        or abs(float(np.trace(density_ao @ overlap)) - molecule.nelectron) > 1e-7
    ):
        raise ValueError(
            "The real NAO density failed symmetry or electron-count validation."
        )
    bonds, populations = [], []
    for atom, entry in enumerate(mapping):
        columns = entry["columns"]
        populations.append(float(np.trace(density_nao[np.ix_(columns, columns)])))
        for other in range(atom + 1, len(mapping)):
            block = density_nao[np.ix_(columns, mapping[other]["columns"])]
            value = float(np.sum(block**2))
            if not math.isfinite(value) or value < 0:
                raise ValueError("A NAO pair descriptor is nonfinite or negative.")
            bonds.append({"atom_i": atom, "atom_j": other, "value": value})
    charge_sum = math.fsum(
        float(molecule.atom_charge(atom)) - value
        for atom, value in enumerate(populations)
    )
    if abs(charge_sum - molecule.charge) > 1e-7:
        raise ValueError(
            "The internal NAO atom partition does not conserve total charge."
        )
    after_overlap = molecule.intor_symmetric("int1e_ovlp")
    if (
        _nao_algorithm_identity() != before
        or _nao_atom_columns(molecule) != mapping
        or json.dumps(molecule._basis, sort_keys=True, allow_nan=False) != basis_before
        or not np.array_equal(molecule.atom_coords(unit="Bohr"), geometry_before)
        or not np.array_equal(after_overlap, overlap)
    ):
        raise ValueError(
            "The actual NAO algorithm, configuration, basis or geometry "
            "changed during analysis."
        )
    eigenvalues = np.linalg.eigvalsh(density_nao)
    validation = {
        "electron_count": int(molecule.nelectron),
        "density_trace": trace,
        "charge_sum_internal": charge_sum,
        "metric_max_abs_residual": float(np.max(np.abs(metric_residual))),
        "metric_norm_residual": float(np.linalg.norm(metric_residual)),
        "upstream_orthogonality_warning_threshold": 1e-9,
        "final_metric_exceeds_upstream_warning_threshold": (
            float(np.linalg.norm(metric_residual)) > 1e-9
        ),
        "density_symmetry_max_abs_residual": float(
            np.max(np.abs(density_nao - density_nao.T))
        ),
        "idempotency_max_abs_residual_diagnostic": float(
            np.max(np.abs(density_nao @ density_nao - 2 * density_nao))
        ),
        "backtransform_max_abs_residual_diagnostic": float(
            np.max(np.abs(transform @ density_nao @ transform.T - density_ao))
        ),
        "occupied_projector_max_abs_residual_diagnostic": float(
            np.max(np.abs(density_nao - projector_density))
        ),
        "density_eigenvalue_min_diagnostic": float(np.min(eigenvalues)),
        "density_eigenvalue_max_diagnostic": float(np.max(eigenvalues)),
        "minimum_overlap_eigenvalue": float(np.min(np.linalg.eigvalsh(overlap))),
        "diagnostic_cutoffs": None,
    }
    return transform, density_ao, density_nao, mapping, bonds, validation, before


def _nao_checkpoint_binding(
    native: dict[str, Any],
    checkpoint: Path,
    molecule: Any,
    checked: dict[str, Any],
    symbols: list[str],
) -> tuple[Any, str]:
    """Bind checkpoint energy/basis to native and requested identities."""
    import numpy as np
    from pyscf import gto, lib

    data = lib.chkfile.load(str(checkpoint), "scf")
    energy = data.get("e_tot")
    native_energy = native.get("scf", {}).get("energy_hartree")
    numeric = (int, float, np.integer, np.floating)
    if (
        isinstance(energy, (bool, np.bool_))
        or not isinstance(energy, numeric)
        or not math.isfinite(float(energy))
        or isinstance(native_energy, (bool, np.bool_))
        or not isinstance(native_energy, numeric)
        or not math.isfinite(float(native_energy))
        or abs(float(energy) - float(native_energy)) > 1e-8
    ):
        raise ValueError(
            "The NAO checkpoint requires a finite real energy matching "
            "the actual native result."
        )
    basis_file = checkpoint.parent / "basis-definition.json"
    basis_digest = hashlib.sha256(basis_file.read_bytes()).hexdigest()
    retained_basis = json.loads(basis_file.read_bytes())
    requested_source = checked["method"]["basis"]
    if requested_source == "sto-3g":
        identity = _nao_algorithm_identity()
        requested_source = identity["source_files"]["gto/basis/sto-3g.dat"]["path"]
    requested_basis = {
        symbol: gto.basis.load(requested_source, symbol)
        for symbol in dict.fromkeys(symbols)
    }

    def canonical(value: Any) -> str:
        return json.dumps(value, sort_keys=True, allow_nan=False)

    if (
        basis_digest != native.get("basis_definition_sha256")
        or canonical(molecule._basis) != canonical(retained_basis)
        or canonical(retained_basis) != canonical(requested_basis)
    ):
        raise ValueError(
            "The actual NAO checkpoint basis differs from its native "
            "or requested basis definition."
        )
    return np.asarray(data.get("mo_energy")), basis_digest


def wiberg_nao(handoff_path: Path, directory: Path) -> dict[str, Any]:
    """Produce only named NAO-basis pair descriptors from genuine native RHF."""
    from cochem_torq.engines.pyscf_backend import _environment

    record, _, symbols, positions = _load_handoff(handoff_path)
    checked = _nao_options(record["options"], symbols)
    source_before, algorithm_before = _source_digest(), _nao_algorithm_identity()
    phase = directory / "nao-runtime"
    phase.mkdir()
    # The nested native SCF context restores to this same requested allocation;
    # all later AO integrals/NAO transforms remain scoped and every exit restores
    # the caller's previous PySCF thread/scratch state. BLAS remains the owning
    # worker process allocation, not an invented OS-level memory/thread limit.
    with _environment({"threads": checked["cores"]}, phase):
        return _wiberg_nao_checked(
            record,
            symbols,
            positions,
            checked,
            directory,
            source_before,
            algorithm_before,
        )


def _wiberg_nao_checked(
    record: dict[str, Any],
    symbols: list[str],
    positions: list[list[float]],
    checked: dict[str, Any],
    directory: Path,
    source_before: str,
    algorithm_before: dict[str, Any],
) -> dict[str, Any]:
    """Execute the already-admitted operation inside its actual resource context."""
    import numpy as np
    from pyscf import lib
    from scipy.constants import physical_constants

    from cochem_torq.engines.diagnostics import verify_native_artifacts

    native, checkpoint, molecule, coefficients, occupations, overlap = (
        _restricted_scf_density(symbols, positions, checked, directory)
    )
    if (
        native.get("engine") != "PySCF"
        or native.get("engine_version") != "2.14.0"
        or native.get("platform", {}).get("system") != "Linux"
        or native.get("units", {}).get("geometry") != "bohr"
        or native.get("method")
        != {
            "name": "hf",
            "basis": "sto-3g",
            "reference": "restricted",
            "dispersion": None,
            "frozen_core": False,
            "density_fitting": False,
        }
        or molecule.charge != 0
        or [molecule.atom_pure_symbol(atom) for atom in range(molecule.natm)] != symbols
        or not np.allclose(
            molecule.atom_coords(unit="Bohr"),
            np.asarray(positions) * (1e-10 / physical_constants["Bohr radius"][0]),
            rtol=0,
            atol=1e-10,
        )
    ):
        raise ValueError(
            "The actual native NAO tuple differs from the explicitly requested profile."
        )
    checkpoint_before = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    orbital_energies, basis_digest = _nao_checkpoint_binding(
        native, checkpoint, molecule, checked, symbols
    )
    transform, density_ao, density_nao, mapping, bonds, validation, algorithm = (
        _nao_transform(molecule, coefficients, occupations, orbital_energies, overlap)
    )
    validation["requested_cpu_cores"] = checked["cores"]
    validation["pyscf_threads_during_nao"] = int(lib.num_threads())
    if validation["pyscf_threads_during_nao"] != checked["cores"]:
        raise ValueError("The actual NAO phase differs from its CPU allocation.")
    verify_native_artifacts(native)
    after_energies, after_basis = _nao_checkpoint_binding(
        native, checkpoint, molecule, checked, symbols
    )
    if (
        algorithm != algorithm_before
        or _source_digest() != source_before
        or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != checkpoint_before
        or basis_digest != after_basis
        or not np.array_equal(orbital_energies, after_energies)
    ):
        raise ValueError(
            "The complete owning NAO producer source changed during execution."
        )
    matrices = directory / "nao-density-transform.npz"
    with matrices.open("xb") as stream:
        np.savez(
            stream,
            density_ao=density_ao,
            overlap_ao=overlap,
            density_nao=density_nao,
            coefficients_nao=transform,
            coefficients_mo=coefficients,
            occupations=occupations,
            orbital_energies_hartree=orbital_energies,
        )
    analysis = {
        "schema_version": "cochem.wiberg-nao/1",
        "analysis_kind": "wiberg_nao",
        "population_convention": (
            "pyscf_natural_ao_wiberg_pair_descriptors_not_lowdin_not_npa_not_nbo"
        ),
        "profile": _NAO_PROFILE,
        "engine": "pyscf",
        "engine_version": "2.14.0",
        "algorithm": algorithm,
        "atoms": symbols,
        "coordinates_angstrom": positions,
        "atom_column_indices": mapping,
        "bonds": bonds,
        "method": checked["method"],
        "electronic_state": {"charge": 0, "multiplicity": 1},
        "definition": (
            "P_NAO=C_NAO.T S D_AO S C_NAO; W_AB=sum(P_NAO[i,j]^2), real "
            "spin-summed RHF density and assigned atom-column blocks."
        ),
        "scope": (
            "Experimental H/O-only PySCF natural-AO Wiberg pair descriptors; "
            "not NPA, full NBO, E(2), bond classification, carbon/organic "
            "readiness or chemical-accuracy qualification."
        ),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "basis_definition_sha256": basis_digest,
        "native_manifest_sha256": native["manifest_sha256"],
        "matrix_sha256": hashlib.sha256(matrices.read_bytes()).hexdigest(),
        "validation": validation,
    }
    target = directory / "bond-analysis.json"
    _publish_json(target, analysis)
    return {
        "schema_version": "cochem.module-operation/1",
        "module_id": "torq",
        "operation": "wiberg_nao",
        "status": "completed",
        "input_sha256": record["artifact"]["sha256"],
        "provider_file": str(Path(__file__).resolve()),
        "provider_sha256": source_before,
        "population_convention": analysis["population_convention"],
        "scope": analysis["scope"],
        "result": {
            **analysis,
            "analysis_path": target.name,
            "analysis_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        },
    }


def execute_handoff(
    *,
    handoff_path: str | Path,
    output_directory: str | Path,
    registry: str | Path | None = None,
) -> dict[str, Any]:
    """Execute the exact immutable BASE request in an externally bounded worker.

    BASE owns process lifetime/cancellation and total resource authority. This
    provider enforces molecular, point, thread and memory bounds; it never reads
    credentials or treats the optional BASE registry as electronic-engine proof.
    """
    path = Path(handoff_path)
    record, artifact, _, _ = _load_handoff(path)
    handoff_digest = hashlib.sha256(path.read_bytes()).hexdigest()
    source_digest = _source_digest()
    directory = Path(output_directory)
    if directory.is_symlink() or directory.resolve() == path.parent.resolve():
        raise ValueError("Scientific outputs require a separate nonsymlink workspace.")
    directory.mkdir(parents=True, exist_ok=True)
    operation = record["operation"]
    metadata = scientific_metadata()
    definition = metadata["scientific_apis"][operation]
    if not definition["available"]:
        payload = {
            "schema_version": "cochem.module-operation/1",
            "module_id": "torq",
            "operation": operation,
            "input_sha256": record["artifact"]["sha256"],
            "status": "unavailable",
            "scope": definition["scope"],
            "reason": definition["reason"],
            "result": None,
        }
    elif operation == "geometry_analysis":
        if record.get("options") != {}:
            raise ValueError(
                "Supplied-geometry analysis accepts no scientific options."
            )
        payload = analyze(artifact)
    elif operation == "research_scan":
        payload = research_scan(path, directory)
    elif operation == "wiberg_lowdin":
        payload = wiberg_lowdin(path, directory)
    elif operation == "wiberg_nao":
        payload = wiberg_nao(path, directory)
    else:
        raise ValueError("No qualified scientific dispatch exists for this operation.")
    if (
        _load_handoff(path)[0] != record
        or hashlib.sha256(path.read_bytes()).hexdigest() != handoff_digest
        or _source_digest() != source_digest
    ):
        raise ValueError(
            "Scientific input or provider source changed during execution."
        )
    payload.update(
        {
            "provider_file": str(Path(__file__).resolve()),
            "provider_sha256": source_digest,
            "provider_distribution": "CoChem-TORQ",
            "provider_version": importlib.metadata.version("CoChem-TORQ"),
            "handoff_sha256": handoff_digest,
        }
    )
    json.dumps(payload, allow_nan=False)
    return payload
