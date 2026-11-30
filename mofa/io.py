from pathlib import Path
import hashlib
import json
import numpy as np

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def _mofa_input_sha256(path: Path) -> str:
    """Hash DNS-relevant physical input, not the volatile MoFA archive metadata.

    The MoFA file also contains runtime timings, closures, plotting products,
    and ZIP packaging details. Changing those does not change the DNS problem.
    """
    keys = (
        "module_version", "case_tag", "case", "grid", "flow_sha256",
        "geometry_sha256", "averaging_region_width_d0", "Pe_B", "Pe_f",
        "Pe_s", "epsilon", "omega", "epsilon0", "C_B", "k_B",
        "C_G", "k_G", "Lambda_C", "Lambda_K", "Theta_T",
        "thermal_contact_mode", "Bi_Gamma", "contact_area_factor",
        "fluid_inlet_boundary", "solid_inlet_boundary", "inlet_channel_scales",
        "pulse_kind", "pulse_clock", "inlet_duration_D",
        "inlet_duration_crossings", "observation_crossings", "mean_ux",
    )
    array_keys = (
        "t_save", "f_history", "selected_idx", "region", "state_volume",
        "state_index", "state_phase", "state_region",
    )
    digest = hashlib.sha256()
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(z["metadata_json"].item())
        data = {key: meta[key] for key in keys}
        digest.update(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                 allow_nan=False).encode("utf-8"))
        for key in array_keys:
            arr = np.ascontiguousarray(z[key])
            digest.update(key.encode("utf-8") + b"\0")
            digest.update(arr.dtype.str.encode("ascii"))
            digest.update(np.asarray(arr.shape, dtype=np.int64).tobytes())
            digest.update(arr.tobytes())
    return digest.hexdigest()
