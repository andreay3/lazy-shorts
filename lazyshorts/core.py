"""Config, profile and paths. Call `init(profile)` once; other modules read the state from here."""
import copy
import os
from pathlib import Path

import yaml

PROFILE = None
SORT_VAR = "dtc"   # "dtc" (default) or "turnover": the level variable for Parts 1-2
CFG = PCFG = None
ROOT = RAW = OUT = FIG = TAB = EVENTS_PATH = None


def deep_merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def init(profile="pilot", root=None, sort_var=None):
    """Load config.yaml, apply the profile, create the output folders.
    sort_var: argument > env LAZY_SORT_VAR > config.yaml sort_var > "dtc"."""
    global PROFILE, SORT_VAR, CFG, PCFG, ROOT, RAW, OUT, FIG, TAB, EVENTS_PATH
    ROOT = Path(root) if root else Path.cwd()
    assert (ROOT / "config.yaml").exists(), "Run from the project folder (where config.yaml lives)."
    raw_cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    local = ROOT / "config.local.yaml"  # gitignored overrides (SEC User-Agent with contact email)
    if local.exists():
        raw_cfg = deep_merge(raw_cfg, yaml.safe_load(open(local, encoding="utf-8")) or {})
    if os.environ.get("SEC_USER_AGENT"):
        raw_cfg["sec"]["user_agent"] = os.environ["SEC_USER_AGENT"]
    assert profile in raw_cfg["profiles"], f"unknown profile {profile}"
    PROFILE = profile
    PCFG = raw_cfg["profiles"][profile]
    CFG = deep_merge({k: v for k, v in raw_cfg.items() if k != "profiles"}, {"tree": PCFG.get("tree", {})})
    assert CFG["sec"]["user_agent"] and "@" in CFG["sec"]["user_agent"], "Set the SEC User-Agent in config.local.yaml or SEC_USER_AGENT"

    RAW = ROOT / "data" / "raw"
    for sub in ["sec/submissions", "sec/shares", "finra", "prices", "yf_info", "yf_screen"]:
        (RAW / sub).mkdir(parents=True, exist_ok=True)
    (ROOT / "config").mkdir(exist_ok=True)
    SORT_VAR = sort_var or os.environ.get("LAZY_SORT_VAR") or CFG.get("sort_var") or "dtc"
    assert SORT_VAR in ("dtc", "turnover"), f"unknown sort_var {SORT_VAR}"
    OUT = ROOT / "output" if profile == "full" else ROOT / "output" / profile
    if SORT_VAR != "dtc":   # own folder so the DTC outputs are never overwritten
        OUT = OUT / SORT_VAR
    FIG, TAB = OUT / "figures", OUT / "tables"
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    EVENTS_PATH = ROOT / "data" / f"events_{profile}.parquet"
    print(f"profile: {profile} | sort_var: {SORT_VAR} | outputs -> {OUT.relative_to(ROOT)}")
    _register_magics()



def _register_magics():
    """`%%dtc_only` cell magic: runs the cell only when sort_var = "dtc" (the decision tree, Part 3)."""
    try:
        from IPython import get_ipython
    except ImportError:
        return
    ip = get_ipython()
    if ip is None:
        return

    def dtc_only(line, cell):
        if SORT_VAR != "dtc":
            print(f"Skipped (sort_var = {SORT_VAR!r}): the decision tree runs only in the DTC run.")
            return
        ip.run_cell(cell).raise_error()

    ip.register_magic_function(dtc_only, magic_kind="cell")
