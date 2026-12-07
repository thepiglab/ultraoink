"""Zero-leakage patient-disjoint and content-fingerprint-audited split engine.

Hard invariants enforced before any experiment can start:
  1. Every scan belonging to the same canonical patient ID lands in the exact same split.
  2. Any scans across ANY cohorts sharing the same 3D `anatomy_hash` (exact/duplicate volumes)
     are merged via Union-Find into a single patient cluster BEFORE splitting.
  3. Splits are stratified by (cohort, total_vent_ml quartile) so small, normal, and dilated
     ventricles appear in identical proportions across train / val / locked_test.
  4. `locked_test` is strictly quarantined; training and validation loaders refuse `locked_test`
     unless explicit locked-test auditing mode is enabled.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _stable_hash(key: str, seed: int = 20261206) -> float:
    h = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    val = int.from_bytes(h[:8], "big")
    return val / float(1 << 64)


def build_zero_leakage_splits(
    records: list[dict[str, Any]],
    val_frac: float = 0.125,
    test_frac: float = 0.125,
    seed: int = 20261206,
    external_test_cohorts: set[str] | None = None,
) -> dict[str, Any]:
    """Assign each record a split in {'train', 'val', 'locked_test'} with zero patient
    or content-hash leakage.

    Each record must contain:
      - `cohort`: str
      - `patient_id`: str (canonical per-cohort patient ID)
      - `anatomy_hash`: str (from ultraoink-vol or perceptual hash)
      - `total_vent_ml`: float
    """
    external_test_cohorts = external_test_cohorts or set()
    n = len(records)
    if n == 0:
        raise ValueError("Cannot build splits from empty record list.")

    uf = _UnionFind(n)
    by_patient: dict[tuple[str, str], int] = {}
    by_hash: dict[str, int] = {}

    duplicate_hash_merges = 0
    for idx, rec in enumerate(records):
        pkey = (str(rec["cohort"]), str(rec["patient_id"]))
        if pkey in by_patient:
            uf.union(idx, by_patient[pkey])
        else:
            by_patient[pkey] = idx

        ahash = str(rec.get("anatomy_hash", "")).strip()
        if ahash and ahash != "0000000000000000":
            if ahash in by_hash:
                prev = by_hash[ahash]
                if uf.find(idx) != uf.find(prev):
                    duplicate_hash_merges += 1
                uf.union(idx, prev)
            else:
                by_hash[ahash] = idx

    # Group indices into disjoint patient/anatomy clusters
    clusters: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        clusters[uf.find(idx)].append(idx)

    # Stratify clusters by primary cohort and mean total ventricle volume quartile
    cohort_clusters: dict[str, list[tuple[int, float, str]]] = defaultdict(list)
    for root, idxs in clusters.items():
        cohorts = sorted({str(records[i]["cohort"]) for i in idxs})
        primary_cohort = cohorts[0]
        mean_vol = sum(float(records[i].get("total_vent_ml", 0.0)) for i in idxs) / len(idxs)
        cluster_key = "|".join(sorted({f"{records[i]['cohort']}:{records[i]['patient_id']}" for i in idxs}))
        cohort_clusters[primary_cohort].append((root, mean_vol, cluster_key))

    cluster_split: dict[int, str] = {}
    for cohort, clist in sorted(cohort_clusters.items()):
        if cohort in external_test_cohorts:
            for root, _, _ in clist:
                cluster_split[root] = "locked_test"
            continue

        # Sort by volume to form 4 volume quartiles, then deterministically hash within each quartile
        clist.sort(key=lambda t: (t[1], t[2]))
        m = len(clist)
        n_bins = 4 if m >= 16 else (2 if m >= 6 else 1)
        for b in range(n_bins):
            lo = (b * m) // n_bins
            hi = ((b + 1) * m) // n_bins
            bin_items = list(clist[lo:hi])
            bin_items.sort(key=lambda t: _stable_hash(t[2], seed))
            nb = len(bin_items)
            n_test = max(1, round(nb * test_frac)) if nb >= 4 else 0
            n_val = max(1, round(nb * val_frac)) if nb >= 3 else 0
            for j, (root, _, _) in enumerate(bin_items):
                if j < n_test:
                    cluster_split[root] = "locked_test"
                elif j < n_test + n_val:
                    cluster_split[root] = "val"
                else:
                    cluster_split[root] = "train"

    assigned = []
    for idx, rec in enumerate(records):
        root = uf.find(idx)
        out = dict(rec)
        out["cluster_id"] = int(root)
        out["split"] = cluster_split[root]
        assigned.append(out)

    audit = audit_splits(assigned)
    return {
        "seed": seed,
        "val_frac": val_frac,
        "test_frac": test_frac,
        "duplicate_hash_merges": duplicate_hash_merges,
        "audit": audit,
        "records": assigned,
    }


def audit_splits(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Cryptographically verify zero patient-ID and zero anatomy-hash overlap across splits."""
    split_patients: dict[str, set[tuple[str, str]]] = defaultdict(set)
    split_hashes: dict[str, set[str]] = defaultdict(set)
    split_counts: dict[str, int] = defaultdict(int)
    cohort_split_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for rec in records:
        sp = str(rec["split"])
        coh = str(rec["cohort"])
        pid = str(rec["patient_id"])
        ahash = str(rec.get("anatomy_hash", "")).strip()
        split_counts[sp] += 1
        cohort_split_counts[coh][sp] += 1
        split_patients[sp].add((coh, pid))
        if ahash and ahash != "0000000000000000":
            split_hashes[sp].add(ahash)

    pairs = [("train", "val"), ("train", "locked_test"), ("val", "locked_test")]
    patient_overlaps = {}
    hash_overlaps = {}
    for a, b in pairs:
        po = len(split_patients[a] & split_patients[b])
        ho = len(split_hashes[a] & split_hashes[b])
        patient_overlaps[f"{a}_vs_{b}"] = po
        hash_overlaps[f"{a}_vs_{b}"] = ho
        if po > 0 or ho > 0:
            raise AssertionError(
                f"DATA LEAKAGE DETECTED between {a} and {b}: patient_overlaps={po}, hash_overlaps={ho}"
            )

    return {
        "passed": True,
        "split_counts": dict(split_counts),
        "cohort_split_counts": {k: dict(v) for k, v in sorted(cohort_split_counts.items())},
        "patient_overlaps": patient_overlaps,
        "hash_overlaps": hash_overlaps,
    }


def save_split_manifest(manifest: dict[str, Any], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def load_split_manifest(path: str | Path, split: str, allow_locked_test: bool = False) -> list[dict[str, Any]]:
    if split == "locked_test" and not allow_locked_test:
        raise PermissionError(
            "Refusing to load 'locked_test' without allow_locked_test=True. "
            "Fit and select models strictly on 'train' and 'val'."
        )
    with Path(path).open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    audit_splits(manifest["records"])
    return [r for r in manifest["records"] if r["split"] == split]
