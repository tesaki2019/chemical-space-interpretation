"""Retrieve structure-bearing MoleculeNet source files with provenance.

Run with Python 3. No standardization, filtering or sampling is performed here.
Downloaded source files remain byte-for-byte unchanged. The eligible dataset
universe is the 17 collections in the original MoleculeNet benchmark.
"""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import gzip
import hashlib
import json
import io
from pathlib import Path
import tarfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/"
SPECS = [
    ("BBBP", "bbbp", "BBBP.csv", "smiles", "name", "bbbp_datasets.py"),
    ("BACE", "bace", "bace.csv", "mol", "CID", "bace_datasets.py"),
    ("ClinTox", "clintox", "clintox.csv.gz", "smiles", None, "clintox_datasets.py"),
    ("SIDER", "sider", "sider.csv.gz", "smiles", None, "sider_datasets.py"),
    ("Tox21", "tox21", "tox21.csv.gz", "smiles", "mol_id", "tox21_datasets.py"),
    ("ToxCast", "toxcast", "toxcast_data.csv.gz", "smiles", None, "toxcast_datasets.py"),
    ("ESOL", "esol", "delaney-processed.csv", "smiles", "Compound ID", "delaney_datasets.py"),
    ("FreeSolv", "freesolv", "SAMPL.csv", "smiles", "iupac", "sampl_datasets.py"),
    ("Lipophilicity", "lipophilicity", "Lipophilicity.csv", "smiles", "CMPD_CHEMBLID", "lipo_datasets.py"),
    ("HIV", "hiv", "HIV.csv", "smiles", None, "hiv_datasets.py"),
    ("MUV", "muv", "muv.csv.gz", "smiles", "mol_id", "muv_datasets.py"),
    ("PCBA", "pcba", "pcba.csv.gz", "smiles", "mol_id", "pcba_datasets.py"),
    ("QM7", "qm7", "qm7.csv", "smiles", None, "qm7_datasets.py"),
    ("QM8", "qm8", "qm8.csv", "smiles", None, "qm8_datasets.py"),
    ("QM9", "qm9", "qm9.csv", "smiles", "mol_id", "qm9_datasets.py"),
]
LOADER_BASE = "https://raw.githubusercontent.com/deepchem/deepchem/master/deepchem/molnet/load_function/"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url, destination, max_bytes=500_000_000):
    """Bounded streaming download, atomic rename; public GET requests only."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    request = urllib.request.Request(url, headers={"User-Agent": "MoleculeNet-chemical-space-study/1.0"})
    with urllib.request.urlopen(request, timeout=45) as response:
        length = response.headers.get("Content-Length")
        if length is not None and int(length) > max_bytes:
            raise ValueError(f"Refusing file of {length} bytes (limit {max_bytes})")
        total = 0
        with temporary.open("wb") as output:
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(f"Download exceeded {max_bytes} bytes")
                output.write(chunk)
        response_meta = {"final_url": response.url, "content_type": response.headers.get("Content-Type"),
                         "last_modified": response.headers.get("Last-Modified"), "etag": response.headers.get("ETag")}
    temporary.replace(destination)
    return response_meta


def inspect_csv(path, smiles_column, id_column):
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = list(reader.fieldnames or [])
        if smiles_column not in columns:
            options = [c for c in columns if c.lower() in ["smiles", "mol"]]
            if len(options) != 1:
                raise ValueError(f"No unique structure column; columns={columns}")
            smiles_column = options[0]
        rows, empty = 0, 0
        for row in reader:
            rows += 1
            empty += not bool((row.get(smiles_column) or "").strip())
    if id_column not in columns:
        id_column = None
    return {"raw_rows": rows, "empty_structure_rows": empty, "columns": columns,
            "smiles_column": smiles_column, "id_column": id_column,
            "structure_format": "csv.gz" if path.name.endswith(".gz") else "csv"}


def acquire(spec, refresh=False, *, root=ROOT):
    name, slug, filename, smiles_column, id_column, loader = spec
    if slug == "qm7":
        return acquire_qm7_sdf(refresh=refresh, root=root)
    path = root / "data/raw" / slug / filename
    meta_path = root / "data/metadata" / (slug + "_acquisition.json")
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    if not refresh and path.exists() and meta_path.exists():
        existing = json.loads(meta_path.read_text())
        if existing.get("status") == "available" and existing.get("sha256") == sha256(path):
            print(f"{name}: reuse verified {existing['raw_rows']} source rows", flush=True)
            return existing
    url = BASE + filename
    record = {"name": name, "slug": slug, "status": "pending", "raw_path": str(path.relative_to(root)),
              "structure_path": str(path.relative_to(root)), "source_urls": [url],
              "loader_source_url": LOADER_BASE + loader,
              "transformations": "None: raw source CSV retained unchanged.",
              "notes": [], "retrieved_at": None}
    errors = []
    # Both endpoint forms address the same public DeepChem S3 bucket.
    for endpoint in [url, url.replace("s3-us-west-1", "s3.us-west-1")]:
        try:
            record.update(download(endpoint, path))
            record.update(inspect_csv(path, smiles_column, id_column))
            record.update(status="available", retrieved_at=utc_now(), sha256=sha256(path),
                          size_bytes=path.stat().st_size, download_url=endpoint)
            break
        except Exception as error:
            errors.append({"url": endpoint, "error": f"{type(error).__name__}: {error}", "at": utc_now()})
    if record["status"] != "available":
        record["status"] = "unavailable"
    record["attempts"] = errors
    meta_path.write_text(json.dumps(record, ensure_ascii=False, indent=2))
    print(f"{name}: {record['status']} rows={record.get('raw_rows')} bytes={record.get('size_bytes')}", flush=True)
    return record


def acquire_qm7_sdf(refresh=False, *, root=ROOT):
    """Use the current corrected QM7 SDF, keeping failed records in the index."""
    from rdkit import Chem, RDLogger, rdBase
    RDLogger.DisableLog("rdApp.warning")
    RDLogger.DisableLog("rdApp.error")
    url = "https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/gdb7_v2.tar.gz"
    path = root / "data/raw/qm7/gdb7_v2.tar.gz"
    out = root / "data/raw/qm7/qm7_sdf_smiles.csv"
    meta_path = root / "data/metadata/qm7_acquisition.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    if not refresh and meta_path.exists() and out.exists() and path.exists():
        old = json.loads(meta_path.read_text())
        if old.get("conversion_protocol") == "qm7-corrected-v2-sdf-v1" and old.get("status") == "available":
            if sha256(path) == old.get("sha256") and sha256(out) == old.get("structure_sha256"):
                print(f"QM7: reuse corrected SDF with {old['raw_rows']} source records", flush=True)
                return old
    record = {"name": "QM7", "slug": "qm7", "status": "pending",
              "raw_path": str(path.relative_to(root)), "structure_path": str(out.relative_to(root)),
              "structure_format": "csv", "smiles_column": "smiles", "id_column": "molecule_id",
              "source_urls": [url], "download_url": url,
              "loader_source_url": LOADER_BASE + "qm7_datasets.py",
              "conversion_protocol": "qm7-corrected-v2-sdf-v1", "conversion_rdkit_version": rdBase.rdkitVersion,
              "notes": ["Current DeepChem gdb7_v2 SDF release, corrected on 7 January 2026, is the primary input.",
                        "The previously available DeepChem qm7.csv contains 6834 records and is a different processed snapshot; that CSV is not the primary study input.",
                        "Every SDF record is retained in the conversion index, including failed conversions as empty SMILES. No post-conversion molecular standardization or deduplication is applied here."],
              "transformations": "Each source SDF converted to isomeric SMILES with RDKit sanitization and hydrogen removal; failed records retained with conversion_status=sdf_parse_failed."}
    try:
        if refresh or not path.exists():
            record.update(download(url, path))
        record["retrieved_at"] = utc_now()
        with tarfile.open(path, "r:gz") as archive:
            member = next(m for m in archive if m.isfile() and m.name.endswith(".sdf"))
            raw = archive.extractfile(member).read()
            record["sdf_member"] = member.name
        blocks = raw.decode("utf-8").split("$$$$")
        blocks = [b for b in blocks if b.strip()]
        molecules = list(Chem.ForwardSDMolSupplier(io.BytesIO(raw), sanitize=True, removeHs=True))
        if len(blocks) != len(molecules):
            raise ValueError(f"Source records and supplier outputs differ: {len(blocks)} vs {len(molecules)}")
        rows = []
        for i, (block, molecule) in enumerate(zip(blocks, molecules)):
            source_name = block.strip("\r\n").splitlines()[0].strip()
            smiles = Chem.MolToSmiles(molecule, isomericSmiles=True) if molecule is not None else ""
            rows.append({"source_record": i, "molecule_id": source_name or str(i), "smiles": smiles,
                         "conversion_status": "ok" if smiles else "sdf_parse_failed"})
        with out.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["source_record", "molecule_id", "smiles", "conversion_status"])
            writer.writeheader()
            writer.writerows(rows)
        record.update(status="available", sha256=sha256(path), size_bytes=path.stat().st_size,
                      raw_rows=len(rows), empty_structure_rows=sum(not r["smiles"] for r in rows),
                      structure_sha256=sha256(out), structure_size_bytes=out.stat().st_size)
    except Exception as error:
        record.update(status="unavailable", error=f"{type(error).__name__}: {error}")
    temporary = meta_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2))
    temporary.replace(meta_path)
    print(f"QM7 corrected SDF: {record['status']} rows={record.get('raw_rows')} conversion_failures={record.get('empty_structure_rows')}", flush=True)
    return record


def save_manifest(records, *, root=ROOT):
    metadata = root / "data/metadata"
    metadata.mkdir(parents=True, exist_ok=True)
    # Preserve supplementary records generated after the initial CSV retrieval.
    known = {r["slug"] for r in records}
    for slug in ["qm7b", "pdbbind"]:
        p = metadata / (slug + "_acquisition.json")
        if p.exists() and slug not in known:
            records.append(json.loads(p.read_text()))
    order = {row[1]: i for i, row in enumerate(SPECS)} | {"qm7b": 15, "pdbbind": 16}
    records.sort(key=lambda r: order.get(r["slug"], 100))
    result = {"universe": "17 datasets in the original MoleculeNet benchmark (Wu et al. 2018)",
              "universe_reference": "https://doi.org/10.1039/C7SC02664A", "updated_at": utc_now(),
              "path_base": "chemical_space_study", "datasets": records}
    temporary = metadata / "dataset_manifest.json.tmp"
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    temporary.replace(metadata / "dataset_manifest.json")
    fields = ["name", "slug", "status", "raw_rows", "size_bytes", "smiles_column", "structure_path", "sha256", "download_url"]
    with (metadata / "dataset_inventory.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def acquire_pdbbind(set_name="core", refresh=False):
    """Retain original archive; extract ligand structures without protein data.

    This is a ligand-only analysis, not a reconstruction of protein-complex
    featurization or the affinity-prediction task in the original benchmark.
    RDKit is required only for SDF-to-SMILES conversion.
    """
    from rdkit import Chem, RDLogger, rdBase
    RDLogger.DisableLog("rdApp.warning")
    RDLogger.DisableLog("rdApp.error")
    if set_name == "core":
        filename = "pdbbind_v2013_core_set.tar.gz"
        url = BASE + filename
        name = "PDBbind core 2013 ligands"
    elif set_name == "refined":
        filename = "pdbbind_v2019_refined.tar.gz"
        url = BASE + "pdbbindv2019/" + filename
        name = "PDBbind refined 2019 ligands"
    else:
        raise ValueError(set_name)
    slug = "pdbbind"
    path = ROOT / "data/raw" / slug / filename
    metadata = ROOT / "data/metadata/pdbbind_acquisition.json"
    out = ROOT / "data/raw" / slug / ("pdbbind_" + set_name + "_ligand_smiles.csv")
    if not refresh and metadata.exists():
        old = json.loads(metadata.read_text())
        if old.get("set_name") == set_name and old.get("conversion_protocol") == "indexed-sdf-v1" and old.get("status") == "available" and out.exists() and path.exists():
            if sha256(path) == old.get("sha256") and sha256(out) == old.get("structure_sha256"):
                print(f"PDBbind {set_name}: reuse verified source and conversion", flush=True)
                return old
    record = {"name": name, "slug": slug, "set_name": set_name,
              "status": "pending", "raw_path": str(path.relative_to(ROOT)),
              "structure_path": str(out.relative_to(ROOT)), "structure_format": "csv",
              "smiles_column": "smiles", "id_column": "pdb_id",
              "source_urls": [url], "loader_source_url": LOADER_BASE + "pdbbind_datasets.py",
              "download_url": url, "conversion_protocol": "indexed-sdf-v1", "conversion_rdkit_version": rdBase.rdkitVersion,
              "notes": ["Ligand structures only; protein coordinates and affinity labels are not used.",
                    "The selected subset/version must be reported explicitly; this is not the full original PDBbind benchmark."],
              "transformations": "Original archive retained; each ligand SDF converted to isomeric SMILES with RDKit (sanitization and hydrogen removal). No charge, tautomer, salt standardization or deduplication applied."}
    try:
        if refresh or not path.exists():
            record.update(download(url, path, max_bytes=950_000_000))
        record["retrieved_at"] = utc_now()
        rows = []
        with tarfile.open(path, "r:gz") as archive:
            members = archive.getmembers()
            if set_name == "core":
                index_member = next(m for m in members if m.name.endswith("pdbbind_v2013_core.csv"))
                index_text = archive.extractfile(index_member).read().decode("utf-8")
                index_ids = [r["pdb_id"] for r in csv.DictReader(io.StringIO(index_text))]
            else:
                index_member = next(m for m in members if m.name.endswith("INDEX_refined_data.2019"))
                index_text = archive.extractfile(index_member).read().decode("utf-8")
                index_ids = [line.split()[0] for line in index_text.splitlines() if line.strip() and not line.startswith("#")]
            record["index_member"] = index_member.name
            record["indexed_complexes"] = len(index_ids)
            for member in archive:
                if not member.isfile() or not member.name.endswith("_ligand.sdf"):
                    continue
                raw = archive.extractfile(member).read()
                identifier = Path(member.name).name.replace("_ligand.sdf", "")
                molecules = list(Chem.ForwardSDMolSupplier(io.BytesIO(raw), sanitize=True, removeHs=True))
                molecule = molecules[0] if molecules else None
                smiles = Chem.MolToSmiles(molecule, isomericSmiles=True) if molecule is not None else ""
                rows.append({"pdb_id": identifier, "smiles": smiles, "source_member": member.name,
                             "conversion_status": "ok" if smiles else "sdf_parse_failed"})
        by_id = {r["pdb_id"]: r for r in rows}
        record["archive_ligand_entries"] = len(rows)
        record["archive_entries_not_in_index"] = sorted(set(by_id) - set(index_ids))
        record["index_entries_without_ligand"] = sorted(set(index_ids) - set(by_id))
        rows = [by_id.get(identifier, {"pdb_id": identifier, "smiles": "", "source_member": "", "conversion_status": "missing_ligand"}) for identifier in index_ids]
        with out.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["pdb_id", "smiles", "source_member", "conversion_status"])
            writer.writeheader()
            writer.writerows(rows)
        record.update(status="available", sha256=sha256(path), size_bytes=path.stat().st_size,
                      raw_rows=len(rows), empty_structure_rows=sum(not row["smiles"] for row in rows),
                      structure_sha256=sha256(out), structure_size_bytes=out.stat().st_size)
    except Exception as error:
        record.update(status="unavailable", error=f"{type(error).__name__}: {error}")
    metadata.write_text(json.dumps(record, ensure_ascii=False, indent=2))
    print(f"PDBbind {set_name}: {record['status']} rows={record.get('raw_rows')} conversion_failures={record.get('empty_structure_rows')}", flush=True)
    return record


def record_qm7b_exclusion():
    record = {"name": "QM7b", "slug": "qm7b", "status": "excluded_no_explicit_bond_graph",
              "raw_path": None, "structure_path": None, "structure_format": "mat",
              "smiles_column": None, "id_column": None,
              "source_urls": ["https://www.quantum-machine.org/datasets/", BASE + "qm7b.mat"],
              "checked_at": utc_now(), "raw_rows": 7211,
              "notes": ["The original distribution contains X (7211 x 23 x 23) Coulomb matrices, T (7211 x 14) properties, and property names.",
                        "No explicit SMILES/SDF bond graph is supplied in that distribution. Reconstructing bonding from Coulomb matrices would introduce a different structure-inference pipeline, so QM7b is excluded from this study."],
              "primary_reference": "https://doi.org/10.1088/1367-2630/15/9/095003"}
    (ROOT / "data/metadata/qm7b_acquisition.json").write_text(json.dumps(record, ensure_ascii=False, indent=2))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", help="Optional case-insensitive slug subset")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--pdbbind", choices=["none", "core", "refined"], default="none",
                        help="Optional ligand-only PDBbind archive; refined is approximately 652 MB.")
    args = parser.parse_args()
    (ROOT / "data/metadata").mkdir(parents=True, exist_ok=True)
    subset = set(args.datasets or [])
    selected = [row for row in SPECS if not subset or row[1] in subset]
    records = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(acquire, row, args.refresh): row for row in selected}
        for future in as_completed(futures):
            records.append(future.result())
            # Keep parent analysis unblocked by completed downloads.
            save_manifest(list(records))
    for row in SPECS:
        p = ROOT / "data/metadata" / (row[1] + "_acquisition.json")
        if p.exists() and row[1] not in {r["slug"] for r in records}:
            records.append(json.loads(p.read_text()))
    record_qm7b_exclusion()
    if args.pdbbind != "none":
        records.append(acquire_pdbbind(args.pdbbind, args.refresh))
    save_manifest(records)
    print(json.dumps({"available": sum(r["status"] == "available" for r in records),
                      "records": len(records)}, indent=2))


if __name__ == "__main__":
    main()
