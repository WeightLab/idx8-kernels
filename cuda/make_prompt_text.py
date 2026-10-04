"""Write ../../mantissa_compression/data/wikitext2_test.txt, the text e2e.py and speed.py take
their prompt from, if it is missing: the WikiText-2 raw test split (Salesforce/wikitext,
wikitext-2-raw-v1, dataset revision b08601e0), its lines joined as they are. The result
is checked against the SHA-256 of the file used so far. Needs pyarrow.

    python make_prompt_text.py
"""
import hashlib
from pathlib import Path

# the sibling repos: two levels up, or one in the pre-2026-10-04 layout that pod/ uses
PATH = next((p / "mantissa_compression/data/wikitext2_test.txt" for p in Path(__file__).resolve().parents[1:3] if (p / "mantissa_compression").is_dir()),
            Path(__file__).resolve().parents[2] / "mantissa_compression/data/wikitext2_test.txt")
REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
SHA256 = "bbf94c53a05abe9ee670d3b6343608095822c85e26de37c70b24fc571964574a"


def main():
    if PATH.exists() and hashlib.sha256(PATH.read_bytes()).hexdigest() == SHA256:
        print(f"{PATH}: present, checksum ok")
        return
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    f = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet",
                        repo_type="dataset", revision=REVISION)
    data = "".join(pq.read_table(f).column("text").to_pylist()).encode()
    got = hashlib.sha256(data).hexdigest()
    if got != SHA256:
        raise SystemExit(f"checksum {got}, expected {SHA256}")
    PATH.parent.mkdir(parents=True, exist_ok=True)
    PATH.write_bytes(data)
    print(f"{PATH}: written, {len(data)} bytes, checksum ok")


if __name__ == "__main__":
    main()
