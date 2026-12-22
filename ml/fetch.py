"""Download public inputs, or verify the local copies without a network connection."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
BANK = ("https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
        "57ec275d8078af65b7731c2a98be812d844a6d6b/")
HELP = "https://data.mendeley.com/public-files/datasets/btm76zndnt/files/"
FILES = {
    "banking77/train.csv": (BANK + "banking_data/train.csv",
        "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b"),
    "banking77/test.csv": (BANK + "banking_data/test.csv",
        "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d"),
    "banking77/categories.json": (BANK + "banking_data/categories.json",
        "53261da888122daf2d120d925458631d9619e15d82e56052e7a42e535ce32b63"),
    "banking77/LICENSE": (BANK + "LICENSE",
        "7e7170e3cebf88a9f60c7b8421418323c09304da1af4d5e90f4da1dc1c8a2661"),
    "bitext.csv": ("https://huggingface.co/datasets/bitext/"
        "Bitext-customer-support-llm-chatbot-training-dataset/resolve/main/"
        "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv",
        "6f81102b0100b97b8468eb04368033a23206bf1fde9d53500d5806ec1001a434"),
    "helpdesk/FEATURES.md": (HELP + "1e69b233-0353-479c-9d38-5b612f5ce85d/file_downloaded",
        "5b8055540d2879f5123f62ef2d87becfe5c4712d175ccc3d8a091c709c5157a4"),
    "helpdesk/issues.csv": (HELP + "2018b884-181a-482b-8a06-a86bbf41f4e7/file_downloaded",
        "eab3b8857bc19bd917e0767fb9c30b7714d5468b25c5a1c1cd71a760e9602f02"),
    "helpdesk/sample_utterances.csv": (HELP + "4e1eec04-5c2f-44f5-a855-690519f57f4d/file_downloaded",
        "6486067634164a8d9fc361887b9b700965e704c9b03c87ef4e19275cccf30196"),
}


def fetch(download=False):
    for name, (url, digest) in FILES.items():
        target = RAW / name
        cached = target.exists()
        if cached:
            data = target.read_bytes()
        elif download:
            with urlopen(url, timeout=90) as response:
                data = response.read(32 * 1024 * 1024)
        else:
            raise FileNotFoundError(f"Missing {name}. Run python -m ml.fetch first.")
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {name}. Check the source before proceeding.")
        if not cached:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as handle:
                handle.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    fetch(download=not parser.parse_args().verify_only)
    print(f"Verified {len(FILES)} source files.")
