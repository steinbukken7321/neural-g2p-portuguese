import argparse
import subprocess
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent

regions = [
    "lda", "rjo", "rjx", "spx", "spo", 
    "map", "mpx", "lbx", "lbn", "dli"
]

sentence = "olá, vamos testar esse projeto."

formats = ["ipa", "xsampa"]

parser = argparse.ArgumentParser(description="Testa todos os sotaques em IPA e X-SAMPA.")
parser.add_argument("--sentence", default=sentence)
parser.add_argument("--regions", nargs="+", choices=regions, default=regions)
parser.add_argument("--format", nargs="+", choices=formats, default=formats)
args = parser.parse_args()
sentence = args.sentence
formats = args.format

for fmt in formats:
    print("=" * 60)
    print(f" TESTANDO TODAS AS REGIÕES NO FORMATO: {fmt.upper()}")
    print("=" * 60)
    
    for region in args.regions:
        print(f"\n--- Região: {region} [{fmt.upper()}] ---")
        command = [
            sys.executable, str(PROJECT_ROOT / "inference.py"),
            "--sotaque", region, 
            "--format", fmt, 
            "--sentence", sentence
        ]
        # Executa diretamente repassando a saída para o terminal atual
        subprocess.run(command, cwd=PROJECT_ROOT)

print("\n" + "=" * 60)