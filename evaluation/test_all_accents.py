import argparse
import subprocess
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.project_paths import available_accents

regions = available_accents()
sentence = "olá, vamos testar esse projeto."

parser = argparse.ArgumentParser(
    description="Testa a inferência em todos os sotaques disponíveis.",
    epilog='Exemplo: python evaluation/test_all_accents.py --sentence "cidade maravilhosa" --format xsampa'
)
parser.add_argument("--sentence", default=sentence,
                    help="Frase usada nos testes")
parser.add_argument("--regions", nargs="+", choices=regions, default=regions,
                    help=f"Sotaques a testar (padrão: todos). Disponíveis: {', '.join(regions)}")
parser.add_argument("--format", nargs="+", choices=["ipa", "xsampa"], default=["ipa", "xsampa"],
                    help="Formatos fonéticos a testar (padrão: ipa xsampa)")
args = parser.parse_args()

exit_code = 0
for fmt in args.format:
    print("=" * 60)
    print(f" TESTANDO TODAS AS REGIÕES NO FORMATO: {fmt.upper()}")
    print("=" * 60)
    
    for region in args.regions:
        print(f"\n--- Região: {region} [{fmt.upper()}] ---")
        command = [
            sys.executable, str(PROJECT_ROOT / "inference.py"),
            "--sotaque", region, 
            "--format", fmt, 
            "--sentence", args.sentence
        ]
        # Executa diretamente repassando a saída para o terminal atual
        result = subprocess.run(command, cwd=PROJECT_ROOT)
        exit_code = exit_code or result.returncode

print("\n" + "=" * 60)
raise SystemExit(exit_code)