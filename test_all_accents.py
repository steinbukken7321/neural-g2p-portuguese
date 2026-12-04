import argparse
import subprocess
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from utils.project_paths import PROJECT_ROOT, available_accents

regions = available_accents()

parser = argparse.ArgumentParser(
    description="Testa a inferência em todos os sotaques disponíveis.",
    epilog='Exemplo: python test_all_accents.py --sentence "cidade maravilhosa" --format xsampa'
)
parser.add_argument("--sentence", default="olá, vamos testar esse projeto.",
                    help="Frase usada nos testes")
parser.add_argument("--regions", nargs="+", choices=regions, default=regions,
                    help=f"Sotaques a testar (padrão: todos). Disponíveis: {', '.join(regions)}")
parser.add_argument("--format", nargs="+", choices=["ipa", "xsampa"], default=["ipa", "xsampa"],
                    help="Formatos fonéticos a testar (padrão: ipa xsampa)")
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