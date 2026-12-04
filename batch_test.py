#!/usr/bin/env python3
import os
import argparse
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from utils.project_paths import (
    ATTENTION_DIR,
    PROJECT_ROOT,
    RESULTS_DIR,
    available_accents,
)

ACCENTS = available_accents()
parser = argparse.ArgumentParser(
    description='Executa inferência G2P para todas as palavras de um arquivo de texto.',
    epilog='Exemplo: python batch_test.py --sotaque spx --list_path list.txt --output_path resultado_spx.txt'
)
# Define 'spx' como sotaque padrão caso nenhum seja informado
parser.add_argument('--sotaque', type=str, default='spx', choices=ACCENTS,
                    help=f'Sotaque/região (spx por padrão). Disponíveis: {", ".join(ACCENTS)}')
parser.add_argument('--visualize', action='store_true',
                    help='Salva imagens dos pesos de atenção')
parser.add_argument('--list_path', type=str, default='list.txt',
                    help='Arquivo de entrada com uma palavra por linha (padrão: list.txt)')
# Define None no default para podermos criar o nome dinâmico depois
parser.add_argument('--output_path', type=str, default=None,
                    help='Nome do arquivo de saída em results/ (padrão: resultado_<sotaque>.txt)')
args = parser.parse_args()

if args.sotaque:
    os.environ['SOTAQUE'] = args.sotaque

import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils.data import ParserLexicon
from model import Encoder, Decoder
from utils.config import DataConfig, ModelConfig, TestConfig


def load_model(model_path, model):
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(
            f'Checkpoint não encontrado: {model_path}\n'
            f'Treine o sotaque "{DataConfig.sotaque}" ou restaure os arquivos e30.'
        )
    model.load_state_dict(torch.load(
        model_path, map_location="cpu", weights_only=True
    ))
    model.to(TestConfig.device)
    model.eval()
    return model


class G2P(object):
    def __init__(self):
        self.ds = ParserLexicon(
            DataConfig.graphemes_path,
            DataConfig.phonemes_path,
            DataConfig.lexicon_path
        )
        self.encoder_model = Encoder(ModelConfig.graphemes_size, ModelConfig.hidden_size)
        load_model(TestConfig.encoder_model_path, self.encoder_model)
        self.decoder_model = Decoder(ModelConfig.phonemes_size, ModelConfig.hidden_size)
        load_model(TestConfig.decoder_model_path, self.decoder_model)

    def __call__(self, word, visualize):
        x = [0] + [self.ds.g2idx[ch] for ch in word] + [1]
        x = torch.tensor(x).long().unsqueeze(1)
        with torch.no_grad():
            enc = self.encoder_model(x)
        phonemes, att_weights = [], []
        x = torch.zeros(1, 1).long().to(TestConfig.device)
        hidden = torch.ones(1, 1, ModelConfig.hidden_size).to(TestConfig.device)
        while True:
            with torch.no_grad():
                out, hidden, att_weight = self.decoder_model(x, enc, hidden)
            att_weights.append(att_weight.detach().cpu())
            max_index = out[0, 0].argmax()
            x = max_index.unsqueeze(0).unsqueeze(0)
            phonemes.append(self.ds.idx2p[max_index.item()])
            if max_index.item() == 1:
                break
        if visualize:
            att_weights = torch.cat(att_weights).squeeze(1).numpy().T
            y, x = att_weights.shape
            plt.imshow(att_weights, cmap='gray')
            plt.yticks(range(y), ['<sos>'] + list(word) + ['<eos>'])
            plt.xticks(range(x), phonemes)
            output_dir = ATTENTION_DIR / DataConfig.sotaque
            output_dir.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_dir / f'{word}.png', dpi=150)
        return phonemes


def get_list(path):
    with open(path, 'r', encoding='utf-8') as list_file:
        return [row.strip() for row in list_file if row]


def from_list_file(list_phone, file_name):
    with open(file_name, "w+", encoding='utf-8') as new_f:
        for item in list_phone:
            new_f.write(item + '\n')


if __name__ == '__main__':
    # 1. Avisa explicitamente no terminal qual sotaque está sendo processado
    print(f"--- Processando com sotaque: {DataConfig.sotaque.upper()} ---")

    # 2. Garante a criação da pasta 'results'
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 3. Lógica do nome dinâmico para o arquivo de saída
    if args.output_path is None:
        filename = f"resultado_{DataConfig.sotaque}.txt"
    else:
        filename = Path(args.output_path).name

    final_output_path = RESULTS_DIR / filename

    list_path = Path(args.list_path)
    if not list_path.is_absolute():
        list_path = PROJECT_ROOT / list_path
    if not list_path.is_file():
        parser.error(f'Arquivo de entrada não encontrado: {list_path}')
    l = get_list(list_path)
    n_l = []
    g2p = G2P()
    for item in l:
        result = g2p(item, args.visualize)
        print(item + "  " + " ".join(result[:-1]))
        n_l.append(item + "  " + " ".join(result[:-1]))
        
    from_list_file(n_l, final_output_path)
    print(f"--- Resultado salvo em: {final_output_path} ---")