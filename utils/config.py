import os
import json
import torch
from utils.project_paths import (
    GRAPHEMES_PATH,
    PHONEMES_PATH,
    lexicon_path as get_lexicon_path,
    checkpoint_dir,
    final_checkpoints,
    LOG_DIR,
)

cpu = torch.device('cpu')
gpu = torch.device('cuda')


class DataConfig(object):
    # Sotaque/região ativa (ex: spx, rjx, lbx...). Precisa ser definida via
    # --sotaque ANTES deste módulo ser importado (train.py e inference.py
    # já fazem isso, setando os.environ['SOTAQUE'] antes do import).
    sotaque = os.getenv('SOTAQUE', 'spx')

    # Grafemas e fonemas são compartilhados entre todos os sotaques
    graphemes_path = GRAPHEMES_PATH
    phonemes_path = PHONEMES_PATH

    # Léxico é específico de cada sotaque
    lexicon_path = get_lexicon_path(sotaque)


class ModelConfig(object):
    with open(DataConfig.graphemes_path, encoding='utf-8') as f:
        graphemes_size = len(json.load(f))
    with open(DataConfig.phonemes_path, encoding='utf-8') as f:
        phonemes_size = len(json.load(f))
    hidden_size = 256


class TrainConfig(object):
    device = gpu if torch.cuda.is_available() else cpu
    lr = 2e-4
    batch_size = 64
    epochs = int(os.getenv('EPOCHS', '30'))
    log_path = LOG_DIR / DataConfig.sotaque
    checkpoints_path = checkpoint_dir(DataConfig.sotaque)


class TestConfig(object):
    device = cpu
    encoder_model_path, decoder_model_path = final_checkpoints(DataConfig.sotaque)