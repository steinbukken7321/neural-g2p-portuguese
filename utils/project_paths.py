from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
LEXICON_DIR = PROJECT_ROOT / "resources" / "lexicons"
GRAPHEMES_PATH = PROJECT_ROOT / "resources" / "global" / "Graphemes.json"
PHONEMES_PATH = PROJECT_ROOT / "resources" / "global" / "Phonemes.json"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"
ATTENTION_DIR = PROJECT_ROOT / "attention"
LOG_DIR = PROJECT_ROOT / "log"


def available_accents():
    return sorted(path.stem for path in LEXICON_DIR.glob("*.json"))


def lexicon_path(accent):
    return LEXICON_DIR / f"{accent}.json"


def checkpoint_dir(accent):
    return CHECKPOINTS_DIR / accent


def final_checkpoints(accent):
    directory = checkpoint_dir(accent)
    encoder = directory / "encoder_e30.pth"
    decoder = directory / "decoder_e30.pth"
    if encoder.is_file() and decoder.is_file():
        return encoder, decoder

    encoders = sorted(directory.glob("encoder_e*.pth"))
    decoders = sorted(directory.glob("decoder_e*.pth"))
    if encoders and decoders:
        return encoders[-1], decoders[-1]
    return encoder, decoder
