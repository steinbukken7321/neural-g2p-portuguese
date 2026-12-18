<div align="center">


# ANG2P

#### Accent-aware Neural Grapheme-to-Phoneme

</div>


🌐 **Language:** [🇺🇸 English](README.md) | [🇧🇷 Português](https://github.com/steinbukken7321/neural-g2p-portuguese/blob/main/README.pt-BR.md)

**ANG2P** (*Accent-aware Neural Grapheme-to-Phoneme*) is a neural Grapheme-to-Phoneme (G2P) project for Brazilian Portuguese focused on regional accent/dialect variation, interpretability through attention alignment, and practical usability for text-to-speech synthesis (TTS), automatic speech recognition (ASR), and Natural Language Processing (NLP).

## Objective

Grapheme-to-phoneme (G2P) conversion maps written words into phonetic transcriptions. Static pronunciation dictionaries often struggle with regional accents, lexical ambiguities, and out-of-vocabulary words. The objective of **ANG2P** is to provide an accessible, transparent, and extensible neural G2P model for Brazilian Portuguese variants, supporting accent-aware inference, phonetic representations (such as IPA and X-SAMPA), and evaluation workflows.

## Technologies and Project Structure

* **Core Stack:** Python, PyTorch (`requirements.txt`), NumPy/Matplotlib/tqdm, TensorBoard.


* **Model and Pipeline (`model.py`, `train.py`, `inference.py`):** Sequence-to-sequence neural G2P model with an attention mechanism (`attention/attention-bidi.jpg`), training pipeline, and inference script with optional X-SAMPA output and attention visualization (`--visualize`).


* **Batch and Accent Testing (`batch_test.py`, `evaluation/test_all_accents.py`, `list.txt`):** Scripts for batch inference (`results/resultado_<accent>.txt`, with `spx` as default accent) and testing across different accents/variants.


* **Data, Lexicons and Evaluation (`CSVs/`, `resources/`, `utils/`, `evaluation/`):** CSV/lexicon processing, regional phonetic resources, X-SAMPA conversion utilities, and evaluation metrics/tests.



## Dataset

The dataset was collected from [Portal da Língua Portuguesa](http://www.portaldalinguaportuguesa.org/), complemented with custom entries to broaden coverage of everyday Brazilian Portuguese words. Some ambiguities were also resolved to reflect a specific speaker bias, with the dictionary for São Paulo speakers chosen as a baseline.

As in [hajix/G2P](https://github.com/hajix/G2P), on which this implementation was based, you can easily provide and use your own language-specific pronunciation dictionary for training G2P. More details about data preparation and contributions can be found in `resources/` and `CSVs/`.

## Installation

1. Clone the repository:

```bash
git clone https://github.com/steinbukken7321/neural-g2p-portuguese.git
cd neural-g2p-portuguese
```

2. Create and activate a virtual environment (recommended):

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
```

3. Install the dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

The repository includes the trained final checkpoints in `checkpoints/<accent>/`.
This means that inference can be tested immediately after cloning and installing
the dependencies; training from scratch is only needed to produce a new model.

### Quick Inference

From the repository root, run a first prediction with the included `spx` checkpoint:

```bash
python inference.py --sotaque spx --sentence "olá, vamos testar esse projeto."
```

IPA is the default output format. To see the other available options:

```bash
python inference.py --help
```

### Available Accents

Each code corresponds to a lexicon in `resources/lexicons/<code>.json` and a model in `checkpoints/<code>/`.
The links below point to the matching regional dictionary on the [Portal da Língua Portuguesa](http://www.portaldalinguaportuguesa.org/).

| City / variant | Code |
| --- | --- |
| [Luanda](https://www.portaldalinguaportuguesa.org/index.php?action=fonetica&act=list&region=lda&search=) | `lda` |
| [Rio de Janeiro (non-standard)](https://www.portaldalinguaportuguesa.org/index.php?action=fonetica&act=list&region=rjo&search=) | `rjo` |
| [Rio de Janeiro (standard)](https://www.portaldalinguaportuguesa.org/index.php?action=fonetica&act=list&region=rjx&search=) | `rjx` |
| [São Paulo (standard, default)](https://www.portaldalinguaportuguesa.org/index.php?action=fonetica&act=list&region=spx&search=) | `spx` |
| [São Paulo (non-standard)](https://www.portaldalinguaportuguesa.org/index.php?action=fonetica&act=list&region=spo&search=) | `spo` |
| [Maputo (non-standard)](https://www.portaldalinguaportuguesa.org/index.php?action=fonetica&act=list&region=map&search=) | `map` |
| [Maputo (standard)](https://www.portaldalinguaportuguesa.org/index.php?action=fonetica&act=list&region=mpx&search=) | `mpx` |
| [Lisbon (standard)](https://www.portaldalinguaportuguesa.org/index.php?action=fonetica&act=list&region=lbx&search=) | `lbx` |
| [Lisbon (non-standard)](https://www.portaldalinguaportuguesa.org/index.php?action=fonetica&act=list&region=lbn&search=) | `lbn` |
| [Dili](https://www.portaldalinguaportuguesa.org/index.php?action=fonetica&act=list&region=dli&search=) | `dli` |

Use the codes exactly as listed, for example `python inference.py --sotaque rjx`. The CLI also lists valid codes with `python inference.py --help`.

## Usage and Commands

Run all commands below from the repository root.

### Training

```bash
# Train the default São Paulo (spx) accent
python train.py

# Train a specific accent
python train.py --sotaque spx
python train.py --sotaque spo
python train.py --sotaque rjx
python train.py --sotaque rjo
python train.py --sotaque mpx
python train.py --sotaque map
python train.py --sotaque lbx
python train.py --sotaque lbn
python train.py --sotaque lda
python train.py --sotaque dli

# Train every accent found in resources/lexicons, one at a time
python train.py --sotaque all

# Training script help
python train.py --help
```

The accent codes are listed above. Model and training parameters are in `utils/config.py`.

To temporarily change the epoch count in PowerShell:

```powershell
$env:EPOCHS="5"
python train.py --sotaque spx
Remove-Item Env:EPOCHS
```

### TensorBoard Monitoring

```bash
# All models
tensorboard --logdir log --bind_all

# One accent only
tensorboard --logdir log/spx --bind_all
```

### Inference

```bash
# Default IPA inference
python inference.py

# Custom sentence
python inference.py --sentence "olá, vamos testar esse projeto."

# Select accent and format
python inference.py --sotaque spx --sentence "português brasileiro"
python inference.py --sotaque rjx --format ipa --sentence "cidade maravilhosa"
python inference.py --sotaque rjo --format xsampa --sentence "Rio de Janeiro"

# Attention visualization
python inference.py --visualize --sentence "olá, vamos testar esse projeto."
python inference.py --sotaque spx --visualize --format xsampa --sentence "palavra"

# Show all options
python inference.py --help
```

Visualizations are saved to `attention/<accent>/<word>.png`. Available formats are `ipa` and `xsampa`.

### Batch Testing

```bash
# Use list.txt and save to results/resultado_spx.txt
python batch_test.py

# Custom accent and files
python batch_test.py --sotaque rjx
python batch_test.py --sotaque spx --list_path list.txt --output_path resultado_spx.txt

# Visualize attention for each word
python batch_test.py --sotaque spx --visualize

# Show all options
python batch_test.py --help
```

The default output filename is `resultado_<accent>.txt`, inside the `results` directory.

### Testing Across All Regions

```bash
# Canonical project test across all regions and both formats
python evaluation/test_all_accents.py
```

### Metric Evaluation

```bash
# Evaluate a complete accent
python evaluation/evaluate.py --sotaque spx

# Evaluate a reproducible sample
python evaluation/evaluate.py --sotaque rjx --sample_size 100
python evaluation/evaluate.py --sotaque spx --sample_size 500 --seed 42

# Set the mismatch CSV report path
python evaluation/evaluate.py --sotaque spx --report_path eval_spx.csv

# Show all options
python evaluation/evaluate.py --help
```

The default report is `eval_<accent>.csv`. Output includes Word Accuracy and Phoneme Error Rate.

### Complete Test Suite

```bash
# All 10 regions, up to 1000 words per region
python evaluation/full_test.py

# Specific regions
python evaluation/full_test.py --regions spx rjx
python evaluation/full_test.py --regions lda rjo spo

# Custom word count
python evaluation/full_test.py --n 250

# Quick one-epoch training test for one region
python evaluation/full_test.py --smoke-train spx
```

## Contributing

Contributions are welcome from researchers, linguists, and developers interested in Brazilian Portuguese G2P, regional accents, and phonetic resources. You can contribute by:

1. Forking the repository on GitHub.


2. Creating a feature or fix branch (`git checkout -b feature/your-improvement`).
3. Adding or improving pronunciation dictionaries, regional variants, evaluation scripts, or documentation (`resources/`, `CSVs/`, `evaluation/`).


4. Opening an **Issue** to report bugs, suggest features, or discuss data/accent improvements.


5. Submitting a **Pull Request** with a clear description of your changes and how they were tested.



## Frequently Asked Questions (FAQ)

* **What does ANG2P stand for?**
**ANG2P** stands for *Accent-aware Neural Grapheme-to-Phoneme*, a neural G2P model for Brazilian Portuguese designed with attention to regional variation and interpretability.


* **Why support both IPA and X-SAMPA?**
IPA is the standard phonetic alphabet for acoustic and articulatory description, while ASCII-based mappings such as X-SAMPA help avoid encoding/Unicode issues in command-line tools and legacy speech/NLP pipelines.


* **Can I train ANG2P with my own pronunciation dictionary or regional data?**
Yes. You can provide custom pronunciation dictionaries and resources following the structure in `resources/` and `CSVs/`, adjusting training settings before running `python train.py`.


* **How can I inspect how the model aligns graphemes and phonemes?**
Run `python inference.py --visualize --sentence "..."` to generate attention visualizations and inspect model alignment behavior.



## References and Credits

This project builds upon and references prior work and repositories:

* [hajix/G2P](https://github.com/hajix/G2P) — Original attention-based neural G2P reference implementation adapted for this work.


* [fabianoluzbr/neural-g2p-portuguese](https://github.com/fabianoluzbr/neural-g2p-portuguese) — Prior Portuguese neural G2P work and resources.



## Contact

For questions, research collaborations, or issues related to this repository:

| Role | Name / Channel |
| --- | --- |
| **Repository** | [steinbukken7321/neural-g2p-portuguese](https://github.com/steinbukken7321/neural-g2p-portuguese)|
| **Supervisor** | *(add name here)* |
| **Author** | **Rafael Ziani de Carvalho** (`@steinbukken7321`)|

## License

This project is licensed under the MIT License. See the [LICENSE](https://www.google.com/search?q=LICENSE) file for details.