<div align="center">

# ANG2P

#### Conversão Neural Grafema-Fonema Sensível a Sotaques


</div>

🌐 **Idioma:** [🇧🇷 Português](https://github.com/steinbukken7321/neural-g2p-portuguese/blob/main/README.pt-BR.md) | [🇺🇸 English](README.md)

**ANG2P** (*Accent-aware Neural Grapheme-to-Phoneme*) é um projeto de conversão neural Grafema-Fonema (G2P) para o português brasileiro focado em variações regionais de sotaque/dialeto, interpretabilidade por meio do alinhamento de atenção e usabilidade prática para síntese de fala (TTS), reconhecimento automático de fala (ASR) e Processamento de Linguagem Natural (PLN).

## Objetivo

A conversão grafema-fonema (G2P) mapeia palavras escritas para suas respectivas transcrições fonéticas. Dicionários de pronúncia estáticos costumam ter dificuldades com sotaques regionais, ambiguidades lexicais e palavras fora do vocabulário. O objetivo do **ANG2P** é fornecer um modelo G2P neural acessível, transparente e extensível para variantes do português brasileiro, oferecendo suporte a inferência sensível a sotaques, representações fonéticas (como IPA e X-SAMPA) e fluxos de avaliação.

## Tecnologias e Estrutura do Projeto

* **Stack Principal:** Python, PyTorch (`requirements.txt`), NumPy/Matplotlib/tqdm, TensorBoard.


* **Modelo e Pipeline (`model.py`, `train.py`, `inference.py`):** Modelo G2P neural sequência-a-sequência com mecanismo de atenção (`attention/attention-bidi.jpg`), pipeline de treinamento e script de inferência com saída opcional em X-SAMPA e visualização de atenção (`--visualize`).


* **Testes em Lote e por Sotaque (`batch_test.py`, `evaluation/test_all_accents.py`, `list.txt`):** Scripts para inferência em lote (`results/resultado_<sotaque>.txt`, com sotaque padrão `spx`) e testes entre diferentes sotaques/variantes.


* **Dados, Léxicos e Avaliação (`CSVs/`, `resources/`, `utils/`, `evaluation/`):** Processamento de CSVs/léxicos, recursos fonéticos regionais, utilitários de conversão X-SAMPA e métricas/testes de avaliação.



## Conjunto de Dados (Dataset)

O conjunto de dados utilizado foi obtido a partir do [Portal da Língua Portuguesa](http://www.portaldalinguaportuguesa.org/), complementado por inserções próprias para ampliar a cobertura de palavras comuns do cotidiano do português brasileiro. Algumas ambiguidades também foram resolvidas com o objetivo de refletir um viés específico de falante, tendo sido escolhido como base o dicionário de falantes de São Paulo.

Assim como no [hajix/G2P](https://github.com/hajix/G2P), no qual esta implementação foi baseada, você pode facilmente fornecer e utilizar seu próprio dicionário de pronúncia específico para treinar o G2P. Mais detalhes sobre preparação de dados e contribuição podem ser encontrados em `resources/` e `CSVs/`.

## Instalação

1. Clone o repositório:

```bash
git clone https://github.com/steinbukken7321/neural-g2p-portuguese.git
cd neural-g2p-portuguese
```

2. Crie e ative um ambiente virtual (recomendado):

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
```

3. Instale as dependências:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

O repositório já inclui os checkpoints finais treinados em
`checkpoints/<sotaque>/`. Portanto, a inferência pode ser testada imediatamente
após clonar o projeto e instalar as dependências; não é necessário treinar do zero.

### Primeira Inferência

A partir da raiz do repositório, execute uma primeira predição usando o checkpoint `spx` incluído:

```bash
python inference.py --sotaque spx --sentence "olá, vamos testar esse projeto."
```

O formato padrão da saída é IPA. Para ver as demais opções disponíveis:

```bash
python inference.py --help
```

### Sotaques Disponíveis

Cada código corresponde a um léxico em `resources/lexicons/<código>.json` e a um modelo em `checkpoints/<código>/`.
Os links abaixo levam ao dicionário regional correspondente no [Portal da Língua Portuguesa](http://www.portaldalinguaportuguesa.org/).

| Cidade / variante | Código |
| --- | --- |
| [Luanda](https://www.portaldalinguaportuguesa.org/index.php?action=fonetica&act=list&region=lda&search=) | `lda` |
| [Rio de Janeiro (não padrão)](https://www.portaldalinguaportuguesa.org/index.php?action=fonetica&act=list&region=rjo&search=) | `rjo` |
| [Rio de Janeiro (padrão)](https://www.portaldalinguaportuguesa.org/index.php?action=fonetica&act=list&region=rjx&search=) | `rjx` |
| [São Paulo (padrão, predefinido)](https://www.portaldalinguaportuguesa.org/index.php?action=fonetica&act=list&region=spx&search=) | `spx` |
| [São Paulo (não padrão)](https://www.portaldalinguaportuguesa.org/index.php?action=fonetica&act=list&region=spo&search=) | `spo` |
| [Maputo (não padrão)](https://www.portaldalinguaportuguesa.org/index.php?action=fonetica&act=list&region=map&search=) | `map` |
| [Maputo (padrão)](https://www.portaldalinguaportuguesa.org/index.php?action=fonetica&act=list&region=mpx&search=) | `mpx` |
| [Lisboa (padrão)](https://www.portaldalinguaportuguesa.org/index.php?action=fonetica&act=list&region=lbx&search=) | `lbx` |
| [Lisboa (não padrão)](https://www.portaldalinguaportuguesa.org/index.php?action=fonetica&act=list&region=lbn&search=) | `lbn` |
| [Díli](https://www.portaldalinguaportuguesa.org/index.php?action=fonetica&act=list&region=dli&search=) | `dli` |

Use os códigos exatamente como listados, por exemplo: `python inference.py --sotaque rjx`. O comando `python inference.py --help` também lista os códigos válidos.

## Uso e Comandos

Execute todos os comandos abaixo a partir da raiz do repositório.

### Treinamento

```bash
# Treina o sotaque padrão de São Paulo (spx)
python train.py

# Treina um sotaque específico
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

# Treina todos os sotaques encontrados em resources/lexicons, um por vez
python train.py --sotaque all

# Ajuda do script de treinamento
python train.py --help
```

Os códigos dos sotaques estão listados acima. Os parâmetros de modelo e treinamento estão em `utils/config.py`.

Para alterar temporariamente o número de épocas no PowerShell:

```powershell
$env:EPOCHS="5"
python train.py --sotaque spx
Remove-Item Env:EPOCHS
```

### Monitoramento com TensorBoard

```bash
# Todos os modelos
tensorboard --logdir log --bind_all

# Apenas um sotaque
tensorboard --logdir log/spx --bind_all
```

### Inferência

```bash
# Inferência padrão em IPA
python inference.py

# Frase personalizada
python inference.py --sentence "olá, vamos testar esse projeto."

# Selecionar sotaque e formato
python inference.py --sotaque spx --sentence "português brasileiro"
python inference.py --sotaque rjx --format ipa --sentence "cidade maravilhosa"
python inference.py --sotaque rjo --format xsampa --sentence "Rio de Janeiro"

# Visualização da atenção
python inference.py --visualize --sentence "olá, vamos testar esse projeto."
python inference.py --sotaque spx --visualize --format xsampa --sentence "palavra"

# Mostrar todas as opções
python inference.py --help
```

As visualizações são gravadas em `attention/<sotaque>/<palavra>.png`. Os formatos disponíveis são `ipa` e `xsampa`.

### Testes em lote

```bash
# Usa list.txt e salva em results/resultado_spx.txt
python batch_test.py

# Sotaque e arquivos personalizados
python batch_test.py --sotaque rjx
python batch_test.py --sotaque spx --list_path list.txt --output_path resultado_spx.txt

# Visualizar a atenção de cada palavra
python batch_test.py --sotaque spx --visualize

# Todas as opções
python batch_test.py --help
```

O nome padrão do arquivo de saída é `resultado_<sotaque>.txt`, dentro da pasta `results`.

### Testes entre todas as regiões

```bash
# Suíte oficial do projeto com todas as regiões e dois formatos
python evaluation/test_all_accents.py
```

### Avaliação métrica

```bash
# Avalia um sotaque completo
python evaluation/evaluate.py --sotaque spx

# Avalia uma amostra reproducível
python evaluation/evaluate.py --sotaque rjx --sample_size 100
python evaluation/evaluate.py --sotaque spx --sample_size 500 --seed 42

# Define o relatório CSV de divergências
python evaluation/evaluate.py --sotaque spx --report_path eval_spx.csv

# Todas as opções
python evaluation/evaluate.py --help
```

O relatório padrão é `eval_<sotaque>.csv`. A saída informa Word Accuracy e Phoneme Error Rate.

### Suíte completa de testes

```bash
# Todas as 10 regiões, até 1000 palavras por região
python evaluation/full_test.py

# Regiões específicas
python evaluation/full_test.py --regions spx rjx
python evaluation/full_test.py --regions lda rjo spo

# Número personalizado de palavras
python evaluation/full_test.py --n 250

# Teste rápido de treinamento por uma região (uma época)
python evaluation/full_test.py --smoke-train spx
```

## Como Contribuir

Contribuições são bem-vindas de pesquisadores, linguistas e desenvolvedores interessados em G2P para o português brasileiro, sotaques regionais e recursos fonéticos. Você pode contribuir da seguinte forma:

1. Faça um *fork* do repositório no GitHub.
2. Crie uma *branch* para sua melhoria ou correção (`git checkout -b feature/sua-melhoria`).
3. Adicione ou aprimore dicionários de pronúncia, variantes regionais, scripts de avaliação ou documentação (`resources/`, `CSVs/`, `evaluation/`).


4. Abra uma **Issue** para relatar problemas, sugerir funcionalidades ou discutir melhorias nos dados/sotaques.
5. Envie um **Pull Request** com uma descrição clara das alterações e de como elas foram testadas.

## Perguntas Frequentes (FAQ)

* **O que significa ANG2P?**
**ANG2P** significa *Accent-aware Neural Grapheme-to-Phoneme* (Conversão Neural Grafema-Fonema Sensível a Sotaques), um modelo G2P neural para o português brasileiro projetado com foco em variação regional e interpretabilidade.


* **Por que suportar tanto IPA quanto X-SAMPA?**
O IPA é o alfabeto fonético padrão para descrição acústica e articulatória, enquanto mapeamentos baseados em ASCII, como o X-SAMPA, ajudam a evitar problemas de codificação/Unicode em ferramentas de linha de comando e pipelines legados de fala/PLN.


* **Posso treinar o ANG2P com meu próprio dicionário de pronúncia ou dados regionais?**
Sim. Você pode fornecer dicionários de pronúncia e recursos personalizados seguindo a estrutura de `resources/` e `CSVs/`, ajustando as configurações de treinamento antes de executar `python train.py`.


* **Como posso visualizar como o modelo alinha grafemas e fonemas?**
Execute `python inference.py --visualize --sentence "..."` para gerar as visualizações de atenção e inspecionar o comportamento de alinhamento do modelo.



## Referências e Créditos

Este projeto se baseia e referencia trabalhos e repositórios anteriores:

* [hajix/G2P](https://github.com/hajix/G2P) — Implementação de referência original de G2P neural baseado em atenção adaptada neste trabalho.


* [fabianoluzbr/neural-g2p-portuguese](https://github.com/fabianoluzbr/neural-g2p-portuguese) — Trabalho anterior e recursos de G2P neural para o português.



## Contato

Para dúvidas, colaborações de pesquisa ou problemas relacionados a este repositório:

| Função | Nome / Canal |
| --- | --- |
| **Repositório** | [steinbukken7321/neural-g2p-portuguese](https://github.com/steinbukken7321/neural-g2p-portuguese) |
| **Supervisor** | *(adicione o nome aqui)* |
| **Autor** | **Rafael Ziani de Carvalho** (`@steinbukken7321`) |

## Licença

Este projeto está licenciado sob a Licença MIT. Consulte o arquivo [LICENSE](https://www.google.com/search?q=LICENSE) para mais detalhes.