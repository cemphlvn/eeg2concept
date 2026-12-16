<p align="center">
  <a href="https://cem.pehlivan.ai/eeg2concept">
    <img src="assets/banner.png" alt="A brain from behind. The light shows where the EEG signal of one participant repeats." width="100%">
  </a>
</p>

<p align="center">
  <a href="https://github.com/cemphlvn/eeg2concept/actions/workflows/tests.yml"><img src="https://github.com/cemphlvn/eeg2concept/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <img src="https://img.shields.io/badge/python-3.12+-0E7C7B" alt="Python 3.12 or later">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-0E7C7B" alt="MIT license"></a>
  <a href="https://cem.pehlivan.ai/eeg2concept"><img src="https://img.shields.io/badge/demo-online-0E7C7B" alt="Demo"></a>
</p>

A person looks at a photo. This decoder reads only the EEG and tells which categories the object belongs to.
It writes each brain response into 3 qubits and compares it with learned prototypes on an IBM quantum processor.

## Results

The score is the median ROC-AUC over the object categories. Chance is 0.50.
In each column, all models answer the same responses.

| Model | Same person,<br>new concepts | New people,<br>same concepts | New people,<br>new concepts |
|---|:---:|:---:|:---:|
| Logistic regression, 368 features | 0.70 | 0.72 | 0.63 |
| Logistic regression, 14 features | 0.67 | 0.71 | 0.65 |
| Quantum decoder, simulator | 0.70 | 0.69 | 0.67 |
| **Quantum decoder, IBM processor** | **0.70** [0.62, 0.75] | **0.62** [0.58, 0.73] | **0.63** [0.59, 0.70] |
| Responses, participants | 150, 1 | 150, 2 | 300, 2 |

Brackets show the 95 % bootstrap interval.

- All three tests on `ibm_kingston` are above chance.
- For new people and new concepts, 42 of 52 categories are above chance.
- The quantum decoder does not beat logistic regression. The differences are within chance.

## Method

```mermaid
flowchart LR
    A["Response<br><b>63 channels × 46 moments</b>"] -->|CorrCA<br>over channels| B["8 curves<br><b>368 features</b>"]
    B -->|CorrCA<br>across people| C["<b>14 features</b>"]
    C -->|amplitude<br>encoding| D["<b>3 qubits</b>"]
    D -->|compare with<br>prototypes| E["<b>52 scores</b>"]
```

1. **Reduce.** Correlated components analysis ([Parra et al., 2019](https://arxiv.org/abs/1801.08881)) keeps what repeats.
   It learns from the training participants and does not use the category labels.
2. **Encode.** Each of 7 amplitudes holds two features. The last amplitude is a constant reference.
3. **Compare.** One circuit prepares the response. The inverse circuit of a prototype follows.
   The share of `000` is the similarity.
4. **Score.** Each category has a prototype and an anti-prototype. The score is the difference of the two similarities.
   Nearest centroids on a quantum computer: [Johri et al., 2021](https://doi.org/10.1038/s41534-021-00456-5).

The prototypes learn on a classical computer. Only the comparison runs on the quantum processor.

### Three tests

| Test | Training | Test |
|---|---|---|
| Same person, new concepts | 1 participant, 1,354 concepts | the same participant, 300 other concepts |
| New people, same concepts | participants 1 to 8, 1,354 concepts | participants 9 and 10, the same concepts |
| New people, new concepts | participants 1 to 8, 1,354 concepts | participants 9 and 10, 300 other concepts |

## Install

Install [uv](https://docs.astral.sh/uv/). Then:

```bash
git clone https://github.com/cemphlvn/eeg2concept.git
cd eeg2concept
uv sync
```

## Reproduce

You can make the result tables without the EEG data. The repository holds the measured similarities.

```bash
uv run python scripts/08_report.py
```

To repeat the full study, run the scripts in this order:

| Script | Purpose | Output |
|---|---|---|
| `00_download.py` | Download the recordings and the labels | `data/` |
| `01_prepare.py` | Cut the recordings and make 368 features | `data/prepared/` |
| `02_classical.py` | Score six classical models | `results/classical.csv` |
| `03_encodings.py` | Compare four quantum encodings | `results/encodings.csv` |
| `04_algorithms.py` | Compare QSVC and VQC | `results/algorithms.csv` |
| `05_train.py` | Train the decoders | `models/` |
| `06_simulate.py` | Score the decoders on a simulator | `results/simulation.csv` |
| `07_hardware.py` | Run the decoder on an IBM quantum processor | `results/hardware/` |
| `08_report.py` | Make the result tables | `results/three_tests.csv`, `results/categories.csv` |

The recordings need about 140 GB. Steps 02 to 06 take a few minutes each on a laptop with 16 GB of memory.
To keep the data in a different folder, set `EEG2CONCEPT_DATA`.

### Quantum processor

Copy `.env.example` to `.env` and add your IBM Quantum key. `plan` shows the processor time and sends nothing.

```bash
uv sync --extra hardware
uv run python scripts/07_hardware.py plan new_concepts
uv run --env-file .env python scripts/07_hardware.py send new_concepts --instance <name>
uv run --env-file .env python scripts/07_hardware.py fetch new_concepts --instance <name>
```

The stored runs used 30 copies of the circuit side by side. We measured 32 qubit lines first and kept the best 30.
For a different processor, add `--new-lines`.

## Use the decoder

```python
from eeg2concept import config, dataset
from eeg2concept.decoder import Decoder

data = dataset.Responses.load()
decoder = Decoder.load(config.MODELS / "across_people.npz")
scores = decoder.scores(data.features[:1])[0]
print(decoder.categories[scores.argmax()])
```

## Repository

```text
src/eeg2concept/   the package: data, CorrCA, encodings, decoder, circuits, hardware
scripts/           the study, step by step
models/            trained decoders
results/           scores of each step and the measured similarities
tests/             tests on synthetic data and on the stored results
```

## Limits

- The results for new people come from two participants.
- The runs on the quantum processor have 150 to 300 responses.
- One response is the mean of four presentations of a photo.
- During development, we looked at the two test participants more than once. The scores can be slightly too high.

## Data

This repository contains no EEG recordings and no photos.

- **[THINGS-EEG2](https://osf.io/3jk45/)**, CC BY 4.0. Gifford, Dwivedi, Roig and Cichy (2022).
  A large and rich EEG dataset for modeling human visual object recognition. *NeuroImage*, 264, 119754.
- **[THINGSplus](https://osf.io/jum2f/)**, 53 object categories. Stoinski, Perkuhn and Hebart (2023).
  THINGSplus: New norms and metadata for the THINGS database of 1854 object concepts and 26,107 natural object images.
  *Behavior Research Methods*, 56, 1583-1603.

## Citation

Use the "Cite this repository" button on GitHub or [`CITATION.cff`](CITATION.cff). Also cite THINGS-EEG2.

## License

The code has the [MIT license](LICENSE). The datasets keep their own terms.
