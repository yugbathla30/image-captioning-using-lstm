# Image captioning with LSTM and attention

[![Quickstart](https://github.com/yugbathla30/image-captioning-using-lstm/actions/workflows/quickstart.yml/badge.svg)](https://github.com/yugbathla30/image-captioning-using-lstm/actions/workflows/quickstart.yml)

Give it a photo, get a sentence. This project trains image captioning models in Keras 3 (TensorFlow or PyTorch) on MS COCO. A CNN encoder reads the photo,
and an LSTM decoder with attention writes the caption one word at a time. For every word, the app shows which part of the photo the model looked at.

**[Try the demo](https://yugbathla30.github.io/image-captioning-using-lstm/)** · **[Read how it works](https://yugbathla30.github.io/image-captioning-using-lstm/how-it-works/)**

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/app-playing-dark.webp">
  <img alt="The app plays a caption word by word. The photo of a skateboarder with a dog gets dark except for the part that the model looked at for the current word." src="figures/app-playing-light.webp">
</picture>
</p>

The final model scores **BLEU-4 0.392** and **CIDEr 1.333** on the 5,000 test photos of MS COCO. It runs on a normal computer without a GPU.

**Contents:** [Quickstart](#quickstart) · [Troubleshooting](#troubleshooting) · [Results](#results) · [Technical breakdown](#technical-breakdown)

## Quickstart

You need [Python](https://www.python.org/downloads/) and about 1.5 GB of free disk space.

### One command

```bash
git clone https://github.com/yugbathla30/image-captioning-using-lstm.git
cd image-captioning-using-lstm
python3 run.py
```

Without Git, use *Code > Download ZIP* and open a terminal in the unpacked folder. On Windows, write `python run.py`. You can also double-click a file: `start_app.command` on a Mac, `start_app.bat` on Windows.

The first start installs the packages into a `.venv` folder inside the project and downloads the trained models (368 MB). Later starts take a few
seconds. Then the app opens in your browser. Click **Add your photos**, or drag photos onto the page. The caption appears below the photo.
Everything runs on your computer. Your photos do not leave it.

### Captions in the terminal

```bash
python3 run.py samples/skateboarder-and-husky.jpg
```

```
Model: final, running on the CPU

samples/skateboarder-and-husky.jpg
  a man riding a skateboard with a dog on a leash
```

Use the path of your own photo in the same way. Several photos and whole folders work too: `python3 run.py samples` captions the eight
[sample photos](samples) of this repository.

| Option | What it does |
|---|---|
| `--model classic` | uses the simple baseline model instead of the final one |
| `--greedy` | takes the most likely word each time instead of beam search |
| `--device cpu` or `--device gpu` | overrides the automatic choice |
| `--json` | prints one JSON object per photo |
| `--port 9000`, `--no-browser` | for the app |

**CPU or GPU:** the CPU is enough, with about one second per photo or less. For an NVIDIA GPU on Linux or Windows, run `python3 run.py --device gpu` once.
This installs the packages it needs (several GB). After that, the GPU is found automatically, and the CPU takes over if it does not work. On a Mac, the CPU is used.

### With your own virtual environment

If you prefer to do each step yourself (Python 3.11 to 3.14):

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run.py                      # the app
python run.py path/to/photo.jpg    # or one caption
```

All versions in [`requirements.txt`](requirements.txt) are fixed.

### Only looking

The [demo page](https://yugbathla30.github.io/image-captioning-using-lstm/) needs no installation. It compares 22 of the models on the sample photos.
Your own photos only work in the local app.

## Troubleshooting

| What you see | What to do |
|---|---|
| `python3: command not found` | Install Python from [python.org](https://www.python.org/downloads/). On Windows, the command is `python` or `py`. |
| The Mac refuses to open `start_app.command` | Open a terminal in the project folder and run `python3 run.py`. |
| `Python 3.x is not supported by ONNX Runtime` | Nothing. `run.py` gets a fitting Python for this folder only. In your own virtual environment, use Python 3.11 to 3.14 (3.11 to 3.13 on an Intel Mac). |
| `Python could not create a virtual environment` | On Debian and Ubuntu: `sudo apt install python3-venv`. |
| `The trained models could not be downloaded` | Download `app-models.zip` from the [release](../../releases/tag/v1.0) in your browser, put it next to `run.py`, and run the same command again. |
| `This file could not be read as a photo` | Use a JPEG, PNG, WebP or HEIC file of up to 50 megapixels (in the app also up to 30 MB). |
| `Port ... is in use` | Leave out `--port`, and a free one is found. |
| The setup was interrupted or something seems broken | Delete the folder `.venv` and run the same command again. |

## Results

The final model against a classic one, with the five official metrics (higher is better, [what they mean](#the-metrics)):

| Model | Training photos | BLEU‑4 | METEOR | ROUGE‑L | CIDEr | SPICE |
|---|---|---|---|---|---|---|
| Classic: ResNet50, one LSTM layer, Bahdanau attention (average of 3 runs) | 30,000 | 0.285 | 0.231 | 0.511 | 0.837 | 0.162 |
| The same model | 113,287 | 0.308 | 0.241 | 0.522 | 0.922 | 0.172 |
| Final model after stage 1: ConvNeXt-B, two LSTM layers, newer training recipe | 113,287 | 0.372 | 0.289 | 0.580 | 1.225 | 0.222 |
| **Final model after stage 2: fine-tuned on CIDEr** | 113,287 | **0.392** | **0.294** | **0.593** | **1.333** | **0.232** |

Measured on 5,000 test photos of MS COCO [[2]](#ref-2) with `pycocoevalcap`, the official COCO evaluation code packaged for
Python 3 (not the online test server). Which photos are for training, validation and the test follows the Karpathy split
[[1]](#ref-1), the usual division of COCO in papers. All choices for the final model were made on the validation split, and the test
split was scored at the end. There is one exception: the five models with Luong attention were scored, corrected (see
[Attention](#attention)), trained again and scored a second time.

Papers often print these scores times 100, so 1.333 is what they call 133.3. The classic models use beam search with 5 beams, the
final model a beam search that was tuned on validation.

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/steps-dark.svg">
  <img alt="What each change adds to the test CIDEr with 5 beams: classic model 0.837, ConvNeXt-B instead of ResNet50 +0.232, newer training recipe +0.011, two LSTM layers +0.053, all training photos +0.086, CIDEr fine-tuning +0.114, which gives 1.332." src="figures/steps-light.svg">
</picture>
</p>

### Classic and final model on the same photos

Four of the app's sample photos, chosen because the two models disagree. No model was trained on them.

<table>
  <tr>
    <th></th>
    <td><img src="samples/skateboarder-and-husky.jpg" width="170" alt="A skateboarder on a road with a husky on a leash"></td>
    <td><img src="samples/disc-at-sunset.jpg" width="170" alt="A person on a beach at sunset, a flying disc in the air"></td>
    <td><img src="samples/clock-tower.jpg" width="110" alt="A clock tower with a bird flying past"></td>
    <td><img src="samples/cyclist-with-a-dog.jpg" width="170" alt="A man on a bicycle with a dog sitting behind him"></td>
  </tr>
  <tr>
    <th>Classic model</th>
    <td>a man riding a skateboard down a road</td>
    <td>a view of a sunset at the beach at sunset</td>
    <td>a clock tower with a clock on it</td>
    <td>a man riding a bike on a bike</td>
  </tr>
  <tr>
    <th>Final model</th>
    <td>a man riding a skateboard with a dog on a leash</td>
    <td>a person standing on a beach with a frisbee</td>
    <td>a bird flying in front of a clock tower</td>
    <td>a man riding a bike with a dog in a bicycle</td>
  </tr>
</table>

The last caption shows that the final model still makes mistakes.

---

# Technical breakdown

[Architecture](#architecture) · [Module by module](#module-by-module) · [How the model works](#how-the-model-works) · [Training](#training) ·
[Writing a caption](#writing-a-caption) · [The metrics](#the-metrics) · [Experiments](#experiments) · [Engineering](#engineering) ·
[The web app](#the-web-app) · [Train it yourself](#train-it-yourself) · [Limitations](#limitations) · [Credits](#credits) · [References](#references)

In short: 24 models in Keras 3 on TensorFlow or PyTorch, trained on two free T4 GPUs on Kaggle. They cover five image encoders, three kinds of
recurrent network, and two kinds of attention or none. Not every combination was trained. Every model was scored with the official COCO metrics.

### Architecture

Two parts of the repository do the work. `captioning/` trains the models and measures them. `app/` runs the finished models and does not need TensorFlow or PyTorch.

```mermaid
flowchart TB
    subgraph train ["captioning/ (training, Keras 3)"]
        direction LR
        A[COCO photos and captions] --> B[frozen image encoder] --> C[stored features] --> D[decoder with attention] --> E[official COCO scores]
    end
    subgraph use ["app/ (your computer, ONNX Runtime)"]
        direction LR
        P[your photo] --> G[encoder, once per photo] --> H[decoder, once per word] --> I[caption and attention]
    end
    train -->|"trained models as ONNX files"| use
```

### Module by module

**From a photo to a caption**

| File | What it does |
|---|---|
| [`run.py`](run.py) | The start command. Creates `.venv` if packages are missing, then hands over to `app/launch.py` |
| [`app/launch.py`](app/launch.py) | Gets the trained models, then writes captions in the terminal or starts the app |
| [`app/server/pipeline.py`](app/server/pipeline.py) | One photo in, one caption with its attention out |
| [`app/server/inference.py`](app/server/inference.py) | Reads and resizes photos, chooses CPU or GPU, runs the ONNX models, beam search in NumPy |
| [`app/server/models.py`](app/server/models.py) | Loads models when they are needed and drops unused ones |
| [`app/server/main.py`](app/server/main.py) | The web server (FastAPI) |
| [`app/web/`](app/web) | The page (React, TypeScript). `dist/` holds the built version, so Node.js is not needed to run it |

**Training and measuring**

| File in [`captioning/`](captioning) | What it does |
|---|---|
| `text`, `dataset` | Word splitting, vocabulary, the fixed split |
| `images`, `records` | Stores the photos at 384 px in TFRecords and reads them |
| `encoders` | The five image networks and their features |
| `decoder` | Both decoders and all kinds of attention |
| `search` | Greedy search, beam search, and drawing captions at random for stage 2 |
| `losses`, `cider` | Cross-entropy with its attention penalty, the loss of stage 2, a fast CIDEr-D |
| `train`, `tuning` | The training loop for both stages, the choice of search settings |
| `tf_engine`, `torch_engine`, `backend` | What differs between TensorFlow and PyTorch |
| `checkpoint` | Saving and resuming |
| `gpus`, `bench` | The queue for several GPUs, a speed test |
| `metrics`, `report`, `failures`, `heatmaps` | Official scores, tables, typical mistakes, attention maps |
| `export` | Writes the ONNX files for the app |
| `config`, `cli` | Settings of an experiment, the commands of `python -m captioning` |

**Everything else**

| Folder | What is in it |
|---|---|
| [`samples/`](samples) | Eight photos to try, with authors and licences |
| [`configs/`](configs) | One small file per experiment, and `queue.txt`, the order in which they were trained |
| [`results/`](results) | Scores, tables, captions and attention maps |
| [`notebooks/`](notebooks), [`kaggle/`](kaggle) | Training on Kaggle |
| [`docs/`](docs) | The demo page |
| [`figures/`](figures), [`tools/`](tools) | Pictures of this README, and the scripts that draw them, build the notebooks and check the app |
| [`tests/`](tests), [`app/tests/`](app/tests) | Tests for the training and for the app |

### How the model works

A captioning model has two halves [[3]](#ref-3). The **encoder** turns the photo into numbers. The **decoder** turns these
numbers into words, one after another. Between them sits **attention**, which decides for every word which part of the photo
counts.

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/model-dark.webp">
  <img alt="The final model writes the last word of 'a person standing on a beach with a frisbee'. ConvNeXt-B has turned the photo into 144 regions. The attention LSTM reads the last word and decides where to look, the weights light up the regions around the flying disc, and the language LSTM gives 'frisbee' 99.9 percent. The new word is the next input." src="figures/model-light.webp">
</picture>
</p>

One word of the final model, step by step:

1. **See.** The encoder has turned the photo into a grid of 12 × 12 regions. Each region is described by 1,024 numbers. This
   happens once per photo.
2. **Decide where to look.** A first LSTM, the attention LSTM, reads the previous word, the average of all regions and the state
   of the second LSTM. Its output says what the next word needs.
3. **Look.** Attention compares this output with all 144 regions and gives each one a weight. The weights add up to 1. They are
   what the app shows as light on the photo.
4. **Write.** A second LSTM, the language LSTM, gets the weighted sum of the regions and the output of the first LSTM (this second
   arrow is left out of the picture). It gives a probability to each of the 10,088 entries of the vocabulary, which are 10,084 words
   and 4 special signs. The chosen word goes back into step 2, until the model chooses "end of the sentence".

#### The image encoder

The encoder is a convolutional network that was trained on ImageNet to recognise objects. Its last part, which averages the grid
and names the object, is removed. What remains is a grid of regions. The encoder stays **frozen**: this project trains only the
decoder. So the numbers for all photos can be computed once and stored, and training never has to look at a pixel.

| Encoder | Photo size | Regions | Numbers per region | Weights (frozen) | Test CIDEr |
|---|---|---|---|---|---|
| ResNet50 [[4]](#ref-4) | 224 px | 7 × 7 = 49 | 2,048 | 23.6 million | 0.844 |
| InceptionV3 [[5]](#ref-5) | 299 px | 8 × 8 = 64 | 2,048 | 21.8 million | 0.845 |
| EfficientNetV2-L [[6]](#ref-6) | 384 px | 12 × 12 = 144 | 1,280 | 117.7 million | 0.945 |
| **ConvNeXt-B** [[7]](#ref-7) | 384 px | 12 × 12 = 144 | 1,024 | 87.6 million | 1.080 |
| ConvNeXt-L [[7]](#ref-7) | 384 px | 12 × 12 = 144 | 1,536 | 196.2 million | 1.086 |

All five with the same one-layer LSTM and Bahdanau attention, trained on 30,000 photos with the same recipe, 5 beams. The value
for ConvNeXt-B is the average of three runs.

This table compares complete setups, not only networks: the newer ones also see a larger photo and give more regions. According to
the Keras documentation, its ConvNeXt weights were first trained on ImageNet-21k, a larger set of photos, and then on ImageNet-1k.
Part of ConvNeXt's lead may come from that.

Photos are stretched to a square, not cropped. Nothing is lost at the edges, and every region can be mapped back to its place in the
original photo.

#### Attention

Different words need different parts of the photo. Before each word, attention gives every region a score, turns the scores into
weights, and returns the weighted average of the regions. With the regions $`a_1, \dots, a_L`$ and a query $`q_t`$ from the
decoder, **Bahdanau attention** [[8]](#ref-8), used for captions in Show, Attend and Tell [[9]](#ref-9), is:

```math
\begin{aligned}
e_{ti} &= v^{\top}\tanh\left(W_q\,q_t + W_k\,a_i\right) \\
\alpha_{ti} &= \frac{\exp(e_{ti})}{\sum_{j=1}^{L}\exp(e_{tj})} \\
c_t &= \sum_{i=1}^{L}\alpha_{ti}\,a_i
\end{aligned}
```

**Luong attention** [[10]](#ref-10) uses a product for the score and the current state of the decoder $`h_t`$ as the query:

```math
e_{ti} = \frac{h_t^{\top}\,W\,a_i}{\sqrt{d}}
```

The division by the square root of the size $`d = 512`$ is not part of the original Luong attention. It is known from the
Transformer [[11]](#ref-11), and here it was necessary. The score is a sum of 512 products. Without the division it can become so large
that the softmax gives nearly all weight to a few regions, and little is learned about the others. In a first round of
experiments without it, ResNet50 with Luong attention reached a test CIDEr of 0.587. With it, the same model reached 0.862.

As a baseline, some models have **no attention**. They see the plain average of all regions for every word.

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/attention-dark.webp">
  <img alt="Where the final model looked for four words of the caption 'a person standing on a beach with a frisbee'. For 'person' the brightest region is directly beside the person's head, with some weight around the flying disc, for 'beach' at the wet sand, for 'with' and 'frisbee' at the disc." src="figures/attention-light.webp">
</picture>
</p>

These are the real weights of the final model. At "with", it already looks at the disc that it names two words later. A region
also contains information about its surroundings, so such maps are approximate. More of them: [results/attention](results/attention).

#### Two decoders

**Classic, one layer.** One recurrent layer asks attention with its previous state $`h_{t-1}`$, then reads the previous word
$`w_{t-1}`$ and the answer:

```math
\begin{aligned}
c_t &= \sigma(W_g\,h_{t-1})\cdot \mathrm{attend}(h_{t-1},\, a) \\
h_t &= \mathrm{LSTM}\left([E\,w_{t-1};\ c_t],\ h_{t-1}\right) \\
p(w_t) &= \mathrm{softmax}(W_o\,h_t)
\end{aligned}
```

$`E\,w`$ is the vector of a word. $`\sigma(W_g\,h_{t-1})`$ is a gate, one number between 0 and 1, with which the model can turn the photo
down when grammar decides the next word. The first state is computed from the average of all regions. Word vectors, LSTM and
attention have 512 units. A GRU or a simple recurrent layer can take the place of the LSTM. With Luong attention, the layer first
updates its state, then asks attention, and the combined result is fed back into the next step.

**Final, two layers.** The design follows the "Up-Down" decoder [[12]](#ref-12). Looking and writing get a layer each, the attention LSTM and the
language LSTM:

```math
\begin{aligned}
v_i &= \mathrm{ReLU}(W_v\,\mathrm{LayerNorm}(a_i)) \\
\bar{v} &= \tfrac{1}{L}\textstyle\sum_i v_i \\
h^{\mathrm{att}}_t &= \mathrm{LSTM}_1\left([h^{\mathrm{lang}}_{t-1};\ \bar{v};\ E\,w_{t-1}],\ h^{\mathrm{att}}_{t-1}\right) \\
c_t &= \mathrm{attend}(h^{\mathrm{att}}_t,\, v) \\
h^{\mathrm{lang}}_t &= \mathrm{LSTM}_2\left([c_t;\ h^{\mathrm{att}}_t],\ h^{\mathrm{lang}}_{t-1}\right) \\
p(w_t) &= \mathrm{softmax}(W_o\,h^{\mathrm{lang}}_t)
\end{aligned}
```

Both LSTMs, the word vectors and the projected regions have 1,024 units, the attention 512. That makes 52.1 million trained weights,
against 20.0 million in the classic model. (Biases and the memory cells of the LSTMs are left out of the formulas.) The code of both decoders is in
[`captioning/decoder.py`](captioning/decoder.py).

### Training

#### Stage 1: learn from human captions

COCO has about five human captions for each photo. In stage 1, the model sees a photo and the first words of a human caption, and learns
to predict the next word. The loss for a batch with $`N`$ words is cross-entropy with label smoothing [[5]](#ref-5), plus a small
penalty on the attention [[9]](#ref-9):

```math
\begin{aligned}
\mathcal{L} &= \frac{1}{N}\sum_{n=1}^{N}\ell_n + \frac{\lambda}{L}\sum_{i=1}^{L}\left(1-\sum_t \alpha_{ti}\right)^2 \\
\ell_n &= -(1-\varepsilon)\,\log p(w_n) - \frac{\varepsilon}{V}\sum_{v=1}^{V}\log p(v)
\end{aligned}
```

Here $`\ell_n`$ is the loss of one word and $`V`$ the size of the vocabulary. Label smoothing ($`\varepsilon = 0.1`$ in the final
model) keeps the model from becoming too sure of one word. The penalty ($`\lambda = 1`$) pulls the attention that each region gets
over a whole caption towards 1. With 144 regions and about ten words it cannot reach 1 everywhere, so in practice it spreads the
attention. It is averaged over the captions of a batch.

| Setting | Classic model | Final model |
|---|---|---|
| Optimizer | Adam | AdamW [[13]](#ref-13), weight decay 0.01 |
| Learning rate | 0.0005, constant | rises to 0.0005 during the first epoch, then falls along a cosine to 1% of it |
| Label smoothing | none | 0.1 |
| Clipping of the gradient's norm | 5 | 1 |
| Average of the weights | none | exponential moving average, 0.999 per step, updated every 50 steps |
| Dropout | 0.5 | 0.5 |
| Batch | 64 photos with 5 captions each | the same |
| Epochs | at most 20, stops after 4 without progress | at most 15, stops after 5 without progress |

After every epoch, the model captions all validation photos with greedy search. The weights with the best CIDEr are kept. For the final
model, these are the averaged weights.

<details>
<summary>Details of stage 1</summary>

- Weight decay acts only on weight matrices, not on word vectors, biases and normalisation.
- Dropout acts on the word vectors and on the output before the last layer. The final model also uses it on the projected regions.
- The images of the 30,000-photo experiments are a fixed random part of the full training split. So a model that has seen "30,000 photos"
  has always seen the same ones.
- A photo with more than five captions shows five of them in each epoch, drawn anew each time.
- The CIDEr during training comes from the project's own fast implementation of CIDEr-D. A test compares it with the official one. The final
  scores always come from the official scorer.
- All settings are in [`captioning/config.py`](captioning/config.py). Each file in [`configs/`](configs) holds only the change that
  it tests.

</details>

#### Stage 2: learn from the metric

Stage 1 has two weak points. The model always reads the human's words while it learns, but its own words when it is used. And it is
trained to guess single words, but judged by whole sentences. **Self-critical sequence training** (SCST) [[14]](#ref-14) works on both:

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/scst-dark.webp">
  <img alt="Five captions that the final model drew for a photo of a man with a dog on his bicycle. 'A man riding a bike with a dog on the back' has a CIDEr-D of 3.20, which is 1.25 above the mean of the other four, so it becomes more likely. 'A man standing next to a bike with a bicycle' has 1.47, which is 0.93 below, so it becomes less likely." src="figures/scst-light.webp">
</picture>
</p>

For every photo, the model draws $`K = 5`$ captions $`\hat{w}^1, \dots, \hat{w}^K`$ from its own probabilities. Each caption gets its CIDEr score
$`r(\hat{w}^k)`$ against the human captions as a reward. A caption that beats the average of the other four becomes more likely, a worse one less
likely. With $`A_k`$ as the lead over the others, the gradient is:

```math
\begin{aligned}
A_k &= r(\hat{w}^k) - \frac{1}{K-1}\sum_{j \neq k} r(\hat{w}^j) \\
\nabla_\theta \mathcal{L} &= -\frac{1}{N}\sum_{k=1}^{K} A_k \sum_t \nabla_\theta \log p_\theta(\hat{w}^k_t)
\end{aligned}
```

This is summed over the photos of a batch, and $`N`$ is the number of drawn words. Using the other samples as the baseline follows
[[15]](#ref-15). The original method uses the greedy caption instead. The picture uses a validation photo to show the idea; training only uses training photos.

Stage 2 starts from the best weights of stage 1 and runs for 20 epochs with a constant learning rate of 0.00002. Three details matter:

- **The end of the sentence counts as a word** in the reward. Otherwise the model learns to stop early, with endings such as "a man riding a".
- **Dropout is off**, because the gradient must belong to the same model that drew the captions.
- **The starting weights compete for "best epoch"**, so fine-tuning cannot end below its start on validation.

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/training-dark.svg">
  <img alt="Validation CIDEr with greedy search during training. The final model reaches 1.187 after 15 epochs of cross-entropy and 1.322 after 20 more epochs of CIDEr fine-tuning. The classic model levels off near 0.76." src="figures/training-light.svg">
</picture>
</p>

Stage 2 raises the test CIDEr from 1.225 to 1.333. The other four metrics rise as well, although only CIDEr is rewarded. The price is
variety: the captions of the 5,000 test photos use 706 different words after stage 2, and 1,009 before
([both sets of captions](results/captions)).

#### Scheduled sampling

Scheduled sampling [[16]](#ref-16) is an older answer to the first weak point. During stage 1, some of the human's words are replaced by the
model's own, here with a probability that rises to 25% over ten epochs. In the ablation it changed the CIDEr by +0.003 on validation and by −0.014 on
test (5 beams). This is not a clear effect. The final model does not use it.

### Writing a caption

- **Greedy search** always takes the most likely next word.
- **Beam search** keeps the $`k`$ best beginnings of a sentence, continues each of them with every word, and keeps the best $`k`$ again.

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/beam-dark.webp">
  <img alt="Beam search with three beams for a photo of a kitten on a laptop. 'A small kitten' is dropped after three words. Of the three captions that remain, 'a cat is playing on a computer keyboard' has the best sum of log-probabilities, minus 2.27, and is chosen." src="figures/beam-light.webp">
</picture>
</p>

This is a real search of the final model with 3 beams. A beginning is dropped as soon as three others are more likely.

Three rules can be added:

- **Length penalty** [[17]](#ref-17). A sum of log-probabilities favours short sentences. The sum is divided by a number that grows with
  the length $`n`$, in which the end of the sentence counts as a word:

```math
\mathrm{score}(w_1, \dots, w_n) = \frac{\sum_{t=1}^{n}\log p(w_t)}{\left(\frac{5+n}{6}\right)^{\alpha}}
```

- **No repetition** [[18]](#ref-18). No phrase of three words may occur twice, and no word twice in a row.
- **Complete endings.** A caption may not end after words such as "a", "with" or "of".

The settings were chosen on the validation split, one after another: first the number of beams, then $`\alpha`$, then the two rules. Each one was
kept only if it raised the CIDEr. For the final model this gave 3 beams, $`\alpha = 1.2`$ and both rules.

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/search-dark.svg">
  <img alt="What 5 beams add to greedy search on test: +0.057 CIDEr for the classic model, +0.028 for the final model after stage 1, and +0.002 after stage 2." src="figures/search-light.svg">
</picture>
</p>

Search matters less and less. After stage 2, greedy search is almost as good as the tuned beam search (1.330 and 1.333), because the model has already
learned to write whole sentences that score well.

<details>
<summary>How the search was tuned (validation CIDEr)</summary>

| Setting | After stage 1 | After stage 2 |
|---|---|---|
| Greedy | 1.186 | 1.322 |
| 2 beams | 1.216 | 1.322 |
| 3 beams | 1.213 | 1.323 |
| 5 beams | 1.205 | 1.322 |
| 7 beams | 1.197 | 1.322 |
| Best number of beams, best length penalty | 1.218 (2 beams, 0.6) | 1.324 (3 beams, 1.2) |
| and no repetition | 1.221 | 1.324 |
| and complete endings | 1.220, not kept | 1.324, kept |

After stage 1, more than two beams lowered the score. After stage 2, all settings are within 0.002 of each other. These numbers come from the
project's own CIDEr-D and differ slightly from the official ones.

</details>

### The metrics

All five compare the caption with the human captions of the same photo. Higher is better.

| Metric | What it measures |
|---|---|
| **BLEU-4** [[19]](#ref-19) | How many of the caption's phrases of one to four words also occur in a human caption. Captions that are too short lose points |
| **METEOR** [[20]](#ref-20) | How well single words match, including word stems and synonyms, and whether they are in the same order |
| **ROUGE-L** [[21]](#ref-21) | The longest sequence of words that both captions share in the same order; other words may stand between them |
| **CIDEr** [[22]](#ref-22) | How similar the phrases are to those of all human captions, where rare phrases count more than common ones |
| **SPICE** [[26]](#ref-26) | How well the objects, properties and relations in the caption match those in the human captions |

CIDEr was made for image captions and is the main number in this project. As in the official scorer, it is the variant called CIDEr-D.

SPICE was only measured for the models in the [results table](#results), in a separate run ([results/spice.json](results/spice.json)). Its program needs
Java 8 and two files of Stanford CoreNLP. `python -m captioning score --spice` says where to get them if they are missing.

### Experiments

There are 28 training runs: 24 different models, and two of them again with two other random seeds. Together they took 11.8 GPU hours on T4 GPUs, not
counting the image features, the search settings and the final captions.

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/parts-dark.svg">
  <img alt="Test CIDEr of the comparison on 30,000 photos. With ConvNeXt-B: no attention 0.970 to 1.002, Bahdanau attention 1.067 to 1.096, Luong attention 1.070 to 1.095. By encoder: ResNet50 0.844, InceptionV3 0.845, EfficientNetV2-L 0.945, ConvNeXt-B 1.080, ConvNeXt-L 1.086." src="figures/parts-light.svg">
</picture>
</p>

**What made a difference** (test CIDEr, 5 beams):

- **The image encoder:** +0.232 from ResNet50 to ConvNeXt-B. This is the largest step of all.
- **Fine-tuning on CIDEr:** +0.114.
- **More photos:** 3.8 times as many training photos add 0.084 to the classic model and 0.086 to the two-layer model.
- **Attention:** +0.08 to +0.12 with ConvNeXt-B, but only +0.01 to +0.04 with ResNet50 and InceptionV3. Their grids are coarser, which may be the
  reason.
- **The two-layer decoder:** +0.053. It also has 1,024 units per layer instead of 512, so this comparison does not show how much the second layer alone adds.

**What made little or no difference:**

- **The newer training recipe:** +0.011. The same model with other random seeds moves by 0.005 to 0.008 (standard deviation of three runs), and the
  largest difference between two of these runs is 0.014, so this could be chance.
- **A larger encoder:** ConvNeXt-L has more than twice the weights of ConvNeXt-B and adds only 0.006.
- **The kind of recurrent layer and the kind of attention:** with attention, the six combinations differ by at most 0.03. Even the simple recurrent layer is
  close to the LSTM, probably because captions are short.
- **Scheduled sampling:** no clear effect, see above.

Most models were trained only once. Differences below about 0.02 should not be read as a ranking.

All models, searches and seeds: [results/ablation.md](results/ablation.md). The raw score files, settings and training histories are in
[results/scores](results/scores).

#### Typical mistakes

A set of simple rules looks for mistakes in the final model's captions of the 5,000 validation photos. The shares are approximate.

| Mistake | Share of the captions |
|---|---|
| Leaves out a word that at least three of the people used | 52.6% |
| Says the same main word twice | 5.2% |
| Gives a wrong number of things | 1.2% |
| Names a wrong colour | 0.7% |
| Shares no main word with any human caption | 0.6% |
| Ends in the middle of a phrase | 0.0% |

The most common weakness is a caption that leaves out something most people mentioned. Some of these captions are right but incomplete, others name the wrong
thing. Many of the lowest scores belong to unusual scenes, which the model describes as usual ones: a bus lying on its side after an accident became "a group of
people standing next to a truck". Others are right, but use different words than the people did. More examples:
[results/failures.md](results/failures.md).

#### Next to published models

Scores of single models on the same 5,000 test photos, as printed in the papers and divided by 100:

| Model | Year | What the decoder gets from the photo | BLEU‑4 | METEOR | ROUGE‑L | CIDEr | SPICE |
|---|---|---|---|---|---|---|---|
| Show, Attend and Tell [[9]](#ref-9) | 2015 | grid of a VGG network | 0.250 | 0.230 | | | |
| SCST, "Att2all" [[14]](#ref-14) | 2017 | grid of ResNet-101 | 0.342 | 0.267 | 0.557 | 1.140 | |
| Up-Down, ResNet version [[12]](#ref-12) | 2018 | grid of ResNet-101 | 0.340 | 0.265 | 0.549 | 1.111 | 0.202 |
| Up-Down [[12]](#ref-12) | 2018 | objects found by a detector | 0.363 | 0.277 | 0.569 | 1.201 | 0.214 |
| AoANet [[23]](#ref-23) | 2019 | objects found by a detector | 0.389 | 0.292 | 0.588 | 1.298 | 0.224 |
| M² Transformer [[24]](#ref-24) | 2020 | objects found by a detector | 0.391 | 0.292 | 0.586 | 1.312 | 0.226 |
| **This project** | 2026 | grid of ConvNeXt-B | **0.392** | **0.294** | **0.593** | **1.333** | **0.232** |
| BLIP, ViT-L [[25]](#ref-25) | 2022 | network pre-trained on 129 million images with text | 0.404 | | | 1.367 | |

All of them except the first and the last were fine-tuned on CIDEr as well. This is not a race under equal conditions: ConvNeXt-B is newer than the image
networks in the rows above it and has seen more labelled photos, and in this project the change of the encoder alone was worth +0.232. What the table shows is
that an attention LSTM with a modern encoder reaches the level of these detector-based models.

### Engineering

Every step from the COCO photos to the exported models is a command of one Python package, `python -m captioning`.

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/pipeline-dark.webp">
  <img alt="Six steps from left to right: 123,287 photos from COCO, features from five encoders, 28 experiments in one queue, 5,000 validation photos that choose the epoch and the search settings, 5,000 other photos for the test, and the web app with 22 models as ONNX files. No setting is chosen with test photos." src="figures/pipeline-light.webp">
</picture>
</p>

#### From photos to features

- **One fixed split:** 113,287 photos for training, 5,000 for validation, 5,000 for the test. The split has a hash. It is stored with every checkpoint and
  every caption file, and runs from different splits cannot be mixed.
- **Words** are separated by the same rules as in the official scorer. A word enters the vocabulary if it occurs at least five times in the training captions.
  Captions are cut after 20 words.
- **Photos** are stored once as 384 px JPEG files in TFRecords of 1,000 photos each, 7.3 GB in total.
- **Features** are computed once per encoder and session and stored in half precision: 36 GB for ConvNeXt-B and 25 GB for ResNet50. A T4 computes them for about 100 photos
  per second with ConvNeXt-B. After that, an epoch only has to read them.

#### Two GPUs, one queue

One training could be split over two GPUs, but then both have to wait for each other after every step. Here almost all experiments are independent of
each other, so **each GPU gets an experiment of its own**. A scheduler ([`captioning/gpus.py`](captioning/gpus.py)) works through
[a list of experiments](configs/queue.txt), the most important ones first:

- If the features for the next experiment are missing, all free GPUs compute them together.
- Feature sets that no waiting experiment needs are deleted when space is needed.
- Stage 2 waits until stage 1 is finished.
- If something fails, only the experiments that depend on it are left out.
- The queue stops cleanly before the session ends and continues in the next one. Every experiment resumes after its last finished epoch, and a test checks that a
  resumed run gives the same weights as an uninterrupted one.

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/gpus-dark.svg">
  <img alt="One Kaggle session of 63 minutes. Both GPUs compute the ConvNeXt-B features for 4 minutes. GPU 0 then trains one model for 39 minutes. Meanwhile GPU 1 computes the features of two other encoders and trains a model with each." src="figures/gpus-light.svg">
</picture>
</p>

#### Fast training steps

- **No work for padding.** Captions have different lengths, and 46% of all steps in a batch would only process padding. The captions of a batch are sorted by
  length and leave the calculation when they end. Because compiled steps need fixed sizes, a small reserve stays. This saves 38% of the decoder's steps. The loss
  is the same, which a test checks.
- **One compiled program per step** (XLA), instead of many single operations.
- **Half precision** (float16) with loss scaling, because a T4 is much faster with it. The softmax of the attention and the loss stay in float32.

One update of the final model with 320 captions takes 0.23 seconds on a T4. Stage 1 took 1 h 43 min for 15 epochs on all photos, stage 2 took 3 h 14 min for 20
epochs.

#### One code base, two frameworks

Models, losses and searches are written once with `keras.ops`. Only the random numbers need a small helper for each framework. Reading the data and the training
step exist twice, once for TensorFlow (used on Kaggle) and once for PyTorch (Apple and NVIDIA GPUs). The speed-ups above are for TensorFlow.
[`tools/compare_backends.py`](tools/compare_backends.py) starts both from the same weights and batches and compares the captions, the loss, the weights after
six updates and one update of stage 2. The captions are the same, and the largest relative difference
in all other values is below 0.0003%.

#### What the tests check

- Beam search finds the best caption, compared with trying out all captions of a tiny vocabulary.
- Writing word by word gives the same probabilities as the calculation used in training.
- Leaving out padding changes neither the probabilities nor the loss.
- Two devices give the same model as one, and a resumed run the same as an uninterrupted one.
- Training, stage 2 and search work in the number formats of a T4 and a TPU.
- The project's CIDEr-D equals the official one.
- The scheduler keeps both GPUs busy, and one failure does not stop the others.
- For every kind of model, the app writes the same caption as the training code.

```bash
pip install -r requirements-train.txt
python -m pytest                                  # training, TensorFlow
KERAS_BACKEND=torch python -m pytest              # training, PyTorch
python -m pytest app/tests                        # export, search, server and start of the app
cd app/web && npm ci && npm test                  # logic of the page
```

#### What keeps the numbers honest

- **Validation decides, test reports.** Early stopping and the search settings only use the validation split. The test split was scored at the end; the one exception
  is named under [Results](#results).
- **Only the scorer writes scores.** The tables in `results/`, the charts and the app read its files. Nothing is copied by hand there, except the SPICE values, which come from the log of a separate run.
- **Results that did not work are reported too,** and small differences are named as such.
- **The app runs the models that it shows.** All 22 were compared with training on the same photos: [results/app_check.json](results/app_check.json). `tools/check_app.py`
  repeats this for one model.

#### Problems on the way

| What happened | Why | What fixed it |
|---|---|---|
| The first training step on a T4 failed, although it worked on a CPU. | TensorFlow keeps `int32` variables in the CPU's memory. A step compiled for the GPU cannot reach them, and the loss scaling counted its steps in `int32`. | `int64` counters |
| Scheduled sampling crashed, but only in half precision. | Keras also converts plain numbers that are passed to a layer. A probability became float16 and was compared with float32 random numbers. | Convert it back before the comparison. A test now trains in float16. |
| Luong attention was much worse than no attention at all (0.587 and 0.826 with ResNet50). | The scores were too large for the softmax. | Divide them by $`\sqrt{512}`$. All five Luong models were trained again. |
| A run stopped after 6 h 25 min with 25 of 28 experiments done. | Kaggle's disk became read-only when the features took about 100 GB. The reason is not known. | A limit of 80 GB for the features. A failure there now only leaves out the experiments that need them. The finished ones were kept, and the queue went on in the next session. |
| Exported models only worked with exactly three beams. | PyTorch 2.11 wrote the number of beams of the example into the ONNX file, although it was declared as free. | The exporter frees it, then runs every file with 1 and with 5 beams and compares the result with the original network. |
| Some captions in the app differed from those on Kaggle. | TensorFlow reads JPEG files with a faster, less exact method than the app. From the same pixels, the 22 models of the app wrote the same caption as in training 4,371 times out of 4,400. | Nothing had to be fixed. For the final model, the wording differs for 13% of 1,000 validation photos, but the score hardly changes: the CIDEr is 1.381 in the app and 1.382 on Kaggle. For the classic model it is 18%, and 0.875 and 0.868. |

### The web app

The app runs the trained models on a normal processor, without a GPU. It shows the caption, where the model looked for each word, the measured test scores, and the
time that the photo took. Two models can be compared side by side.

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/app-comparison-dark.webp">
  <img alt="The app with two models side by side on the same photo. The final model writes 'a person standing on a beach with a frisbee', the classic model 'a view of a sunset at the beach at sunset'. Each photo is bright where its model looked for the marked word." src="figures/app-comparison-light.webp">
</picture>
</p>

The pictures in this README show the app with all 22 models. The download contains two of them, the classic and the final one.

#### How it runs

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/app-dark.webp">
  <img alt="Two ways to run the app. On your own computer, a React page sends the photo to a FastAPI server. ONNX Runtime runs the encoder once per photo and the decoder once per word, beam search in NumPy chooses the words, and the words and the attention go back to the page. The public page has no server and no uploads. It shows 352 captions that were made in advance with all 22 models." src="figures/app-light.webp">
</picture>
</p>

- **The same network, not a copy.** The export runs the Keras code of the training and writes it as ONNX files: one for the encoder, one for the work that is done
  once per photo, and one for a single word. The search around them is written in NumPy, and the tests compare it with the search used in training.
- **Small files.** Weights are stored in half precision. The final model takes 176 MB for the encoder and 104 MB for the decoder.
- **Limited memory.** Models are loaded when they are first used. The ones not used for longest are dropped when all together would need more than 1,500 MB
  (`MODEL_MEMORY_MB`).
- **Fast changes.** The features of the last 32 photos are kept, so another decoder on the same photo does not need the encoder again.
- **Speed.** The final model needs about 0.4 seconds per photo on four cores of a Mac, and 1.1 seconds on two cores of a small server.

#### The demo page

The folder [`docs/`](docs) holds a copy of the page that needs no server, made for GitHub Pages. Its 352 captions were made in advance: 22 models, eight sample
photos, greedy and beam search. The captions, the attention and the scores are those of the real models. `python tools/make_static.py app/models site` builds
such a copy (first run `npm ci` in `app/web`).

### Train it yourself

This is only needed to repeat the experiments. The trained models come with the [quickstart](#quickstart).

Everything runs in a free Kaggle account, in one or more sessions:

1. Import [`notebooks/caption_train.ipynb`](notebooks/caption_train.ipynb) into a new Kaggle notebook (*File > Import Notebook*). This also attaches the two public
   datasets with the photos and the split.
2. Choose the accelerator **GPU T4 x2** and turn the internet on. Kaggle allows both only after you have confirmed a phone number. Then choose
   *Save Version > Save & Run All*. The notebook prepares the data, works through the queue and scores the validation split. `MODE = "test"` in the
   first cell only checks the hardware for about 10 minutes.
3. If the session ends before the queue does, attach the notebook's own output as an input and run it again. It continues where it stopped.
4. Run [`notebooks/caption_prepare.ipynb`](notebooks/caption_prepare.ipynb) once, if you have not done so. It needs no accelerator and took 39 minutes.
5. When everything is trained, run [`notebooks/caption_results.ipynb`](notebooks/caption_results.ipynb) without an accelerator, with the outputs of these two notebooks as
   inputs. It scores the test split, writes the tables and exports the models for the app: put the `models` folder of its `app-models.zip` into `app`.

If you do step 4 first and attach its output in step 1 as well, every training session saves the 10 minutes in which it prepares the data itself.

The notebooks are generated from the package by `tools/build_notebooks.py`, so they always contain the same code. With Kaggle's command line tool,
`bash kaggle/push.sh` uploads the training notebook and starts it.

<details>
<summary>On your own computer</summary>

You need Python 3.11 to 3.13, Java for the official scorer, Karpathy's `dataset_coco.json`, and the COCO photos in folders called `train2017` and `val2017` (or
`train2014` and `val2014`). The features of one encoder need 25 GB or more.

- **Linux with an NVIDIA GPU:** also run `pip install "tensorflow[and-cuda]==2.22.1"`, because plain TensorFlow comes without the GPU libraries.
- **Windows and Mac:** set `KERAS_BACKEND=torch`, because TensorFlow does not use the GPU there.

```bash
pip install -r requirements-train.txt
# split, vocabulary and captions, then 384 px photos (7.3 GB)
python -m captioning prepare --karpathy dataset_coco.json
python -m captioning images --source path/to/coco --train-images all
# all experiments, one per NVIDIA GPU at a time
python -m captioning queue configs/queue.txt
# official metrics and tables
python -m captioning score --split val
python -m captioning report
# models and page for the app
KERAS_BACKEND=torch python -m captioning export app/models
cd app/web && npm ci && npm run build
```

`python -m captioning train s0_classic` trains a single experiment. With `KERAS_BACKEND=torch`, this also works on an Apple GPU.

</details>

### Limitations

- The model writes one short sentence about common scenes. It knows only what appears in COCO, and it often leaves things out. It has not been tested for bias, for
  example in how it describes people.
- Only the decoder was trained. Training the encoder as well might improve the results, but needs far more memory and time.
- The code can also train on a TPU. This was only tested on a processor with two simulated devices, not on a real TPU.
- Captioning with `run.py` is [tested on fresh Mac, Windows and Linux computers](.github/workflows/quickstart.yml) with Python 3.11 and 3.14. The browser app was tested on Linux. Double-clicking the start files has not been tried.
- The GPU option of the app has not been tried on a real GPU. Without one, the switch back to the CPU was tested.

## Credits

The first version was inspired by [RoyalSkye/Image-Caption](https://github.com/RoyalSkye/Image-Caption) and
[Aryavir07/Image-Captioning-Using-CNN-and-LSTM](https://github.com/Aryavir07/Image-Captioning-Using-CNN-and-LSTM). The code in this repository is new.

The human captions quoted in this repository are from MS COCO, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The sample photos are from Flickr. The figures and attention maps that show them are under the same licences.

| Photo | Author | Licence |
|---|---|---|
| [Skateboarder and husky](https://www.flickr.com/photo.gne?id=2273154848) | dirvish | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| [Slice of pizza](https://www.flickr.com/photo.gne?id=4065044431) | Rebecca Siegel | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| [Kitten on a laptop](https://www.flickr.com/photo.gne?id=6563381851) | Tristan Schmurr | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| [Two giraffes](https://www.flickr.com/photo.gne?id=7006258134) | John5199 | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| [Clock tower](https://www.flickr.com/photo.gne?id=9193206893) | Elliott Brown | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| [Train at a platform](https://www.flickr.com/photo.gne?id=9587036347) | Aubrey | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) |
| [Cyclist with a dog](https://www.flickr.com/photo.gne?id=4651404175) | gordon hunter | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) |
| [Disc at sunset](https://www.flickr.com/photo.gne?id=6837122127) | Helmuts Rudzītis | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) |

## References

1. <a id="ref-1"></a>A. Karpathy, L. Fei-Fei. Deep Visual-Semantic Alignments for Generating Image Descriptions. 2015. [arXiv:1412.2306](https://arxiv.org/abs/1412.2306)
2. <a id="ref-2"></a>X. Chen et al. Microsoft COCO Captions: Data Collection and Evaluation Server. 2015. [arXiv:1504.00325](https://arxiv.org/abs/1504.00325)
3. <a id="ref-3"></a>O. Vinyals et al. Show and Tell: A Neural Image Caption Generator. 2015. [arXiv:1411.4555](https://arxiv.org/abs/1411.4555)
4. <a id="ref-4"></a>K. He et al. Deep Residual Learning for Image Recognition. 2016. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
5. <a id="ref-5"></a>C. Szegedy et al. Rethinking the Inception Architecture for Computer Vision. 2016. [arXiv:1512.00567](https://arxiv.org/abs/1512.00567)
6. <a id="ref-6"></a>M. Tan, Q. V. Le. EfficientNetV2: Smaller Models and Faster Training. 2021. [arXiv:2104.00298](https://arxiv.org/abs/2104.00298)
7. <a id="ref-7"></a>Z. Liu et al. A ConvNet for the 2020s. 2022. [arXiv:2201.03545](https://arxiv.org/abs/2201.03545)
8. <a id="ref-8"></a>D. Bahdanau, K. Cho, Y. Bengio. Neural Machine Translation by Jointly Learning to Align and Translate. 2015. [arXiv:1409.0473](https://arxiv.org/abs/1409.0473)
9. <a id="ref-9"></a>K. Xu et al. Show, Attend and Tell: Neural Image Caption Generation with Visual Attention. 2015. [arXiv:1502.03044](https://arxiv.org/abs/1502.03044)
10. <a id="ref-10"></a>M.-T. Luong, H. Pham, C. D. Manning. Effective Approaches to Attention-based Neural Machine Translation. 2015. [arXiv:1508.04025](https://arxiv.org/abs/1508.04025)
11. <a id="ref-11"></a>A. Vaswani et al. Attention Is All You Need. 2017. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
12. <a id="ref-12"></a>P. Anderson et al. Bottom-Up and Top-Down Attention for Image Captioning and Visual Question Answering. 2018. [arXiv:1707.07998](https://arxiv.org/abs/1707.07998)
13. <a id="ref-13"></a>I. Loshchilov, F. Hutter. Decoupled Weight Decay Regularization. 2019. [arXiv:1711.05101](https://arxiv.org/abs/1711.05101)
14. <a id="ref-14"></a>S. J. Rennie et al. Self-critical Sequence Training for Image Captioning. 2017. [arXiv:1612.00563](https://arxiv.org/abs/1612.00563)
15. <a id="ref-15"></a>R. Luo. A Better Variant of Self-Critical Sequence Training. 2020. [arXiv:2003.09971](https://arxiv.org/abs/2003.09971)
16. <a id="ref-16"></a>S. Bengio et al. Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks. 2015. [arXiv:1506.03099](https://arxiv.org/abs/1506.03099)
17. <a id="ref-17"></a>Y. Wu et al. Google's Neural Machine Translation System: Bridging the Gap between Human and Machine Translation. 2016. [arXiv:1609.08144](https://arxiv.org/abs/1609.08144)
18. <a id="ref-18"></a>R. Paulus, C. Xiong, R. Socher. A Deep Reinforced Model for Abstractive Summarization. 2018. [arXiv:1705.04304](https://arxiv.org/abs/1705.04304)
19. <a id="ref-19"></a>K. Papineni et al. BLEU: a Method for Automatic Evaluation of Machine Translation. 2002. [ACL Anthology](https://aclanthology.org/P02-1040/)
20. <a id="ref-20"></a>S. Banerjee, A. Lavie. METEOR: An Automatic Metric for MT Evaluation with Improved Correlation with Human Judgments. 2005. [ACL Anthology](https://aclanthology.org/W05-0909/)
21. <a id="ref-21"></a>C.-Y. Lin. ROUGE: A Package for Automatic Evaluation of Summaries. 2004. [ACL Anthology](https://aclanthology.org/W04-1013/)
22. <a id="ref-22"></a>R. Vedantam, C. L. Zitnick, D. Parikh. CIDEr: Consensus-based Image Description Evaluation. 2015. [arXiv:1411.5726](https://arxiv.org/abs/1411.5726)
23. <a id="ref-23"></a>L. Huang et al. Attention on Attention for Image Captioning. 2019. [arXiv:1908.06954](https://arxiv.org/abs/1908.06954)
24. <a id="ref-24"></a>M. Cornia et al. Meshed-Memory Transformer for Image Captioning. 2020. [arXiv:1912.08226](https://arxiv.org/abs/1912.08226)
25. <a id="ref-25"></a>J. Li et al. BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation. 2022. [arXiv:2201.12086](https://arxiv.org/abs/2201.12086)
26. <a id="ref-26"></a>P. Anderson et al. SPICE: Semantic Propositional Image Caption Evaluation. 2016. [arXiv:1607.08822](https://arxiv.org/abs/1607.08822)
