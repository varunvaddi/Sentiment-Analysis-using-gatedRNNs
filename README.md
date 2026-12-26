# Optimizing Sentiment Prediction with LSTM, BiLSTM, and GRU Models

**[Try the live app](https://sentiment-analysis-grnn.streamlit.app/)**: paste a hotel or movie review and see what each model thinks of it, and why.

![Three models calling a hotel review negative, with the words that decided it highlighted](docs/app.png)

Recent advancements in Natural Language Processing have significantly improved sentiment analysis through the use of deep learning models. This study conducts a comparative analysis of three leading RNN architectures: LSTM, BiLSTM, and GRU.

We evaluated the performance of each architecture using two distinct datasets:
The IMDB movie review dataset, containing 50,000 samples. The TripAdvisor hotel review dataset, comprising 20,000 samples. Our analysis focuses on four key performance metrics: accuracy, precision, recall, and F1-score. The goal is to identify the most effective model architecture for sentiment analysis tasks, exploring how each model performs in different sentiment analysis contexts.

## The app

Paste a hotel or movie review and see the sentiment each model picks, how confident it is, and how
much weight each word had in its decision. The app also shows the results of the study behind it.

## Run it

```
pip install -r requirements.txt
streamlit run app.py
```

The trained models are in `models/`, so there is nothing else to download.

## What the study found

Average scores on reviews the models never saw in training:

| Reviews | Design | LSTM | BiLSTM | GRU |
|---|---|---|---|---|
| Hotels, accuracy | Stacked + attention | 81.7% | 84.0% | 83.4% |
| Hotels, accuracy | Single layer | 84.8% | 82.7% | 84.2% |
| Hotels, macro F1 | Stacked + attention | 69.9% | 70.5% | 70.2% |
| Hotels, macro F1 | Single layer | 71.3% | 70.7% | 71.0% |
| Movies, accuracy | Stacked + attention | 90.4% | 90.7% | 90.5% |
| Movies, accuracy | Single layer | 89.0% | 89.2% | 89.0% |

- **Movies:** stacking two layers with attention helped in every run. LSTM, BiLSTM and GRU are
  too close to call.
- **Hotels:** there is no clear winner. One model's accuracy moves by 2 to 5 points between runs,
  which is as large as the gaps between models.
- Always answering "positive" already scores 74% accuracy on hotels, so macro F1, which counts the
  three sentiments equally, is the fairer score there. Neutral reviews are the hardest: the models
  find a little under half of them.

Hotel scores average three training runs and movie scores average two.

## What changed from the notebooks

| | Notebooks | Here |
|---|---|---|
| Padding | Every review padded to the longest one (1,861 words for hotels) and read as text | Padding is skipped |
| "not" | Removed with the other stop words | Kept |
| Hotel training data | 5,241 reviews after undersampling, plus class weights | All 16,392 reviews, with softer class weights |
| Training length | 50 epochs, which overfit | Stops when the validation score stops improving |
| Length limit | None | First 300 words, not counting stop words |

The layers, sizes, dropout and 10,000-word vocabulary are the same. Hotel test reviews use the same
split settings as the notebook. The movie test reviews are a different random 10%, taken after
removing 418 duplicates.

### Why the single-layer LSTM and GRU scored 11%

They called all 2,050 hotel test reviews neutral. Repeating that setup and changing one thing at a
time, for 8 epochs each:

| Setup | LSTM accuracy | GRU accuracy |
|---|---|---|
| As in the notebook | 10.6% | 10.6% |
| Without class weights | 10.6% | 10.6% |
| Padding skipped | 41.4% | 51.7% |
| Both changes | 62.1% | 73.6% |

After a typical review the models read well over a thousand blanks, and by the end they had
forgotten the review. The BiLSTM most likely escaped because its second half reads backward and finishes on the
real words. Class weights on top of already balanced data then pushed the answers toward neutral.
Run it with `python -m experiments.why_single_layer_failed`.

## How the word weights work

The app removes one word at a time and measures how far the model's confidence in its choice moves.
Each word's percentage is its share of all that movement. A plus means the word pushed toward the
choice and a minus means it pushed away.

### Where the models go wrong

- "Not" is only weakly learned. All three movie models call "not bad at all" negative.
- Short, plain hotel reviews such as "The room was good" come out neutral.

## Train it again

```
python train.py hotel LSTM stacked --reviews tripadvisor_hotel_reviews.csv --glove glove.6B.100d.txt
python train.py movie GRU single --reviews "IMDB Dataset.csv" --glove glove.6B.100d.txt --seed 1
python collect.py runs
```

`collect.py` expects at least one `stacked` run of each model on both datasets.
Run the tests with `pip install pytest` and `python -m pytest`.

## What each file does

| File | Purpose |
|---|---|
| `app.py` | Streamlit app |
| `train.py` | Trains and tests one model |
| `collect.py` | Copies the best models and all the scores into `models/` for the app |
| `sentiment/` | Text cleaning, data loading, the networks, word weights and highlighting |
| `experiments/why_single_layer_failed.py` | Finds out why two of the single-layer models scored 11% |

The original notebooks are kept as they were. The same models are in Python files here:

| Notebook | Same models with |
|---|---|
| `Code_SentimentAnalysis_TripAdvisor_hotel_reviews.ipynb` | `python train.py hotel <model> stacked` |
| `Code_SentimentAnalysis_IMdB_movie_reviews.ipynb` | `python train.py movie <model> stacked` |
| `Code_SentimentAnalysis_singleRNN_NoAttention_pretrainedEmbeddings.ipynb` | `python train.py hotel <model> single` |

`<model>` is `LSTM`, `BiLSTM` or `GRU`, and each command also needs the `--reviews` and `--glove`
files shown above. The data charts and the unfinished GRU-on-LSTM model are only in the notebooks.
