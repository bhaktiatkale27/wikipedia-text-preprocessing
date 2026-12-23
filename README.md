# Wikipedia Text Preprocessing Pipeline

## Problem
Raw web text is messy: it contains citation markers, punctuation, mixed case and many common words that say little about the topic. This project collects Wikipedia articles, cleans them and converts them into TF-IDF features that are ready for machine learning.

## Data
Source: [English Wikipedia](https://en.wikipedia.org/), scraped with `requests` and `BeautifulSoup`. Only paragraph text from each article body is kept, with a 1-second pause between requests.

The dataset has 60 rows, 15 per category:

| Label | Example articles |
|---|---|
| AI | Artificial intelligence, Machine learning, Computer vision |
| Climate | Climate change, Renewable energy, Paris Agreement |
| Space | NASA, Apollo 11, James Webb Space Telescope |
| History | World War II, French Revolution, Silk Road |

The full list of titles is in the data collection notebook. "Global warming" redirects to "Climate change", so that article appears twice and there are 59 unique articles.

## Approach
1. **Collect:** scrape the articles and save `raw_dataset.csv`.
2. **Clean:** remove HTML tags, numeric citations such as `[1]`, punctuation and extra spaces, and convert to lowercase.
3. **Tokenise:** split text with `nltk.word_tokenize()`.
4. **Remove stopwords:** use NLTK's English stopword list.
5. **Stem and lemmatise:** compare `PorterStemmer` with `WordNetLemmatizer`. The lemmatised tokens are joined into `clean_text`.
6. **Vectorise:** make a stratified 80/20 train/test split, then fit `TfidfVectorizer` (5,000 features) on the training data only.
7. **Save:** export the cleaned and final datasets.

## Results
- Stopword removal dropped about 3,334 tokens per article on average (roughly 38%).
- TF-IDF matrix: 48 × 5000 for training and 12 × 5000 for testing.

Top words by mean TF-IDF score in the training data:

| Category | Top words |
|---|---|
| AI | ai, learning, computer, algorithm, neural |
| Climate | climate, carbon, energy, co2, emission |
| Space | space, moon, nasa, mission, lunar |
| History | british, war, gandhi, empire, renaissance |

**Stemming vs lemmatisation:** stemming produced fragments such as `studi` and `happili`. Lemmatisation kept readable words (`study`, `mouse`), so it was used for the final text. Without part-of-speech tags, however, it left words such as `running` and `playing` unchanged.

## How to run
```bash
pip install pandas requests beautifulsoup4 nltk scikit-learn jupyter
python -m nltk.downloader punkt punkt_tab stopwords wordnet
```
Run `Wikipedia_Data_Collection.ipynb` first, then `Text_Preprocessing.ipynb`. Wikipedia changes over time, so a new scrape may give slightly different numbers.

## Files
| File | Contents |
|---|---|
| `raw_dataset.csv` | Article text and label |
| `cleaned_dataset.csv` | Text and tokens from each processing stage |
| `final_dataset.csv` | `clean_text`, label, word, character and unique word counts |

## Write-up
**The problem.** I wanted to turn long, messy Wikipedia articles into a clean, numerical dataset that a machine learning model could use. I scraped 60 pages across four categories: Artificial Intelligence, Climate Change, Space Exploration and World History. I then built a pipeline that cleans the text, tokenises it, removes stopwords, lemmatises the words and converts them into TF-IDF features.

**An interesting insight.** Even before training any model, the four categories showed clearly different vocabularies. The highest-scoring words were "ai" and "learning" for AI, "climate" and "carbon" for Climate, "space" and "moon" for Space, and "british" and "war" for History. The History list also includes "gandhi", "india" and "indian", which reflects the articles I chose as much as the subject itself.

**A surprising thing I learned.** Preprocessing can quietly change meaning. The lemmatiser turned "Mars" into "mar", apparently treating the planet's name as a plural. No error appeared, and "mar" ended up among the top words for Space. I also found that two different page titles, "Climate change" and "Global warming", returned the same article.

My main lesson is to inspect the data after every step instead of assuming that code which runs without errors has produced correct results. Next, I would remove the duplicate, add part-of-speech tags to the lemmatiser, protect proper nouns and train a classifier on these features.

## LinkedIn post
(https://lnkd.in/p/diy4Sces)
