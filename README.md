# SMS Spam Detector

SMS text classifier with two options:

- `spam_detector.py`: TF-IDF and logistic regression using scikit-learn.
- `termux_spam_detector.py`: a lightweight Naive Bayes classifier using only the Python standard library, suitable for Termux.

## Run in Termux

Install Git and Python, then clone the public repository:

```sh
pkg update
pkg install git python
git clone https://github.com/sifatbhai0165-ux/sms-spam-detector.git
cd sms-spam-detector
```

Train the classifier. On the first run, it downloads the SMS Spam Collection dataset into `data/sms.tsv`.

```sh
python termux_spam_detector.py train
```

Classify a message:

```sh
python termux_spam_detector.py predict "Congratulations, you won a free prize!"
```

The included dataset is English, so predictions for other languages may be unreliable.

## Run with scikit-learn

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python spam_detector.py train
.venv/bin/python spam_detector.py predict "Your account has been blocked. Click now."
```

Run tests with:

```sh
.venv/bin/python -m pytest -q
```
