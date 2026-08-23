import re
import pandas as pd

CLASS_NAMES = {0: "hate_speech", 1: "offensive_language", 2: "neither"}

URL_RE = re.compile(r"http\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
RT_RE = re.compile(r"^rt\s+", flags=re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")


def clean_tweet(text):
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = RT_RE.sub(" ", text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def load_dataset(path="data/labeled_data.csv"):
    df = pd.read_csv(path, index_col=0)
    df["label"] = df["class"].map(CLASS_NAMES)
    df["clean_tweet"] = df["tweet"].apply(clean_tweet)
    return df


if __name__ == "__main__":
    df = load_dataset()
    print(df["label"].value_counts())
    print(df[["tweet", "clean_tweet", "label"]].head())
