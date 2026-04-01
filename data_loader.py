
import pandas as pd
from sklearn.model_selection import train_test_split
from .clean_text import clean_text

def load_data(path):
    df = pd.read_csv(path)
    df["text"] = df["text"].apply(clean_text)

    df["polarity"] = df["polarity"].map({
        0:0,
        2:1,
        4:2
    })

    train_text, test_text, train_label, test_label = train_test_split(
        df["text"],
        df["polarity"],
        test_size=0.2,
        random_state=42
    )

    return train_text, test_text, train_label, test_label
