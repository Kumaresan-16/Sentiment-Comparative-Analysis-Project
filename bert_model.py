
from transformers import BertTokenizer, BertForSequenceClassification
from transformers import Trainer, TrainingArguments
import torch

def train_bert(train_texts, train_labels):

    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

    encodings = tokenizer(
        list(train_texts),
        truncation=True,
        padding=True
    )

    class Dataset(torch.utils.data.Dataset):
        def __init__(self, encodings, labels):
            self.encodings = encodings
            self.labels = labels

        def __getitem__(self, idx):
            item = {key: torch.tensor(val[idx]) for key,val in self.encodings.items()}
            item["labels"] = torch.tensor(self.labels.iloc[idx])
            return item

        def __len__(self):
            return len(self.labels)

    dataset = Dataset(encodings, train_labels)

    model = BertForSequenceClassification.from_pretrained(
        'bert-base-uncased',
        num_labels=3
    )

    training_args = TrainingArguments(
        output_dir="./results",
        num_train_epochs=2,
        per_device_train_batch_size=8
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset
    )

    trainer.train()

    return model, tokenizer
