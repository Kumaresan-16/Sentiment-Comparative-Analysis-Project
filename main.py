
from preprocessing.data_loader import load_data
from models.lstm_model import build_lstm
from models.gru_model import build_gru
from models.rnn_model import build_rnn
from models.bert_model import train_bert

print("Loading Data")

train_text,test_text,train_label,test_label = load_data("dataset/sentiment.csv")

print("Training BERT")

bert_model,tokenizer = train_bert(train_text,train_label)

print("Training LSTM")
lstm = build_lstm(10000,200)

print("Training GRU")
gru = build_gru(10000,200)

print("Training RNN")
rnn = build_rnn(10000,200)

print("Models initialized. You can now train and evaluate them.")
