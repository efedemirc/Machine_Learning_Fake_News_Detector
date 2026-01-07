from flask import Flask, render_template, request
import torch
import torch.nn as nn
import json
import re

app = Flask(__name__)

# Define the EnhancedLSTM model class
class EnhancedLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim=256, hidden_dim=128, num_layers=2, dropout=0.3):
        super(EnhancedLSTM, self).__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers,
                           batch_first=True, dropout=dropout, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim * 2, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 1)

    def forward(self, x):
        embedded = self.embedding(x)
        lstm_out, (hidden, _) = self.lstm(embedded)

        output = lstm_out[:, -1, :]
        output = self.dropout(output)
        output = torch.nn.functional.relu(self.fc1(output))
        output = self.dropout(output)
        output = torch.nn.functional.relu(self.fc2(output))
        output = torch.sigmoid(self.fc3(output))

        return output

# Load the model and vocabulary
with open('web_app/vocab.json', 'r') as f:
    vocab_to_idx = json.load(f)

vocab_size = len(vocab_to_idx)
model = EnhancedLSTM(vocab_size)
model.load_state_dict(torch.load('web_app/fake_news_model.pth', map_location=torch.device('cpu')))
model.eval()

def clean_text_enhanced(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = ' '.join(text.split())
    return text

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    text = request.form['text']
    cleaned_text = clean_text_enhanced(text)

    max_length = 300
    words = cleaned_text.split()[:max_length]
    indices = [vocab_to_idx.get(word, vocab_to_idx['<UNK>']) for word in words]

    if len(indices) < max_length:
        indices.extend([0] * (max_length - len(indices)))

    input_tensor = torch.tensor(indices, dtype=torch.long).unsqueeze(0)

    with torch.no_grad():
        output = model(input_tensor)
        prediction = (output > 0.5).float().item()

    if prediction == 1.0:
        result = "Real News"
    else:
        result = "Fake News"

    return render_template('result.html', result=result, text=text)

if __name__ == '__main__':
    app.run(debug=False)
