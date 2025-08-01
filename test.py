# # import numpy as np
# # a=np.load("data_loader/Gan_text/oversampled_texts.npy")
# # print(a)
# # b=np.load("data_loader/Gan_text/oversampled_labels.npy")
# # unique,counr=np.unique(b,return_counts=True)
# # print(unique)
# # print(counr)
# import numpy as np
# from keras.src.layers import Conv1D, LSTM, Bidirectional, Reshape
#
# A = [[[1, 2, 3], [2, 5, 6], [3, 4, 7], [1, 2, 3], [2, 5, 6], [3, 4, 7], [1, 2, 3], [2, 5, 6]],
#      [[1, 2, 3], [2, 4, 5], [4, 6, 7], [9, 0, 5], [2, 5, 6], [3, 4, 7], [1, 2, 3], [2, 5, 6]],
#      [[1, 2, 3], [2, 4, 5], [4, 6, 7], [9, 0, 5], [2, 5, 6], [3, 4, 7], [1, 2, 3], [2, 5, 6]]]
# A = np.array(A)
# print(A.shape)
# # print(A[:,1:,:])
# A=A.astype(np.float32)
# A = A.reshape(1, 3*8, 3)
# from keras.layers import Dense, Conv2D
#
# X = Conv1D(filters=32, kernel_size=3, padding="same")
# X=Reshape(X,(X.shape[1],X.shape[0]))(X)
# X= Bidirectional(LSTM(32, return_sequences=True))(X)
#
# output = X(A)
# print(output)

# import numpy as np
#
# # A=np.load("data_loader/Gan_text/oversampled_labels_Tamil.npy")
# # unique, counts = np.unique(A, return_counts=True)
# # # print(unique, counts)
# # # # print(A)
# # B = np.load("data_loader/gan_text_labels/Malayalam_gan_text.npy")
# # print(B[-10:])
# # from Comparative_models.Bert import Bert
# # from Comparative_models.BiLSTM import BiLSTM
# # from Sub_Functions.Load_data import Load_data, train_test_split1
# #
# # feat, label = Load_data("Tamil")
# # x_train, x_test, y_train, y_test = train_test_split1("Tamil", 0.8, 200)
# # metrics = BiLSTM(x_train, x_test, y_train, y_test)
# # print(metrics)
# # metrics = Bert(x_train, x_test, y_train, y_test)
# # print(metrics)
# # import torch
# # import torch.nn as nn
# # import torch.nn.functional as F
# # from torch.utils.data import Dataset, DataLoader
# # from transformers import GPT2Model, GPT2Tokenizer, AdamW
# # import numpy as np
# # from sklearn.model_selection import train_test_split
# # from sklearn.metrics import accuracy_score, f1_score
# #
# # # Constants
# # EMBED_DIM = 512  # Your CLIP text embedding dimension
# # NUM_CLASSES = 5
# # BATCH_SIZE = 8
# # EPOCHS = 4
# #
# #
# # # Model
# # class VQAModel(nn.Module):
# #     def __init__(self, gpt2_model_name="gpt2", num_classes=5, clip_embedding_dim=EMBED_DIM, num_unfrozen_layers=5):
# #         super(VQAModel, self).__init__()
# #         self.gpt2_model = GPT2Model.from_pretrained(gpt2_model_name)
# #         config = self.gpt2_model.config
# #
# #         for param in self.gpt2_model.parameters():
# #             param.requires_grad = False
# #
# #         for name, param in self.gpt2_model.named_parameters():
# #             if any(layer in name for layer in [f"layer.{i}" for i in range(config.n_layer - num_unfrozen_layers, config.n_layer)]):
# #                 param.requires_grad = True
# #
# #         self.projection = nn.Linear(clip_embedding_dim, config.n_embd)
# #         self.dropout = nn.Dropout(0.2)
# #         self.attention = nn.MultiheadAttention(config.n_embd, config.n_head, batch_first=True)
# #         self.classifier = nn.Linear(config.n_embd, num_classes)
# #         self.loss_fn = nn.CrossEntropyLoss()
# #
# #     def forward(self, clip_embeddings, labels=None):
# #         x = self.projection(clip_embeddings).unsqueeze(1)  # [B, 1, n_embd]
# #         x = self.gpt2_model(inputs_embeds=x).last_hidden_state  # [B, 1, n_embd]
# #         attn_out, _ = self.attention(x, x, x)  # Dual self-attention
# #         pooled = attn_out.squeeze(1)
# #         logits = self.classifier(self.dropout(pooled))
# #         loss = self.loss_fn(logits, labels) if labels is not None else None
# #         return (logits, loss) if labels is not None else logits
# #
# #
# # # Dataset
# # class TextEmbeddingDataset(Dataset):
# #     def __init__(self, embeddings, labels):
# #         self.embeddings = torch.tensor(embeddings, dtype=torch.float32)
# #         self.labels = torch.tensor(labels, dtype=torch.long)
# #
# #     def __getitem__(self, idx):
# #         return self.embeddings[idx], self.labels[idx]
# #
# #     def __len__(self):
# #         return len(self.embeddings)
# #
# #
# # # Training
# # def train_one_epoch(model, dataloader, optimizer, device):
# #     model.train()
# #     total_loss = 0
# #     for x, y in dataloader:
# #         x, y = x.to(device), y.to(device)
# #         optimizer.zero_grad()
# #         _, loss = model(x, y)
# #         loss.backward()
# #         optimizer.step()
# #         total_loss += loss.item()
# #     return total_loss / len(dataloader)
# #
# #
# # # Evaluation
# # def evaluate(model, dataloader, device):
# #     model.eval()
# #     all_preds, all_labels = [], []
# #     with torch.no_grad():
# #         for x, y in dataloader:
# #             x, y = x.to(device), y.to(device)
# #             logits = model(x)
# #             preds = torch.argmax(logits, dim=1)
# #             all_preds.extend(preds.cpu().numpy())
# #             all_labels.extend(y.cpu().numpy())
# #     acc = accuracy_score(all_labels, all_preds)
# #     f1 = f1_score(all_labels, all_preds, average='weighted')
# #     return acc, f1
# #
# #
# # # Load data
# # texts = np.load("data_loader/Embedded_text/Tamil_Embedded_text.npy")
# # labels = np.load("data_loader/gan_text_labels/Tamil_gan_labels.npy")
# #
# # # Prepare loaders
# # train_texts, val_texts, train_labels, val_labels = train_test_split(texts, labels, test_size=0.2, random_state=42)
# # train_loader = DataLoader(TextEmbeddingDataset(train_texts, train_labels), batch_size=BATCH_SIZE, shuffle=True)
# # val_loader = DataLoader(TextEmbeddingDataset(val_texts, val_labels), batch_size=BATCH_SIZE)
# #
# # # Model + optimizer
# # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# # model = VQAModel().to(device)
# # optimizer = AdamW(model.parameters(), lr=2e-5)
# #
# # # Train
# # for epoch in range(EPOCHS):
# #     train_loss = train_one_epoch(model, train_loader, optimizer, device)
# #     val_acc, val_f1 = evaluate(model, val_loader, device)
# #     print(f"Epoch {epoch+1} | Train Loss: {train_loss:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")
# import numpy as np
#
# a = np.load("gan_metrics/Kannada/d_loss.npy")
#
# import matplotlib.pyplot as plt
#
# b = np.load("gan_metrics/Kannada/g_loss.npy")
#
# # Reverse the array before plotting
# plt.plot(b.T[::-1])  # Reverses the array (along the first axis)

# plt.show()

import numpy as np
import pandas as pd
import os

os.makedirs("Test_data/Kannada/", exist_ok=True)
data = pd.read_csv("Dataset/Kannada/kannada_sentiment_full_train.tsv", sep="\t")
for i in range(50):
    a = np.random.randint(0, data.shape[0])
    m = data["text"][a]
    df = pd.DataFrame([m])
    df.to_csv(f"Test_data/Kannada/Sample_{i + 1}.csv", header=False, index=False)

import os

os.makedirs("Test_data/Malayalam/", exist_ok=True)
data = pd.read_csv("Dataset/Malayalam/Mal_sentiment_full_train.tsv", sep="\t")
for i in range(50):
    a = np.random.randint(0, data.shape[0])
    m = data["text"][a]
    df = pd.DataFrame([m])
    df.to_csv(f"Test_data/Malayalam/Sample_{i + 1}.csv", header=False, index=False)

import os

os.makedirs("Test_data/Tamil/", exist_ok=True)
data = pd.read_csv("Dataset/Tamil/tamil_sentiment_full_train.tsv", sep="\t")
for i in range(50):
    a = np.random.randint(0, data.shape[0])
    m = data["text"][a]
    df = pd.DataFrame([m])
    df.to_csv(f"Test_data/Tamil/Sample_{i + 1}.csv", header=False, index=False)
