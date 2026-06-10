import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
import torchvision
from dataset import MulticlassClassification
from model import Model
torch.manual_seed(42)
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")


transform =transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

train_path = "dataset/Training"
test_path = "dataset/Testing"

train_dataset = MulticlassClassification(
    train_path,
    transform
)

test_dataset = MulticlassClassification(
    test_path,
    transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=True
)

num_classes = len(train_dataset.classes)

mymodel=Model(num_classes) 
mymodel.to(device)


learning_rate=0.001
epochs=20
criterion=nn.CrossEntropyLoss()
optimizer=optim.Adam(mymodel.parameters(),lr=learning_rate)



for epoch in range(epochs):
  mymodel.train()
  total_loss=0

  for batch_features,batch_labels in train_loader:
    batch_features,batch_labels=batch_features.to(device),batch_labels.to(device)
    optimizer.zero_grad()
    outputs=mymodel(batch_features)
    loss=criterion(outputs,batch_labels)
    loss.backward()
    optimizer.step()
    total_loss+=loss.item()
  avg_loss=total_loss/len(train_loader)
  print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")