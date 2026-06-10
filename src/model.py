import torch 
import torch.nn as nn

class Model(nn.Module):
  def __init__(self,num_classes):
    super().__init__()

    self.features=nn.Sequential(
        nn.Conv2d(3,32,kernel_size=3,stride=1,padding='same'),
        nn.ReLU(),
        nn.BatchNorm2d(32),
        nn.MaxPool2d(kernel_size=2,stride=2),

        nn.Conv2d(32,64,kernel_size=3,stride=1,padding='same'),
        nn.ReLU(),
        nn.BatchNorm2d(64),
        nn.MaxPool2d(kernel_size=2,stride=2),

        nn.Conv2d(64,128,kernel_size=3,stride=1,padding='same'),
        nn.ReLU(),
        nn.BatchNorm2d(128),
        nn.MaxPool2d(kernel_size=2,stride=2),

        nn.Conv2d(128,256,kernel_size=3,stride=1,padding='same'),
        nn.ReLU(),
        nn.BatchNorm2d(256),
        nn.MaxPool2d(kernel_size=2,stride=2)

    )

    self.classifier=nn.Sequential(
        nn.Flatten(),
        nn.Linear(256*14*14,128),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(128,64),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(64,num_classes)
    )

  def forward(self,x):
    x=self.features(x)
    x=self.classifier(x)
    return x