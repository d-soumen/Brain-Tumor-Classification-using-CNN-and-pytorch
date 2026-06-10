import torch
from model import Model

def evaluation(mymodel,loader,device):
  mymodel.eval()
  total,correct=0,0

  with torch.no_grad():
    for batch_features,batch_labels in loader:
      batch_features,batch_labels=batch_features.to(device),batch_labels.to(device)
      outputs=mymodel(batch_features)
      _,preds=torch.max(outputs,1)
      total+=batch_labels.size(0)
      correct+=(preds==batch_labels).sum().item()

  accuracy=correct/total
  return accuracy