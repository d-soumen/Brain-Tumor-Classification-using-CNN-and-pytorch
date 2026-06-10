import gradio as gr
import torch 
from PIL import Image
from src.model import Model
from src.dataset import Multiclass_classification
from torchvision import transforms
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

classes=['glioma', 'meningioma', 'notumor', 'pituitary']

mymodel=Model(num_classes=len(classes))

mymodel.load_state_dict(torch.load("saved_model/brain_tumor_cnn.pth", map_location=device))

mymodel.to(device)
mymodel.eval()

transforms=transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

def predict(image):
    image=transforms(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs=mymodel(image)
        _,preds=torch.max(outputs,1)
        predicted_class=classes[preds.item()]
    return predicted_class

demo=gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(num_top_classes=1),
    title="Brain Tumor Classification",
    description="Upload an MRI image to predict tumor type."
)
demo.launch(share=True)