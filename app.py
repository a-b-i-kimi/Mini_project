import gradio as gr
import torch
import numpy as np
import matplotlib.pyplot as plt

# -------------------------------
# Define your EEGNet model
# -------------------------------
class EEGNet(torch.nn.Module):
    def __init__(self):
        super(EEGNet, self).__init__()
        # Replace with your real EEGNet layers
        self.fc = torch.nn.Linear(100, 4)  # Example: 4 classes

    def forward(self, x):
        return self.fc(x)

# -------------------------------
# Load model
# -------------------------------
model = EEGNet()
model.load_state_dict(torch.load('models/eegnet_weights.pth', map_location='cpu'))
model.eval()

# -------------------------------
# Prediction function
# -------------------------------
def predict_eeg(eeg_file, show_plot=False):
    # Load EEG data from .npy
    eeg_data = np.load(eeg_file.name)  # shape: [channels, samples]

    # Optional: visualize EEG
    plot_url = None
    if show_plot:
        plt.figure(figsize=(10,4))
        for i, channel in enumerate(eeg_data):
            plt.plot(channel + i*50, label=f'Ch {i}')  # offset for visibility
        plt.title("EEG Signal")
        plt.xlabel("Samples")
        plt.ylabel("Amplitude")
        plt.legend()
        plt.tight_layout()
        plt.savefig("eeg_plot.png")
        plot_url = "eeg_plot.png"

    # Convert to torch tensor and add batch dimension
    input_tensor = torch.tensor(eeg_data, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        output = model(input_tensor)
        predicted_class = torch.argmax(output, dim=1).item()

    return predicted_class, plot_url

# -------------------------------
# Gradio Interface
# -------------------------------
iface = gr.Interface(
    fn=predict_eeg,
    inputs=[
        gr.File(label="Upload EEG .npy file"),
        gr.Checkbox(label="Show EEG Plot", value=False)
    ],
    outputs=[
        gr.Textbox(label="Predicted EEG Class"),
        gr.Image(label="EEG Plot")
    ],
    title="🧠 EEGNet PyTorch Classifier",
    description="Upload your EEG .npy file and get real-time predictions!"
)

iface.launch()  # This gives a public URL automatically
