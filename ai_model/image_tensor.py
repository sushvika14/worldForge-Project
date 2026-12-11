import cv2
import torch

# Read processed warehouse image
image = cv2.imread("sample_images/warehouse_resized.jpg")

# Convert BGR to RGB
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Convert image into PyTorch tensor
image_tensor = torch.from_numpy(image)

# Change format: Height, Width, Channels → Channels, Height, Width
image_tensor = image_tensor.permute(2, 0, 1)

# Convert pixel values from 0-255 to 0-1
image_tensor = image_tensor.float() / 255.0

# Add batch dimension
image_tensor = image_tensor.unsqueeze(0)

print("Tensor Shape:", image_tensor.shape)
print("Tensor Data Type:", image_tensor.dtype)
print("Minimum Value:", image_tensor.min().item())
print("Maximum Value:", image_tensor.max().item())