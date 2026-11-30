import os
import glob
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import numpy as np

def fetch_object(data_directory :str = "data", object_id: int = 1):
    """
    Fetches 72 images of one object, specificed by object_id.
    """
    pattern = os.path.join(data_directory, f"obj{object_id}__*.png")
    paths = sorted(glob.glob(pattern))
        
    images, labels = [], []
    
    for path in paths:
        # conversion to gray scale
        img = Image.open(path).convert('L')
        # resize to 128 x 128 
        img = img.resize((128, 128), Image.Resampling.LANCZOS)

        # conversion to 1D vector 
        img_vector = np.array(img).flatten()
        images.append(img_vector)

        # Get index of specific orientation of object
        label = path.split('__')[1].split('.png')[0] 
        labels.append(int(label))
        
    return np.array(images), np.array(labels)

class COIL20Dataset(Dataset):
    """
    A dataset that returns the image as a vector normalised into 0-1 range and the associated label.
    """
    def __init__(self, data, labels):
        # normalisation into 0-1 range
        self.data = torch.tensor(data, dtype=torch.float32) / 255.0
        self.labels = torch.tensor(labels, dtype=torch.long)
        
    def __getitem__(self, index):
        # returns the indexed vector and its label
        return self.data[index], self.labels[index]
    
    def __len__(self):
        return len(self.labels)