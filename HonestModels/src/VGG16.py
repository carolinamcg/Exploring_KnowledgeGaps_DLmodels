import torch
import torch.nn as nn
from collections import OrderedDict
import torch.nn.functional as F

#https://gist.github.com/KushajveerSingh/7773052dfb6d8adedc53d0544dedaf60
class VGG(nn.Module):
    """
    Standard PyTorch implementation of VGG. Pretrained imagenet model is used.
    """
    def __init__(self, d_model):
        super().__init__()
    
        self.features = nn.Sequential(
            # conv1
            nn.Conv2d(1, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, stride=2, return_indices=True),
            
            # conv2
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, stride=2, return_indices=True),

            # conv3
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, stride=2, return_indices=True),

            # conv4
            nn.Conv2d(256, 512, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, stride=2, return_indices=True),

            # conv5
            # nn.Conv2d(512, d_model, 3, padding=1), #d_model
            # nn.ReLU(),
            # nn.Conv2d(d_model, d_model, 3, padding=1),
            # nn.ReLU(),
            # nn.Conv2d(d_model, d_model, 3, padding=1),
            # nn.ReLU(),
            # nn.MaxPool2d(2, stride=2, return_indices=True)
        )

        # self.classifier = nn.Sequential(
        #     nn.Linear(512 * 7 * 7, 4096),
        #     nn.ReLU(),
        #     nn.Dropout(),
        #     nn.Linear(4096, 4096),
        #     nn.ReLU(),
        #     nn.Dropout(),
        #     nn.Linear(4096, 1000)
        # )

        # We need these for MaxUnpool operation
        self.conv_layer_indices = [0, 2, 5, 7, 10, 12, 14, 17, 19, 21, 24, 26, 28]
        self.feature_maps = OrderedDict()
        self.pool_locs = OrderedDict()
        
    def forward(self, x):
        for i, layer in enumerate(self.features):
            if isinstance(layer, nn.MaxPool2d):
                x, location = layer(x)
            else:
                x = layer(x)
            
            if torch.isnan(x).any() or torch.isinf(x).any():
                print(f"NaN/Inf detected after layer {i}: {layer}")
        
        # for MNIST, x shape = (bs, 512, 1, 1)
        if x.shape[-1] > 1:
            x = F.avg_pool2d(x, 2) #for cifar10, x shape = (bs, 512, 2, 2)
        x = x.view(x.size()[0], -1)
        return x
        

def get_vgg(d_model):
    vgg = VGG(d_model) #d_model=512
    # temp = torchvision.models.vgg16(pretrained=True)
    # vgg.load_state_dict(temp.state_dict())
    return vgg