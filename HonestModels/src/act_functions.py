import torch
from torch import nn


class CustomSigmoid(nn.Module):
    def __init__(self, a=5, b=1):  # a=2, b=-3
        super(CustomSigmoid, self).__init__()
        self.a = a  # if negative, sigmoid has the usual shape, otherwise it's inverted
        self.b = b

    def forward(self, x):
        """
        This sigmoid curve is inverted, so high positive values saturate at 0, and
        values <=0 saturate at 1. So, for gt label == 1, the predicted logits need
        to be 0, such that in BCE loss=-1*log(sigmoid(z))=-1*log(1)=0
        """
        return 1 / (1 + torch.exp(self.a * (x - self.b)))


class ScalarProjActivation(nn.Module):
    def __init__(self, a=4, b=1):  # a=2, b=-3
        super(ScalarProjActivation, self).__init__()
        self.a = a
        self.b = b

    def forward(self, cossim, x):
        """
        This sigmoid curve is inverted, so high positive values saturate at 0, and
        values <=0 saturate at 1. X values are the norm of the rejection vectors, therefore, the closer to 0
        the highest the score. The sigmoid shape can be seen across x, but its scale is dependent on cossim
        """
        # +1 --> shift cossim to positive values only, to not have negative activation outputs
        return ((cossim+1) / 2) / (1 + torch.exp(self.a * (cossim+1) * (x - self.b)))