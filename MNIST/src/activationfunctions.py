import torch

class GaussianActivation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, b=1):
        ctx.save_for_backward(input)
        ctx.constant_b = b
        return torch.exp(-(input - 1) ** 2 / b ** 2)

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        b = ctx.constant_b
        grad_input = grad_output * (-2 * (input - 1) / b ** 2) * torch.exp(-(input - 1) ** 2 / b ** 2)
        return grad_input, None  # No gradient for b as it's fixed

# To use the custom activation function in your PyTorch model
def gaussian_activation(input, b):
    return GaussianActivation.apply(input, b)


if __name__=="main":
    # Example usage
    x = torch.tensor([0.5, 1.0, 1.5], requires_grad=True)
    b = torch.tensor(1.0, requires_grad=False)  # Fixed, non-trainable parameter
    y = gaussian_activation(x, b)
    print("Forward pass output:", y)
    y.sum().backward()
    print("Gradient with respect to x:", x.grad)
