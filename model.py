"""Convolutional network for EuroSAT, written by hand on top of torch tensors.

torch supplies tensors, autograd and the Parameter type. Every layer, the
forward pass and the weight initialisation are written here.
"""
import math

import torch
from torch.nn import Parameter


class Module:
    """Minimal base class: finds parameters and buffers by walking attributes."""

    training = True
    _buffers = ()  # names of attributes that are saved but not trained

    def __call__(self, *args):
        return self.forward(*args)

    def forward(self, x):
        raise NotImplementedError

    def _children(self):
        """Yield (name, module) for sub-modules held directly or inside lists."""
        for name, value in vars(self).items():
            if isinstance(value, Module):
                yield name, value
            elif isinstance(value, (list, tuple)):
                for i, item in enumerate(value):
                    if isinstance(item, Module):
                        yield f"{name}.{i}", item

    def _modules(self, prefix=""):
        yield prefix, self
        for name, child in self._children():
            yield from child._modules(f"{prefix}{name}.")

    def parameters(self):
        return [v for _, m in self._modules() for v in vars(m).values()
                if isinstance(v, Parameter)]

    def state_dict(self):
        """Weights and buffers keyed by their dotted path (live references)."""
        state = {}
        for prefix, m in self._modules():
            for name, value in vars(m).items():
                if isinstance(value, Parameter) or name in m._buffers:
                    state[prefix + name] = value.detach()
        return state

    def load_state_dict(self, state):
        own = self.state_dict()
        if own.keys() != state.keys():
            raise KeyError(f"state_dict mismatch: {sorted(own.keys() ^ state.keys())}")
        with torch.no_grad():
            for key, tensor in own.items():
                if tensor.shape != state[key].shape:
                    raise ValueError(f"shape mismatch for {key}")
                tensor.copy_(state[key])

    def train(self, mode=True):
        for _, m in self._modules():
            m.training = mode
        return self

    def eval(self):
        return self.train(False)

    def to(self, device):
        # Parameters are moved in place so an optimiser keeps the same objects.
        for _, m in self._modules():
            for name, value in vars(m).items():
                if isinstance(value, Parameter):
                    value.data = value.data.to(device)
                elif name in m._buffers:
                    setattr(m, name, value.to(device))
        return self

    def zero_grad(self):
        for p in self.parameters():
            p.grad = None


class Conv2D(Module):
    """Convolution by im2col: cut the image into patches, then one matrix product."""

    def __init__(self, in_ch, out_ch, k=3, stride=1, pad=1):
        self.k, self.stride, self.pad = k, stride, pad
        fan_in = in_ch * k * k
        # He initialisation keeps the signal variance stable through ReLU layers.
        self.weight = Parameter(torch.randn(out_ch, fan_in) * math.sqrt(2 / fan_in))
        self.bias = Parameter(torch.zeros(out_ch))

    def forward(self, x):
        n, c, h, w = x.shape
        p, k, s = self.pad, self.k, self.stride
        padded = x.new_zeros(n, c, h + 2 * p, w + 2 * p)
        padded[:, :, p:p + h, p:p + w] = x
        patches = padded.unfold(2, k, s).unfold(3, k, s)   # (N, C, H', W', k, k)
        out_h, out_w = patches.shape[2], patches.shape[3]
        cols = patches.permute(0, 1, 4, 5, 2, 3).reshape(n, c * k * k, out_h * out_w)
        out = torch.matmul(self.weight, cols) + self.bias[:, None]
        return out.reshape(n, -1, out_h, out_w)


class MaxPool2D(Module):
    """Keeps the strongest response in each window and halves the resolution."""

    def __init__(self, k=2, stride=2):
        self.k, self.stride = k, stride

    def forward(self, x):
        return x.unfold(2, self.k, self.stride).unfold(3, self.k, self.stride).amax(dim=(-2, -1))


class GlobalAvgPool(Module):
    """One number per channel: far fewer weights than a large dense layer."""

    def forward(self, x):
        return x.mean(dim=(2, 3))


class Flatten(Module):
    """(N, ...) to (N, features). Global pooling already does this in EuroSATNet."""

    def forward(self, x):
        return x.reshape(x.shape[0], -1)


class ReLU(Module):
    """Cheap non-linearity that does not saturate for positive inputs."""

    def forward(self, x):
        return x.clamp(min=0)


class BatchNorm2D(Module):
    """Normalises each channel so that training tolerates a larger learning rate."""

    _buffers = ("running_mean", "running_var")

    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        self.eps, self.momentum = eps, momentum
        self.gamma = Parameter(torch.ones(num_features))
        self.beta = Parameter(torch.zeros(num_features))
        self.running_mean = torch.zeros(num_features)
        self.running_var = torch.ones(num_features)

    def forward(self, x):
        if self.training:
            mean = x.mean(dim=(0, 2, 3))
            var = x.var(dim=(0, 2, 3), unbiased=False)
            with torch.no_grad():
                count = x.numel() / x.shape[1]
                m = self.momentum
                self.running_mean.mul_(1 - m).add_(m * mean)
                # The running estimate uses the unbiased variance.
                self.running_var.mul_(1 - m).add_(m * var * count / (count - 1))
        else:
            mean, var = self.running_mean, self.running_var
        x = (x - mean[:, None, None]) / torch.sqrt(var[:, None, None] + self.eps)
        return x * self.gamma[:, None, None] + self.beta[:, None, None]


class Dropout(Module):
    """Inverted dropout: rescale while training so inference needs no change."""

    def __init__(self, p=0.5):
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        keep = (torch.rand_like(x) >= self.p).to(x.dtype)
        return x * keep / (1 - self.p)


class Linear(Module):
    """Dense layer that maps pooled features to class scores."""

    def __init__(self, in_features, out_features):
        self.weight = Parameter(
            torch.randn(out_features, in_features) * math.sqrt(2 / in_features))
        self.bias = Parameter(torch.zeros(out_features))

    def forward(self, x):
        return torch.matmul(x, self.weight.t()) + self.bias


class EuroSATNet(Module):
    """Four conv blocks, global pooling and one linear layer (242,826 parameters)."""

    def __init__(self, num_classes=10):
        self.layers = [
            Conv2D(3, 32), BatchNorm2D(32), ReLU(), MaxPool2D(),      # 64 -> 32
            Conv2D(32, 64), BatchNorm2D(64), ReLU(), MaxPool2D(),     # 32 -> 16
            Conv2D(64, 128), BatchNorm2D(128), ReLU(), MaxPool2D(),   # 16 -> 8
            Conv2D(128, 128), BatchNorm2D(128), ReLU(), GlobalAvgPool(),
            Dropout(0.3),
            Linear(128, num_classes),
        ]

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


if __name__ == "__main__":
    torch.manual_seed(42)
    net = EuroSATNet()
    count = sum(p.numel() for p in net.parameters())
    assert count == 242_826, count
    out = net(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 10), out.shape
    # A plain sum is enough to check that gradients reach every parameter.
    loss = out.logsumexp(1).mean() - out[:, 0].mean()
    loss.backward()
    assert all(p.grad is not None for p in net.parameters())
    print(f"OK: {count:,} trainable parameters, output {tuple(out.shape)}")
