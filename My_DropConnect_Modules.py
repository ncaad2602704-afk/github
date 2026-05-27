import torch
import torch.nn as nn
from torch.nn import functional as F, init
import torch.optim as optim
from torchvision import datasets, transforms
import numpy as np
from torch import Tensor
from torch.nn.parameter import Parameter, UninitializedParameter
import math


def generate_tensor_with_random_column_values(rows, cols, num_zeros=None, num_ones=None):
    """
    Generates a PyTorch tensor of a given shape where a specified number of
    random columns are set to 0 and others to 1.

    Args:
        rows (int): The number of rows in the tensor.
        cols (int): The number of columns in the tensor.
        num_zeros (int, optional): The number of columns to set to 0.
                                   If None, a random number of columns will be chosen.
        num_ones (int, optional): The number of columns to set to 1.
                                  If None, the remaining columns after num_zeros will be 1.
                                  If both num_zeros and num_ones are None,
                                  half (approx) will be 0 and half 1.

    Returns:
        torch.Tensor: A tensor with the specified column values.
    """
    if not (num_zeros is None and num_ones is None):
        if num_zeros is None:
            num_zeros = cols - num_ones
        elif num_ones is None:
            num_ones = cols - num_zeros

        if num_zeros + num_ones > cols:
            raise ValueError(f"Number of zeros ({num_zeros}) and ones ({num_ones}) exceeds total columns ({cols}).")
        if num_zeros < 0 or num_ones < 0:
            raise ValueError("Number of zeros or ones cannot be negative.")
    else:
        # If neither is specified, randomly assign approximately half to 0 and half to 1
        num_zeros = torch.randint(0, cols + 1, (1,)).item()
        num_ones = cols - num_zeros


    # Create an empty tensor
    result_tensor = torch.empty(rows, cols)

    # Get all possible column indices
    all_column_indices = torch.randperm(cols)

    # Select indices for zeros
    zero_column_indices = all_column_indices[:num_zeros]

    # Select indices for ones (remaining columns)
    one_column_indices = all_column_indices[num_zeros : num_zeros + num_ones]

    # Assign 0 to selected columns
    if len(zero_column_indices) > 0:
        result_tensor[:, zero_column_indices] = 0.0

    # Assign 1 to selected columns
    if len(one_column_indices) > 0:
        result_tensor[:, one_column_indices] = 1.0

    # If there are any columns left unassigned (e.g., if num_zeros + num_ones < cols),
    # you might want to fill them with a default value or raise an error.
    # For this example, they will retain their initial 'empty' (uninitialized) values.
    # You could explicitly set them to another value if needed:
    # other_columns_indices = all_column_indices[num_zeros + num_ones:]
    # if len(other_columns_indices) > 0:
    #     result_tensor[:, other_columns_indices] = some_other_value

    return result_tensor


class DropConnect_SharedMask(nn.Module): ## Applied same random mask to all input vectors

    __constants__ = ["in_features", "out_features"]
    in_features: int
    out_features: int
    weight: Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        p: float,
        bias: bool = True,
        device=None,
        dtype=None,
    )-> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(
            torch.empty((out_features, in_features), **factory_kwargs)
        )
        if bias:
            self.bias = Parameter(torch.empty(out_features, **factory_kwargs))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()
        self.p = p
        self.mask_weight = None # To store the mask
        self.mask_bias = None # To store the mask
        print(f'weight size: {self.weight.size() }')
        print(f'bias size: {self.bias.size() }')
        # print(f'weight mask size: {self.mask_weight.size() }')
        # print(f'bias mask size: {self.mask_bias.size() }')

    def reset_parameters(self) -> None:
        # Setting a=sqrt(5) in kaiming_uniform is the same as initializing with
        # uniform(-1/sqrt(in_features), 1/sqrt(in_features)). For details, see
        # https://github.com/pytorch/pytorch/issues/57109
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            init.uniform_(self.bias, -bound, bound)

    def forward(self, input: Tensor) -> Tensor:
        if self.training: # Dropout only applies during training
            # print(f'weight size: {input.size() }')
            # _, fan_out = init._calculate_fan_in_and_fan_out(input)
            # print(f'bias size: {fan_out }')

            mask_weight_tensor = torch.rand_like(self.weight, dtype=self.weight.dtype, device=input.device)
            self.mask_weight = (mask_weight_tensor > self.p).float() / (1 - self.p)
            if self.bias is not None:
                mask_bias_tensor = torch.rand_like(self.bias, dtype=self.bias.dtype, device=input.device)
                self.mask_bias = (mask_bias_tensor > self.p).float() / (1 - self.p)
                forward_bias = self.mask_bias * self.bias
                return F.linear(input, self.weight*self.mask_weight, forward_bias)
            else:
                return F.linear(input, self.weight*self.mask_weight, None)
        else:
            return F.linear(input, self.weight, self.bias) # No dropout during evaluation

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"


class DropConnect(nn.Module):     ## Applied random mask to individual input vectors
    __constants__ = ["in_features", "out_features"]
    in_features: int
    out_features: int
    weight: Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        p: float,
        bias: bool = True,
        device=None,
        dtype=None,
    )-> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(
            torch.empty((out_features, in_features), **factory_kwargs)
        )
        if bias:
            self.bias = Parameter(torch.empty(out_features, **factory_kwargs))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()
        self.p = p
        self.mask_weight = None # To store the mask
        self.mask_bias = None # To store the mask
        print(f'weight size: {self.weight.size() }')
        print(f'bias size: {self.bias.size() }')

    def reset_parameters(self) -> None:
        # torch.manual_seed(30) 
        # Setting a=sqrt(5) in kaiming_uniform is the same as initializing with 
        # uniform(-1/sqrt(in_features), 1/sqrt(in_features)). For details, see
        # https://github.com/pytorch/pytorch/issues/57109
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            init.uniform_(self.bias, -bound, bound)

    def forward(self, input: Tensor) -> Tensor:
        # seed_value = 41
        # ensure reproducible random generation
        if self.training: # Dropout only applies during training
            output = torch.zeros(input.size()[0],self.weight.size()[0], device=input.device)
            for k in range(input.size()[0]):
                # torch.manual_seed(seed_value+k) 
                mask_weight_tensor = torch.rand_like(self.weight, dtype=self.weight.dtype, device=input.device)
                self.mask_weight = (mask_weight_tensor > self.p).float() / (1 - self.p)
                # print(self.mask_weight)
                if self.bias is not None:
                    mask_bias_tensor = torch.rand_like(self.bias, dtype=self.bias.dtype, device=input.device)
                    self.mask_bias = (mask_bias_tensor > self.p).float() / (1 - self.p)
                    forward_bias = self.mask_bias * self.bias
                    output[k] = F.linear(input[k], self.weight*self.mask_weight, forward_bias)
                else:
                    output[k] = F.linear(input[k], self.weight*self.mask_weight)
            return output
        else:
            return F.linear(input, self.weight, self.bias) # No dropout during evaluation

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"


class DropInputConnect(nn.Module):     ## Applied random mask to individual input vectors
    __constants__ = ["in_features", "out_features"]
    in_features: int
    out_features: int
    weight: Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        p: float,
        bias: bool = True,
        device=None,
        dtype=None,
    )-> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(
            torch.empty((out_features, in_features), **factory_kwargs)
        )
        if bias:
            self.bias = Parameter(torch.empty(out_features, **factory_kwargs))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()
        self.p = p
        self.mask_weight = None # To store the mask
        self.mask_bias = None # To store the mask
        print(f'weight size: {self.weight.size() }')
        print(f'bias size: {self.bias.size() }')

    def reset_parameters(self) -> None:
        # torch.manual_seed(30) 
        # Setting a=sqrt(5) in kaiming_uniform is the same as initializing with 
        # uniform(-1/sqrt(in_features), 1/sqrt(in_features)). For details, see
        # https://github.com/pytorch/pytorch/issues/57109
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            init.uniform_(self.bias, -bound, bound)

    def forward(self, input: Tensor) -> Tensor:
        # seed_value = 41
        # ensure reproducible random generation
        if self.training: # Dropout only applies during training
            output = torch.zeros(input.size()[0],self.weight.size()[0], device=input.device)
            for k in range(input.size()[0]):
                # torch.manual_seed(seed_value+k) 
                num_zeros = int(self.weight.size()[1]*self.p)
                pp = num_zeros/self.weight.size()[1]
                self.mask_weight = generate_tensor_with_random_column_values(self.weight.size()[0], self.weight.size()[1], num_zeros).to(input.device)/(1 - pp)
                # print(self.mask_weight)
                if self.bias is not None:
                    # mask_bias_tensor = torch.rand_like(self.bias, dtype=self.bias.dtype, device=input.device)
                    # self.mask_bias = (mask_bias_tensor > self.p).float() / (1 - self.p)
                    # forward_bias = self.mask_bias * self.bias
                    # output[k] = F.linear(input[k], self.weight*self.mask_weight, forward_bias)
                    output[k] = F.linear(input[k], self.weight*self.mask_weight, self.mask_bias)
                else:
                    output[k] = F.linear(input[k], self.weight*self.mask_weight)
            return output
        else:
            return F.linear(input, self.weight, self.bias) # No dropout during evaluation

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"

class InspectableDropout(nn.Module):
    def __init__(self, p: float = 0.5, inplace: bool = False):
        super().__init__()
        if p < 0 or p > 1:
            raise ValueError(f"dropout probability has to be between 0 and 1, but got {p}")
        self.p = p
        self.inplace = inplace
        self.mask = None # To store the mask

    def forward(self, input):
        if self.training: # Dropout only applies during training
            # F.dropout returns the masked output, but we can recreate the mask
            # The mask is implicitly generated by F.dropout
            # To get the explicit mask, we can compare the input and output
            
            # This is a common way to implement dropout manually
            # Generate a random tensor with values between 0 and 1
            mask_tensor = torch.rand_like(input, dtype=input.dtype, device=input.device)
            # Create a binary mask based on the dropout probability
            self.mask = (mask_tensor > self.p).float() / (1 - self.p)
            
            # Apply the mask
            output = input * self.mask
            return output
        else:
            return input # No dropout during evaluation