# https://github.com/rwightman/pytorch-image-models/blob/master/timm/models/vision_transformer.py
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np

import math

# from weight_init import *

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
nn_Softargmax = nn.Softmax  # fix wrong name

"""
Missing:
- Save txt with model settings/input arguments
- GATE_PROJ FNN like in Llama2 (check ARChallenge/llama/llama/model.py --> FeedForward class)
- All perks in LLama2? rotatary embeddings, optimizer w/ cossine schedule, RMSNorm, ...
"""


# MHA
class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        d_model,
        num_heads,
        att_dropout_rate=0,
        dropout_rate=0,
        d_input=None,
        qkv_bias=True,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.attn_weights = None
        self.d_model = d_model  # q, k, v dim * num_heads = d_k * num_heads
        if d_input is None:
            d_xq = d_xk = d_xv = d_model
        else:
            d_xq, d_xk, d_xv = d_input  # input embeddings dimensions

        # Make sure that the embedding dimension of model is a multiple of number of heads
        assert d_model % self.num_heads == 0

        self.d_k = (
            d_model // self.num_heads
        )  # dimension of each q, k, and v corresponds to d_model/num_heads
        # = input_emb_dimension / num_heads. So, if d_input=d_model=4 and num_heads=2, W_q = (d_xq, d_model) = (input_embeddings_dim, d_k * num_heads) = (4, 2*2)
        # each sequence element will have 2 queries of dimension 2 (Q = (bs, num_heads, seq_length, d_k) = (bs, 2, n, 2))

        # These are still of dimension d_model. They will be split into number of heads
        self.W_q = nn.Linear(d_xq, d_model, bias=qkv_bias)
        self.W_k = nn.Linear(d_xk, d_model, bias=qkv_bias)

        self.att_dropout = nn.Dropout(p=att_dropout_rate)
        self.proj_dropout = nn.Dropout(p=dropout_rate)

        self.W_v = nn.Linear(
            d_xv, d_model, bias=qkv_bias
        )  # (d_input, d_model)=(d_input, d_k*num_heads)

        # Outputs of all sub-layers need to be of dimension d_model
        self.W_h = nn.Linear(d_model, d_model)

    def save_attn(self, A):
        self.attn_weights = A

    def get_attn(self):
        return self.attn_weights

    def scaled_dot_product_attention(self, Q, K, V, key_padding_mask=None, mask=None):
        batch_size, _, seq_len, _ = Q.size()
        # k_length = K.size(-2)

        # Scaling by d_k so that the soft(arg)max doesnt saturate
        Q = Q / np.sqrt(self.d_k)  # (bs, n_heads, q_length, dim_per_head)
        scores = torch.matmul(Q, K.transpose(2, 3))  # (bs, n_heads, q_length, k_length)

        if mask is not None:  # TODO: finish this code for the decoder mask
            scores = scores.masked_fill(mask == 0, -1e9)
        if key_padding_mask is not None:
            key_padding_mask_expanded = key_padding_mask.view(
                batch_size, 1, 1, seq_len
            ).expand(-1, self.num_heads, -1, -1)
            scores = scores.masked_fill(key_padding_mask_expanded == 0, -1e9)

        A = nn_Softargmax(dim=-1)(scores)  # (bs, n_heads, q_length, k_length)

        self.save_attn(A)

        A = self.att_dropout(A)

        # Get the weighted average of the values
        H = torch.matmul(A, V)  # (bs, n_head1= datasetss, q_length, dim_per_head)

        return H

    def split_heads(self, x, batch_size):
        """
        Split the last dimension into (heads X depth)
        Return after transpose to put in shape (batch_size X num_heads X seq_length X d_k)
        """
        return x.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

    def group_heads(self, x, batch_size):
        """
        Combine the heads again to get (batch_size X seq_length X (num_heads times d_k))
        """
        return (
            x.transpose(1, 2)
            .contiguous()
            .view(batch_size, -1, self.num_heads * self.d_k)
        )

    def forward(self, X_q, X_k, X_v, key_padding_mask=None, mask=None):
        batch_size, _, _ = X_q.size()

        # After transforming, split into num_heads
        Q = self.split_heads(
            self.W_q(X_q), batch_size
        )  # (bs, n_heads, q_length, dim_per_head), dim_per_head = d_k
        K = self.split_heads(
            self.W_k(X_k), batch_size
        )  # (bs, n_heads, k_length, dim_per_head)
        V = self.split_heads(
            self.W_v(X_v), batch_size
        )  # (bs, n_heads, v_length, dim_per_head)
        # print(Q.size(), K.size(), V.size(), self.W_q.weight .size())

        # Calculate the attention weights for each of the heads
        H_cat = self.scaled_dot_product_attention(
            Q, K, V, key_padding_mask=key_padding_mask, mask=mask
        )  # (bs, n_heads, q_length, d_k), (bs, n_heads, q_length, k_length)
        # print(A.size(), H_cat.size())
        # Put all the heads back together by concat
        H_cat = self.group_heads(
            H_cat, batch_size
        )  # (bs, q_length, n_heads*d_k)=(bs, q_length, d_model)
        # print(H_cat.size())
        # Final linear layer
        H = self.W_h(H_cat)  # (bs, q_length, d_model)
        H = self.proj_dropout(H)

        return H


# FEED-FOWARD


class CNN(nn.Module):
    def __init__(self, d_model, hidden_dim, dropout_rate):
        super().__init__()
        self.k1convL1 = nn.Linear(d_model, hidden_dim)
        self.activation = nn.SiLU()  # completly differentiable form of ReLU
        self.dropout1 = nn.Dropout(p=dropout_rate)

        self.k1convL2 = nn.Linear(hidden_dim, d_model)
        self.dropout2 = nn.Dropout(p=dropout_rate)

    def forward(self, x):
        x = self.k1convL1(x)
        x = self.activation(x)
        x = self.dropout1(x)
        x = self.k1convL2(x)
        x = self.dropout2(x)
        return x


# ENCODER

##POSITIONAL EMBEDDING


class PositionalEncoding(nn.Module):
    "Implement the PE function."

    def __init__(self, d_model, embed_len, standard1Dpe=True):
        super(PositionalEncoding, self).__init__()
        if standard1Dpe:
            # self.pe = nn.Identity() # just return the input without any manipulation and can be used to e.g. replace other layers.
            self.create_sinusoidal_embeddings(nb_p=embed_len, dim=d_model)
        else:
            # Learn the positional embeddings while training
            self.pe = nn.Parameter(
                torch.randn(1, embed_len, d_model), requires_grad=True
            )  # *0.02

    def create_sinusoidal_embeddings(self, nb_p, dim):
        pe = torch.zeros(nb_p, dim)
        position = torch.arange(0, nb_p).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2) * -(math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        pe.requires_grad = False
        pe = pe.to(device)
        self.register_buffer("pe", pe)


##INPUT EMBEDDINGS
class Embeddings(nn.Module):
    def __init__(self, d_model, patches_size, in_channels=1):
        """
        Creates the embedding weights usiing convolutionak layers
        Applies these to the input images to simultaneously patch and embedd them
        """
        super().__init__()
        self.d_model = d_model  # embedded_dimensions
        self.patches_size = patches_size

        #self.z = None #output of the embedding layers (input representation)

        # We can merge s2d+emb into a single conv; it's the same.
        # returns image batch=4D array (bs, self.hidden_size, n_patches, n_patches)
        # CHANNELS FIRST
        self.patch_embeddings = nn.Conv2d(
            in_channels=in_channels,
            out_channels=self.d_model,  # embedded_dimensions
            kernel_size=self.patches_size,
            stride=self.patches_size,
            padding="valid",
        )  # no padding, so if h % patches_size !=0, this doesn't
        # consider the excedent rows/columns of the image
        # number of patches = the smaller integer possible in h / patch_size

    def save_z(self, x):
        self.z = x #output of the embedding layers (input representation)
    
    def get_z(self):
        return self.z
    
    def reset_z(self):
        self.z = None

    def forward(self, x):
        self.z = self.patch_embeddings(x)  # word_embeddings
        # bs, c, h, w = x.size() #h and w=n_patches_per_dim
        # Here, x is a grid of embeddings
        
        #self.z.retain_grad()
        #self.save_z(z)
        x = self.z.flatten(2).transpose(
            1, 2
        )  # (bs, c, h, w) --> (bs, c, h*w) --> (bs, h*w, c)
        # CHANNELS LAST
        # turning x into shape (bs, seq_length, d_model)
        return x


##ENCODERLAYER
class EncoderLayer(nn.Module):
    def __init__(
        self, d_model, num_heads, conv_hidden_dim, att_dropout_rate=0, dropout_rate=0
    ):
        super().__init__()

        self.layernorm1 = nn.LayerNorm(normalized_shape=d_model, eps=1e-6)
        self.mha = MultiHeadAttention(
            d_model,
            num_heads,
            att_dropout_rate=att_dropout_rate,
            dropout_rate=dropout_rate,
        )
        # self.mha = torch.nn.MultiheadAttention(d_model, num_heads, dropout=att_dropout_rate, bias=True,
        # add_bias_kv=False, add_zero_attn=False, kdim=None, vdim=None, batch_first=True, device=device, dtype=None)
        # self.dropout1 = nn.Dropout(p=dropout_rate)

        self.layernorm2 = nn.LayerNorm(normalized_shape=d_model, eps=1e-6)
        self.cnn = CNN(d_model, conv_hidden_dim, dropout_rate)

    def forward(self, x, key_padding_mask=None):
        assert x.ndim == 3, f"Expected (batch, seq, hidden) got {x.shape}"

        # Layer norm before MHA = Pre-LN --> gradients will be well-behaved at initialization, no need for LR warm-up
        x_norm1 = self.layernorm1(x)  # (batch_size, input_seq_len, d_model)
        attn_output = self.mha(
            x_norm1, x_norm1, x_norm1, key_padding_mask=key_padding_mask
        )  # (batch_size, input_seq_len, d_model), (bs, n_heads, q_length, k_length)
        x1 = attn_output + x  # x_DO + x

        # Layer norm after adding the residual connection
        x_norm2 = self.layernorm2(x1)  # (batch_size, input_seq_len, d_model)
        # Feed forward
        cnn_output = self.cnn(x_norm2)  # (batch_size, input_seq_len, d_model)
        # Final residual connection
        x2 = x1 + cnn_output  # (batch_size, input_seq_len, d_model)

        return x2


class DecoderLayer(nn.Module):
    def __init__(
        self,
        d_model,
        num_heads,
        conv_hidden_dim,
        att_dropout_rate=0,
        dropout_rate=0,
        eps=1e-6,
    ):
        super().__init__()
        # self.layer_name = layer_name
        self.mha = MultiHeadAttention(
            d_model,
            num_heads,
            att_dropout_rate=att_dropout_rate,
            dropout_rate=dropout_rate,
        )
        self.cnn = CNN(d_model, conv_hidden_dim, dropout_rate)

        self.layernorm1 = nn.LayerNorm(normalized_shape=d_model, eps=eps)
        self.layernorm2 = nn.LayerNorm(normalized_shape=d_model, eps=eps)
        self.layernorm3 = nn.LayerNorm(normalized_shape=d_model, eps=eps)

    def forward(self, y, Henc):
        y_norm1 = self.layernorm1(y)

        # Multi-head attention
        attn_output = self.mha(y_norm1, y_norm1, y_norm1)  # (seq_length, self.d_model)
        # Layer norm after adding the residual connection
        y1 = y + attn_output
        # CROSS-ATTENTION
        y_norm2 = self.layernorm2(y1)
        attn_output_cross = self.mha(y_norm2, Henc, Henc)  # (seq_length, self.d_model)
        y2 = y1 + attn_output_cross

        # Feed forward
        y_norm3 = self.layernorm2(y2)
        cnn_output = self.cnn(y_norm3)  # (seq_length, self.d_model)
        y3 = y2 + cnn_output  # (seq_length, self.d_model)

        return y3


###Encoder-only model
##ENCODER
class EncoderTransformer(nn.Module):
    def __init__(
        self,
        num_layers,
        d_model,
        num_heads,
        conv_hidden_dim,
        patch_size,
        in_channels=1,
        att_dropout_rate=0.1,
        dropout_rate=0.1,
        max_seq_len=28,
        no_embed_classtoken=True,
        standard1Dpe=True,
        add_pos_emb=True,
        class_token=True,
    ):
        # embed_len = num_patches
        super().__init__()

        # ENCODER SETTINGS
        self.d_model = d_model
        self.num_layers = num_layers
        self.add_pos_emb = add_pos_emb
        self.cls_token = (
            nn.Parameter(torch.randn(1, 1, d_model)) if class_token else None
        )
        num_prefix_tokens = 1 if (class_token and not no_embed_classtoken) else 0
        self.no_embed_classtoken = (
            no_embed_classtoken  # if True, we don't had pos_embedding to CLS token
        )

        #     - LAYERS
        self.embedding = Embeddings(d_model, patch_size, in_channels)
        self.pos_embed = (
            PositionalEncoding(d_model, max_seq_len + num_prefix_tokens, standard1Dpe)
            if add_pos_emb
            else nn.Identity()
        )
        self.pos_dropout = nn.Dropout(p=dropout_rate)

        self.enc_layers = nn.ModuleList()
        for _ in range(num_layers):
            self.enc_layers.append(
                EncoderLayer(
                    d_model,
                    num_heads,
                    conv_hidden_dim,
                    att_dropout_rate=att_dropout_rate,
                    dropout_rate=dropout_rate,
                )
            )

        self.LayerNorm_embeddings = nn.LayerNorm(d_model, eps=1e-12)
        self.LayerNorm = nn.LayerNorm(d_model, eps=1e-12)

    def _pos_embed(self, x):
        bs, _, _ = x.size()

        if self.cls_token is not None:
            if self.no_embed_classtoken:
                # deit-3, updated JAX (big vision)
                # position embedding does not overlap with class token, add then concat
                x = x + self.pos_embed.pe  # [:, :x.size(1), :]
                x = torch.cat((self.cls_token.expand(bs, -1, -1), x), dim=1)
            else:
                # original timm, JAX, and deit vit impl
                # pos_embed has entry for class token, concat then add
                x = torch.cat((self.cls_token.expand(bs, -1, -1), x), dim=1)
                x = x + self.pos_embed.pe  # [:, :x.size(1), :]

        else:  # if there's no cls_token
            x = x + self.pos_embed.pe

        x = self.LayerNorm_embeddings(x)
        return self.pos_dropout(x)


    def forward(self, x):
        x = self.embedding(x)  # Transform to (batch_size, input_seq_length, d_model)
        if self.add_pos_emb:
            x = self._pos_embed(x)
        elif self.cls_token is not None:
            bs, _, _ = x.shape
            x = torch.cat((self.cls_token.expand(bs, -1, -1), x), dim=1)

        for i in range(self.num_layers):
            x = self.enc_layers[i](x)

        x = self.LayerNorm(x)
        return x  # (batch_size, input_seq_len, d_model)
