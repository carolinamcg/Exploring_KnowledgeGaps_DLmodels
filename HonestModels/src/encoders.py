import torch
from torch import nn
from visiontransformer import EncoderTransformer
from errors import InvalidModelError

class ViT_encoder(nn.Module):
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
        n_classes=10,
        #weight_init="jax",
    ) -> None:
        super(ViT_encoder, self).__init__()

        self.encoder = EncoderTransformer(
            num_layers,
            d_model,
            num_heads,
            conv_hidden_dim,
            patch_size,
            in_channels,
            att_dropout_rate,
            dropout_rate,
            max_seq_len,
            no_embed_classtoken,
            standard1Dpe,
            add_pos_emb,
            class_token,
        )
        self.class_token = class_token
        self.n_classes = n_classes

    def forward(self, x):
        x = self.encoder(x)
        if self.class_token:
            x = x[:, 0, :]
        else:
            x = x.mean(dim=1)  # mean over rows/words/tokens/sequence elements
        return x


# missing conv agent
class CNN_encoder(nn.Module):
    def __init__(
        self,
        conv1=(32, 3, 1),
        conv2=(64, 3, 1),
        in_channels=1,
        fc1_in=9216,
        d_model=128,
        dropout=True,
        silu=True,
    ):
        super(CNN_encoder, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(
            in_channels, conv1[0], conv1[1], conv1[2]
            ),  # in_channels, out_channels, kernel_size, stride
            nn.BatchNorm2d(num_features=conv1[0]),
            nn.SiLU() if silu else nn.ReLU(),
            nn.MaxPool2d(2, stride=None),
        )
        self.conv2 = nn.Sequential(
                nn.Conv2d(
                conv1[0], conv2[0], conv2[1], conv2[2]
                ),  # in_channels, out_channels, kernel_size, stride
                nn.BatchNorm2d(num_features=conv2[0]),
                nn.SiLU() if silu else nn.ReLU(),
                nn.MaxPool2d(2, stride=None),
        )
        
        self.dropout1 = nn.Dropout(0.25) if dropout else nn.Identity()
        self.dropout2 = nn.Dropout(0.5) if dropout else nn.Identity()
        self.fc1 = nn.Sequential(
            nn.Linear(fc1_in, d_model),
            nn.SiLU() if silu else nn.ReLU(),
        )

    def forward(self, x):
        x = self.dropout1(self.conv1(x))
        x = self.dropout2(self.conv2(x))
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        return x
    

class MLP_encoder(nn.Module):
    def __init__(
        self,
        in_dim,
        d_model, 
        mode,
    ) -> None:
        super().__init__()

        if mode == "mini_mlp":
            self.mlp_body = nn.Sequential(
                nn.Flatten(),
                nn.Linear(in_dim, d_model)
            )
        elif mode == "multiLP":
            self.mlp_body = nn.Sequential(
                nn.Flatten(),
                nn.Linear(in_dim, d_model // 2), #out_neurons (d_model // 2) here = 1568 in my previous runs 
                nn.SiLU(),
                nn.Dropout(0.1),
                nn.Linear(d_model // 2, d_model),
                nn.LayerNorm(normalized_shape=d_model),
                nn.Tanh()
            )
        elif mode == "Gonzalo":
            self.mlp_body = nn.Sequential(
                nn.Flatten(),
                nn.Linear(in_dim, 5000),
                nn.ReLU(),
                nn.Linear(5000, 2000),
                nn.ReLU(),
                nn.Linear(2000, d_model), #d_model=500 in my orginal runs
                nn.ReLU()
                )

        elif mode == "Gonzalo_smaller": # Gonzalo_MLP4
            self.encoder = nn.Sequential(
                nn.Flatten(),
                nn.Linear(in_dim, 1000),
                nn.BatchNorm1d(1000),
                nn.ReLU(),
                nn.Dropout(p=0.5),
                nn.Linear(1000, d_model), #d_model=500
                nn.BatchNorm1d(d_model),
                nn.ReLU()
                )
        else:
            raise InvalidModelError("Invalid mode option passed to MLP_encoder. Choose amongst: mini_mlp, multiLP, Gonzalo, Gonzalo_smaller")


    def forward(self, x):
        return self.encoder(x)