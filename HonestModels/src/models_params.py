from errors import InvalidModelError
import copy

# FOR NOW, change here the parameters for the model

##TODO:
# use argparser, when I'm done with debugging


def compute_cnn_fc1_in(conv1, conv2, img_size):
    out_side0 = (
        1 + (img_size - 1 * (conv1[1] - 1) - 1) / conv1[2]
    )  # 1 + (in_size - 1 * (kernel_size - 1) -1)/stride
    out_side0 = out_side0 // 2  # max_pool
    out_side1 = 1 + (out_side0 - 1 * (conv2[1] - 1) - 1) / conv2[2]
    out_maxpool = out_side1 // 2
    return int(
        (out_maxpool**2) * conv2[0]
    )  # this is squared because the image is sequared and so the kernel


## ENCODERS
vit_encoder_params = {
    "num_layers": 1,
    "d_model": 64,
    "num_heads": 8,
    "conv_hidden_dim": 128,
    "patch_size": 7,
    "in_channels": 1,
    "att_dropout_rate": 0.1,
    "dropout_rate": 0.1,
    "max_seq_len": 16,
    "no_embed_classtoken": True,
    "standard1Dpe": False,
    "add_pos_emb": True,
    "class_token": True,
}

cnn_encoder_params = {
    "conv1": (16, 3, 1),  # out_channels, kernel_size, stride
    "conv2": (32, 3, 1),
    "in_channels": 1,
    # "fc1_in": compute_cnn_fc1_in((32, 3, 1), (64, 3, 1), img_size),
    "d_model": 64,
    "dropout": False,
    "silu": True,
}

mlp_encoder_params = {
    # "in_dim": img_size**2,
    "d_model": 500,  # 500 for gonzalos, 1568*2 for multiLP, ... (check)
    "mode": "Gonzalo",  # Choose amongst: mini_mlp, multiLP, Gonzalo, Gonzalo_smaller
}

resnet18_encoder_params = {
    "d_model": 512,
}

vgg16_encoder_params = {
    "d_model": 512,
}


## MODELS

PARAMS = {
    "lr": 0.0001, # 0.001
    "batch_size": 32,
    "epoch_freq": 40,
    "patience": 10,
    "min_delta": 0,
    "scheduler": False,
    "scheduler_step_size": None,
    "scheduler_gamma": None,
    # "val_size": 0.2,
    "epochs": 50, #200
    "model_params": {
        "d_model": 512,
        # "n_classes": 100,
        # "actfun_a": 5,
        # "actfun_b": 1,
        # "large_logits_penal": 1 / 3,
    },
}


## TRAIN DATASET OPTIONS
train_datasets = {
    "cifar100": {"img_size": 32, "n_classes": 100},
    "cifar10": {"img_size": 32, "n_classes": 10},
    "MNIST": {"img_size": 28, "n_classes": 10},
}


def get_params(
    model_name,
    encoder_name,
    traindata_name,
    large_logits_penal=1 / 3,
    custom_act_a=5,
    custom_act_b=1,
    val_size=0.2,
):
    params = copy.deepcopy(PARAMS)
    if "Humble" in model_name:
        params["model_params"]["large_logits_penal"] = large_logits_penal
    if "Humble" in model_name or "Aligned" in model_name:
        params["model_params"]["actfun_a"] = custom_act_a
        params["model_params"]["actfun_b"] = custom_act_b

    if encoder_name == "cnn":
        encoder_params = cnn_encoder_params
        encoder_params["fc1_in"] = compute_cnn_fc1_in(
            cnn_encoder_params["conv1"], cnn_encoder_params["conv2"], train_datasets[traindata_name]["img_size"]
        )
    elif encoder_name == "mlp":
        encoder_params = mlp_encoder_params
        encoder_params["in_dim"] = train_datasets[traindata_name]["img_size"] ** 2
    elif encoder_name == "vit":
        encoder_params = vit_encoder_params
    elif encoder_name == "resnet18":
        encoder_params = resnet18_encoder_params
    elif encoder_name == "resnet18":
        encoder_params = resnet18_encoder_params
    elif encoder_name == "vgg16":
        encoder_params = vgg16_encoder_params
    else:
        raise InvalidModelError("Invalid encoder name")

    params["model_params"]["d_model"] = encoder_params["d_model"]
    params["encoder_params"] = encoder_params
    params["val_size"] = val_size
    params["model_params"]["n_classes"] = train_datasets[traindata_name]["n_classes"]

    assert (
        params["model_params"]["d_model"] == params["encoder_params"]["d_model"]
    ), "d_model has to be the same for both encoder and model"
    return params
