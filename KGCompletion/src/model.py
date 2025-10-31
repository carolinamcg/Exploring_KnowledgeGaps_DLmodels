import torch
from torch import nn
import torch.nn.functional as F
import math

try:
    from typing import Literal
except ImportError:
    from typing_extensions import Literal


from transformer import EncoderTransformer
from heads import RELClassifier, TAILClassifier
from customBERT import MyBertModel
from initializations import (
    named_apply,
    get_init_weights_vit,
    trunc_normal_,
    init_weights_convagent_xavier,
    init_weights_convagent_He,
    init_weights_rnn,
)


class KGCModel(nn.Module):
    def __init__(
        self,
        num_layers,
        d_model,
        num_heads,
        conv_hidden_dim,
        n_rels,
        n_tails,
        hrtproj_dim,
        tok_vocab_size,
        type_vocab_size=None,
        att_dropout_rate=0.1,
        dropout_rate=0.1,
        max_seq_len=6,
        no_embed_classtoken=True,
        train_embedds=True,
        standard1Dpe=True,
        add_pos_emb=True,
        class_token=True,
        weight_init="skip",
        rel_classification=False,
        add_head_rel=False,
    ):
        super().__init__()

        self.transformer_encoder = EncoderTransformer(
            num_layers,
            d_model,
            num_heads,
            conv_hidden_dim,
            att_dropout_rate,
            dropout_rate,
            max_seq_len,
            no_embed_classtoken,
            train_embedds,
            standard1Dpe,
            tok_vocab_size,
            type_vocab_size,
            add_pos_emb,
            class_token,
        )

        self.ConceptProjector = nn.Linear(d_model, hrtproj_dim)
        self.rel_classification = rel_classification
        if self.rel_classification:
            self.rel_head = RELClassifier(hrtproj_dim, n_rels)
        self.add = add_head_rel  # if we want to separately compute eh and er and then sum them to have et.
        # if False, we get et by avg pooling all head and rel tokens
        self.tail_head = TAILClassifier(hrtproj_dim, n_tails)
        self.num_classes = (
            n_tails  # TODO: fix this when we have 2 heads (1 head bias per head)
        )

        # weight_init: 'skip', 'jax', 'jax_nlhb', 'moco', ''
        if weight_init != "skip":
            self.init_weights(weight_init)
        else:
            print("Random Normalization")

    def init_weights(
        self, mode: Literal["jax", "jax_nlhb", "moco", "He", "xaviernormal", ""] = ""
    ) -> None:
        assert mode in ("jax", "jax_nlhb", "moco", "He", "xaviernormal", "")
        head_bias = -math.log(self.num_classes) if "nlhb" in mode else 0.0
        trunc_normal_(self.transformer_encoder.pos_embed.pe, std=0.02)
        if self.transformer_encoder.cls_token is not None:
            nn.init.normal_(self.cls_token, std=1e-6)
        print(f"  ---> Initializing now with {mode}")
        named_apply(get_init_weights_vit(mode, head_bias), self)

    def eh_plus_er(self, x, token_type_ids):
        bs, seq_len, dim = x.shape
        # produce h and r embeddings by averaging all tokens and projecting to KG space
        type_ids_mask = token_type_ids.view(bs, seq_len, 1).expand(-1, -1, dim)
        head_tokens = x.masked_fill(
            type_ids_mask != 1, 0
        )  # head tokens have type==0 same as padding, but now that we've zeroed out padd tokens, we can do this to just get the head tokens as non zero)
        rel_tokens = x.masked_fill(type_ids_mask != 2, 0)  # rel tokens have type==1
        # for mean computation
        n_head_tokens = (token_type_ids == 1).sum(dim=1).unsqueeze(-1)  # (bs,1)
        n_rel_tokens = (token_type_ids == 2).sum(dim=1).unsqueeze(-1)
        avg_head = torch.sum(head_tokens, dim=1)  # shape = (bs, d_model)
        avg_head /= n_head_tokens
        avg_rel = torch.sum(rel_tokens, dim=1)  # shape = (bs, d_model)
        avg_rel /= n_rel_tokens
        eh = self.ConceptProjector(avg_head)  # shape = (bs, d_model)
        er = self.ConceptProjector(avg_rel)  # shape = (bs, d_model)

        pred_tail_embedding = torch.add(eh, er)  # head_embbeding + rel_embedding
        tail_class_preds = self.tail_head(pred_tail_embedding)
        del (
            head_tokens,
            rel_tokens,
            n_head_tokens,
            n_rel_tokens,
            avg_head,
            avg_rel,
            pred_tail_embedding,
        )
        if self.rel_classification:
            rel_class_preds = self.rel_head(er)
            del er
            return rel_class_preds, tail_class_preds
        else:
            return tail_class_preds

    def ehr(self, x, attention_mask):
        bs, seq_len, dim = x.shape
        ## avg pool all of it instead
        padd_mask = attention_mask.view(bs, seq_len, 1).expand(-1, -1, dim)
        hr_tokens = x.masked_fill(padd_mask == 0, 0)  # ignore padding tokens
        avg_hr = torch.sum(hr_tokens, dim=1)  # shape = (bs, d_model)
        n_hr_tokens = attention_mask.sum(dim=-1).unsqueeze(-1)
        avg_hr /= n_hr_tokens
        ehr = self.ConceptProjector(avg_hr)  # shape = (bs, d_model)

        tail_class_preds = self.tail_head(ehr)
        return tail_class_preds

    def forward(self, input_tokens, token_type_ids, attention_mask):
        x = self.transformer_encoder(
            input_tokens.long(),
            token_type_ids=token_type_ids,
            key_padding_mask=attention_mask,
        )

        if self.add:
            if self.rel_classification:
                rel_class_preds, tail_class_preds = self.eh_plus_er(x, token_type_ids)
                return rel_class_preds, tail_class_preds

            else:
                tail_class_preds = self.eh_plus_er(x, token_type_ids)
                return tail_class_preds
        else:
            tail_class_preds = self.ehr(x, attention_mask)
            return tail_class_preds

    def compute_loss(self, out, y_rel, y_tail, w=1):
        if self.rel_classification:
            c_loss = self.rel_head.compute_loss(out[0], y_rel)
            t_loss = self.tail_head.compute_loss(out[1], y_tail)
            return (w * t_loss + c_loss) / 2
        else:
            return self.tail_head.compute_loss(out, y_tail)

    def reset_metrics(self):
        self.tail_head.reset_metrics()
        if self.rel_classification:
            self.rel_head.reset_metrics()

    def get_metrics(self):
        m = self.tail_head.get_metrics()
        if self.rel_classification:
            mc = self.rel_head.get_metrics()
            return mc | m
        else:
            return m


class KGCBERTModel(nn.Module):
    def __init__(
        self,
        d_model,
        hrtproj_dim,
        n_rels,
        n_tails,
        bert_model,
        dir_path,
        rel_classification=None,
        add_head_rel=False,
    ):
        super().__init__()

        self.transformer_encoder = MyBertModel.from_pretrained(
            bert_model, dir_path=dir_path
        )

        self.ConceptProjector = nn.Linear(d_model, hrtproj_dim)
        self.rel_classification = rel_classification
        if self.rel_classification:
            self.rel_head = RELClassifier(hrtproj_dim, n_rels)
        self.add = add_head_rel  # if we want to separately compute eh and er and then sum them to have et.
        # if False, we get et by avg pooling all head and rel tokens
        self.tail_head = TAILClassifier(hrtproj_dim, n_tails)

    def eh_plus_er(self, x, token_type_ids):
        bs, seq_len, dim = x.shape
        # produce h and r embeddings by averaging all tokens and projecting to KG space
        type_ids_mask = token_type_ids.view(bs, seq_len, 1).expand(-1, -1, dim)
        head_tokens = x.masked_fill(
            type_ids_mask != 1, 0
        )  # head tokens have type==0 same as padding, but now that we've zeroed out padd tokens, we can do this to just get the head tokens as non zero)
        rel_tokens = x.masked_fill(type_ids_mask != 2, 0)  # rel tokens have type==1
        # for mean computation
        n_head_tokens = (token_type_ids == 1).sum(dim=1).unsqueeze(-1)  # (bs,1)
        n_rel_tokens = (token_type_ids == 2).sum(dim=1).unsqueeze(-1)
        avg_head = torch.sum(head_tokens, dim=1)  # shape = (bs, d_model)
        avg_head /= n_head_tokens
        avg_rel = torch.sum(rel_tokens, dim=1)  # shape = (bs, d_model)
        avg_rel /= n_rel_tokens
        eh = self.ConceptProjector(avg_head)  # shape = (bs, d_model)
        er = self.ConceptProjector(avg_rel)  # shape = (bs, d_model)

        pred_tail_embedding = torch.add(eh, er)  # head_embbeding + rel_embedding
        tail_class_preds = self.tail_head(pred_tail_embedding)
        del (
            head_tokens,
            rel_tokens,
            n_head_tokens,
            n_rel_tokens,
            avg_head,
            avg_rel,
            pred_tail_embedding,
        )
        if self.rel_classification:
            rel_class_preds = self.rel_head(er)
            del er
            return rel_class_preds, tail_class_preds
        else:
            return tail_class_preds

    def ehr(self, x, attention_mask):
        bs, seq_len, dim = x.shape
        ## avg pool all of it instead
        padd_mask = attention_mask.view(bs, seq_len, 1).expand(-1, -1, dim)
        hr_tokens = x.masked_fill(padd_mask == 0, 0)  # ignore padding tokens
        avg_hr = torch.sum(hr_tokens, dim=1)  # shape = (bs, d_model)
        n_hr_tokens = attention_mask.sum(dim=-1).unsqueeze(-1)
        avg_hr /= n_hr_tokens
        ehr = self.ConceptProjector(avg_hr)  # shape = (bs, d_model)

        tail_class_preds = self.tail_head(ehr)
        return tail_class_preds

    def forward(self, input_tokens, token_type_ids, attention_mask):
        x = self.transformer_encoder(
            input_tokens.long(),
            token_type_ids=token_type_ids,
            attention_mask=attention_mask,
        )

        if self.add:
            if self.rel_classification:
                rel_class_preds, tail_class_preds = self.eh_plus_er(x, token_type_ids)
                return rel_class_preds, tail_class_preds

            else:
                tail_class_preds = self.eh_plus_er(x, token_type_ids)
                return tail_class_preds
        else:
            tail_class_preds = self.ehr(x, attention_mask)
            return tail_class_preds

    def compute_loss(self, out, y_rel, y_tail, w=1):
        if self.rel_classification:
            c_loss = self.rel_head.compute_loss(out[0], y_rel)
            t_loss = self.tail_head.compute_loss(out[1], y_tail)
            return (w * t_loss + c_loss) / 2
        else:
            return self.tail_head.compute_loss(out, y_tail)

    def reset_metrics(self):
        self.tail_head.reset_metrics()
        if self.rel_classification:
            self.rel_head.reset_metrics()

    def get_metrics(self):
        m = self.tail_head.get_metrics()
        if self.rel_classification:
            mc = self.rel_head.get_metrics()
            return mc | m
        else:
            return m


class KGCModel_CLSToken(nn.Module):
    def __init__(
        self,
        num_layers,
        d_model,
        num_heads,
        conv_hidden_dim,
        n_tails,
        hrtproj_dim,
        tok_vocab_size,
        type_vocab_size=None,
        att_dropout_rate=0.1,
        dropout_rate=0.1,
        max_seq_len=6,
        no_embed_classtoken=True,
        train_embedds=True,
        standard1Dpe=True,
        add_pos_emb=True,
        weight_init="skip",
    ):
        super().__init__()
        #  Learning our own CLS token from scratch (torch.randn). I'm not attaching
        #   BERT's CLS token id ([101]) and expect the 102th row in nn.Embeddings to learn it
        #   properly. Maybe it gives the same result, but, since this is a small model and not
        #   trained like BERT, I don't know if this postition in the embedding will bias it
        #   (does the order of words in the embeddings' table have a meaning?)
        #   and give the sense that this token it's just another normal word in the sentence (?)
        self.transformer_encoder = EncoderTransformer(
            num_layers,
            d_model,
            num_heads,
            conv_hidden_dim,
            att_dropout_rate,
            dropout_rate,
            max_seq_len,
            no_embed_classtoken,
            train_embedds,
            standard1Dpe,
            tok_vocab_size,
            type_vocab_size,
            add_pos_emb,
            class_token=True,
        )

        self.ConceptProjector = nn.Linear(d_model, hrtproj_dim)
        self.tail_head = TAILClassifier(hrtproj_dim, n_tails)
        self.num_classes = (n_tails,)

        # weight_init: 'skip', 'jax', 'jax_nlhb', 'moco', ''
        if weight_init != "skip":
            self.init_weights(weight_init)
        else:
            print("Random Normalization")

    def init_weights(self, mode: Literal["jax", "jax_nlhb", "moco", ""] = "") -> None:
        assert mode in ("jax", "jax_nlhb", "moco", "")
        head_bias = -math.log(self.num_classes) if "nlhb" in mode else 0.0
        trunc_normal_(self.transformer_encoder.pos_embed.pe, std=0.02)
        if self.transformer_encoder.cls_token is not None:
            nn.init.normal_(self.cls_token, std=1e-6)
        print(f"  ---> Initializing now with {mode}")
        named_apply(get_init_weights_vit(mode, head_bias), self)

    def forward(self, input_tokens, token_type_ids, attention_mask):
        x = self.transformer_encoder(
            input_tokens.long(),
            token_type_ids=token_type_ids,
            key_padding_mask=attention_mask,
        )
        tail_class_token = self.ConceptProjector(x[:, 0, :])
        tail_class_preds = self.tail_head(tail_class_token)  # CLS TOKEN only
        del tail_class_token
        return tail_class_preds

    def compute_loss(self, out, y_rel, y_tail, w=1):
        return self.tail_head.compute_loss(out, y_tail)

    def reset_metrics(self):
        self.tail_head.reset_metrics()

    def get_metrics(self):
        m = self.tail_head.get_metrics()
        return m


class ConvolutionalAgent(nn.Module):
    def __init__(
        self,
        d_model,
        n_tails,
        hrtproj_dim,
        dropout_rate=0.1,
        weight_init="skip",
    ):
        super(ConvolutionalAgent, self).__init__()

        self.token_embeddings = nn.Conv1d(1, d_model, 1)

        self.conv1 = nn.Conv1d(d_model, d_model, 3, padding="same")
        self.batch_norm1 = nn.BatchNorm1d(d_model)
        self.act1 = nn.SiLU()
        self.maxpool = nn.MaxPool1d(
            2, stride=2
        )  # padding input tokens are 0, so this will ignore them (hopefully)
        self.conv2 = nn.Conv1d(d_model, d_model * 2, 3, padding="same")
        self.batch_norm2 = nn.BatchNorm1d(d_model * 2)
        self.act2 = nn.SiLU()
        self.conv3 = nn.Conv1d(d_model * 2, d_model * 2, 3, padding="same")
        self.batch_norm3 = nn.BatchNorm1d(d_model * 2)
        self.act3 = nn.SiLU()
        self.conv4 = nn.Conv1d(d_model * 2, d_model * 4, 3, padding="same")
        self.batch_norm4 = nn.BatchNorm1d(d_model * 4)
        self.act4 = nn.Tanh()
        # transformer's MLP logic
        self.featuredetector = nn.Linear(d_model * 4, d_model * 8)
        self.act_feat = nn.SiLU()
        self.feature2Concept = nn.Linear(d_model * 8, hrtproj_dim)
        self.tail_head = TAILClassifier(hrtproj_dim, n_tails)  # tail prediction

        # weight_init: 'skip', 'jax', 'jax_nlhb', 'moco', ''
        if weight_init != "skip":
            self.init_weights(weight_init)
        else:
            print("Random Normalization")

    def init_weights(self, mode: Literal["xavier", "He"] = "") -> None:
        assert mode in ("xavier", "He")
        if mode == "xavier":
            self.apply(init_weights_convagent_xavier)
        elif mode == "He":
            self.apply(init_weights_convagent_He)

    # TODO: I don't need the SEP tokens in the input here, do I?
    def forward(self, input_tokens, token_type_ids, attention_mask):
        # x_type =  token_type_ids + attention_mask #cause token_type_ids are 0 and 1, and head type is the same as pad type right now
        # this is for the transformer attention, where the token tipe size=2 and we have a key padding mask to ignore pad tokens
        # but here we don't, so I wont the model to learn that the 0's in x_type are useless
        # x, x_type = input_tokens.unsqueeze(1), x_type.unsqueeze(1) #conv and batchnorm: channel go first (bs, 1, seq_len)
        x = input_tokens.unsqueeze(1)
        x = self.token_embeddings(
            x.float()
        )  # + self.token_type_embeddings(x_type.float())
        # x = self.layernorm(x.transpose(1,2))
        x = self.act1(self.batch_norm1(self.conv1(x)))  # .transpose(1,2)
        x = self.maxpool(x)  # (bs, d_model, seq_len//2) -> seq_len//2=152/2=76
        x = self.act2(self.batch_norm2(self.conv2(x)))
        x = self.act3(self.batch_norm3(self.conv3(x)))  #
        x = self.maxpool(x)  # (bs, d_model*2, seq_len//4) -> seq_len//4=152/4=38
        x = self.act4(self.batch_norm4(self.conv4(x)))  # (bs, d_model*4, seq_len//4)
        # 144
        x = self.act_feat(
            self.featuredetector(x.transpose(1, 2))
        )  # (bs, seq_len//4, d_model*8)
        x = torch.mean(x, dim=1)  # (bs, d_model*8)
        # x = self.avgpool(x) #(bs, d_model*4, 1)
        x = self.feature2Concept(x)  # (bs, d_model*2) #.squeeze(2)
        tail_class_preds = self.tail_head(x)
        return tail_class_preds

    def compute_loss(self, out, y_rel, y_tail, w=1):
        return self.tail_head.compute_loss(out, y_tail)

    def reset_metrics(self):
        self.tail_head.reset_metrics()

    def get_metrics(self):
        return self.tail_head.get_metrics()


class LSTMTagger(nn.Module):
    def __init__(
        self,
        d_model,
        n_tails,
        hrtproj_dim,
        hidden_dim,
        vocab_size,
        num_layers=1,
        conv_block=False,
        bidirectional=False,
        weight_init="skip",
    ):
        super(LSTMTagger, self).__init__()

        self.token_embeddings = nn.Embedding(vocab_size, d_model)  # padding_idx=0
        if conv_block:
            lstm_indim = d_model * 2
            self.conv_backbone = nn.Sequential(
                nn.Conv1d(d_model, d_model, 3, padding="same"),
                nn.BatchNorm1d(d_model),
                nn.SiLU(),
                nn.Conv1d(d_model, d_model * 2, 3, padding="same"),
                nn.BatchNorm1d(d_model * 2),
                nn.SiLU(),
            )
        else:
            lstm_indim = d_model
            self.conv_backbone = None

        self.bidirectional = bidirectional
        self.hidden_dim = hidden_dim
        self.lstm = nn.LSTM(
            lstm_indim,
            hidden_dim,
            num_layers=num_layers,
            bidirectional=bidirectional,
            batch_first=True,
        )

        self.featuredetector = nn.Linear(hidden_dim, hidden_dim * 2)
        self.act_feat = nn.SiLU()
        self.feature2Concept = nn.Linear(hidden_dim * 2, hrtproj_dim)
        # self.ConceptProjector = nn.Linear(hidden_dim, hrtproj_dim)
        self.tail_head = TAILClassifier(hrtproj_dim, n_tails)  # tail prediction

    def forward(self, input_tokens, token_type_ids, attention_mask):
        x = self.token_embeddings(input_tokens)
        if self.conv_backbone:
            x = self.conv_backbone(x.transpose(1, 2).float())  # (bs, seq_len, d_model)
            x = x.transpose(1, 2)

        x, _ = self.lstm(x)  # (bs, seq_len, hidden_dim)
        # We only use the output of the LSTM at the last time step
        # This represents the entire sentence's information
        if self.bidirectional:
            # each output position will have 2*hidden_size features: first half forward and second backward
            x_back = x[:, 0, self.hidden_dim :]
            x_forward = x[:, -1, : self.hidden_dim]
            # x = torch.cat((x_forward, x_back), dim=1)
            x = (x_forward + x_back) / 2
        else:
            x = x[
                :, -1, :
            ]  # the last postion will be computed accounting for the info of all previous postions (hidden states)
        x = self.act_feat(self.featuredetector(x))  # (bs, hidden_dim*2)
        x = self.feature2Concept(x)  # (bs, hrtproj_dim)
        tail_class_preds = self.tail_head(x)  # (bs, n_tails)
        return tail_class_preds

    def compute_loss(self, out, y_rel, y_tail, w=1):
        return self.tail_head.compute_loss(out, y_tail)

    def reset_metrics(self):
        self.tail_head.reset_metrics()

    def get_metrics(self):
        return self.tail_head.get_metrics()


class MLP(nn.Module):
    def __init__(
        self,
        d_model,
        n_tails,
        hrtproj_dim,
        vocab_size,
        weight_init="skip",
    ):
        super(MLP, self).__init__()

        self.token_embeddings = nn.Embedding(vocab_size, d_model)

        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.LayerNorm(normalized_shape=d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model * 4),
            nn.LayerNorm(normalized_shape=d_model * 4),
            nn.SiLU(),
            nn.Linear(d_model * 4, d_model * 8),
            nn.LayerNorm(normalized_shape=d_model * 8),
            nn.Tanh(),
        )

        self.featuredetector = nn.Linear(d_model * 8, d_model * 2)
        self.act_feat = nn.SiLU()
        self.feature2Concept = nn.Linear(d_model * 2, hrtproj_dim)
        # self.ConceptProjector = nn.Linear(hidden_dim, hrtproj_dim)
        self.tail_head = TAILClassifier(hrtproj_dim, n_tails)  # tail prediction

    def forward(self, input_tokens, token_type_ids, attention_mask):
        x = self.token_embeddings(input_tokens)
        x = self.mlp(x)

        x = self.act_feat(self.featuredetector(x))  # (bs, hidden_dim*2)
        x = torch.mean(x, dim=1)
        x = self.feature2Concept(x)  # (bs, hrtproj_dim)
        tail_class_preds = self.tail_head(x)  # (bs, n_tails)
        return tail_class_preds

    def compute_loss(self, out, y_rel, y_tail, w=1):
        return self.tail_head.compute_loss(out, y_tail)

    def reset_metrics(self):
        self.tail_head.reset_metrics()

    def get_metrics(self):
        return self.tail_head.get_metrics()


# https://pytorch.org/tutorials/intermediate/char_rnn_classification_tutorial
class RNN(nn.Module):
    def __init__(
        self,
        max_len,
        vocab_size,
        d_model,
        hidden_size,
        n_tails,
        weight_init="skip",
    ):
        super(RNN, self).__init__()

        self.hidden_size = hidden_size
        self.max_len = max_len
        self.token_embeddings = nn.Embedding(vocab_size, d_model)

        self.hidden0 = nn.Parameter(torch.zeros(1, hidden_size), requires_grad=False)
        self.i2h = nn.Linear(d_model + hidden_size, hidden_size)
        self.relu = nn.SiLU()
        self.layernorm = nn.LayerNorm(normalized_shape=hidden_size)
        self.i2o = nn.Linear(d_model + hidden_size, d_model)

        # self.ConceptProjector = nn.Linear(d_model, hrtproj_dim)
        self.tail_head = TAILClassifier(d_model, n_tails)  # tail prediction

        if weight_init != "skip":
            self.apply(self.init_weights)
        else:
            print("Random Normalization")

    def init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def initHidden(self):
        return torch.zeros(1, self.hidden_size)

    def forward_rnn(self, x, hidden):
        combined = torch.cat((x, hidden), 1)
        hidden_update = self.layernorm(self.relu(self.i2h(combined)))
        hidden = hidden + hidden_update
        return self.i2o(combined), hidden  # self.i2o(hidden)

    def forward(self, input_tokens, token_type_ids, attention_mask):
        x = self.token_embeddings(input_tokens)
        hidden = self.hidden0.expand(x.shape[0], -1)
        # out = torch.zeros((x.shape[0], x.shape[-1]))

        for i in range(self.max_len):
            pad_mask = attention_mask[:, i].unsqueeze(
                1
            )  # 0's, if ith token is pad token or not (for each seq in teh batch)
            timestep = (
                x[:, i, :] * pad_mask
            )  # hopefully ignores pad x in the rnn and the output will only be focused on the previous hidden states
            # if i!= 0 and i%10 == 0:
            #    timestep += out #RC
            out, hidden = self.forward_rnn(timestep, hidden)

        # x = self.ConceptProjector(hidden)
        tail_class_preds = self.tail_head(out)  # (bs, n_tails)

        return tail_class_preds

    def compute_loss(self, out, y_rel, y_tail, w=1):
        return self.tail_head.compute_loss(out, y_tail)

    def reset_metrics(self):
        self.tail_head.reset_metrics()

    def get_metrics(self):
        return self.tail_head.get_metrics()


class GRU(nn.Module):
    def __init__(
        self, max_len, vocab_size, d_model, hidden_size, n_tails, weight_init="skip"
    ):
        super(GRU, self).__init__()

        self.max_len = max_len
        #self.token_embeddings = nn.Embedding(vocab_size, d_model)
        self.token_embeddings = nn.Sequential(
            nn.Conv1d(1, d_model, 1), #nn.Embedding(vocab_size, d_model)
            nn.Conv1d(d_model, d_model, 3),
            nn.BatchNorm1d(d_model),
            nn.SiLU(),
            nn.Conv1d(d_model, d_model, 5),
            nn.BatchNorm1d(d_model),
            nn.SiLU(),
            nn.MaxPool1d(2, stride=2)
        )

        self.hidden0 = nn.Parameter(torch.zeros(1, hidden_size), requires_grad=False)
        # Gates are computed using linear transformations
        self.reset_gate = nn.Linear(d_model + hidden_size, hidden_size)
        self.update_gate = nn.Linear(d_model + hidden_size, hidden_size)
        self.new_gate = nn.Linear(d_model + hidden_size, hidden_size)
        self.i2o = nn.Linear(hidden_size, d_model) #d_model + 

        # self.ConceptProjector = nn.Linear(d_model, hrtproj_dim)
        self.tail_head = TAILClassifier(d_model, n_tails)  # tail prediction

        if weight_init != "skip":
            self.apply(self.init_weights)
        else:
            print("Random Normalization")

    def init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward_gru(self, x, hidden):
        combined = torch.cat((x, hidden), 1)

        reset = torch.sigmoid(self.reset_gate(combined))
        update = torch.sigmoid(self.update_gate(combined))
        new = torch.tanh(
            self.new_gate(torch.cat((x, reset * hidden), 1))
        )  # implementation according to original paper, but slightly different from pytorch

        #hidden_next = (1 - update)*new  + update*hidden
        hidden_next = (1 - update)*new  + update*hidden
        out = self.i2o(hidden_next)
        if torch.any(torch.isnan(hidden_next)):
            print("it sucks nan")
        elif torch.any(torch.isinf(hidden_next)):
            print("it sucks inf")
        return out, hidden_next

    def forward(self, input_tokens, token_type_ids, attention_mask):
        #x = self.token_embeddings(input_tokens)
        x = self.token_embeddings(input_tokens.unsqueeze(1).float())
        x = x.transpose(1,2) #(bs, seq_len, d_model)
        hidden = self.hidden0.expand(x.shape[0], -1)

        #t = 0
        #while t < self.max_len:
        for t in range(73): #x.shape[1] after conv embeddings
            pad_mask = attention_mask[:, t].unsqueeze(
                1
            )  # 0's, if ith token is pad token or not (for each seq in teh batch)
            #if ~torch.all(pad_mask == 0):
            timestep = (
                x[:, t, :] * pad_mask
            )  # hopefully ignores pad x in the rnn and the output will only be focused on the previous hidden states
            out, hidden = self.forward_gru(timestep, hidden)
            #t+=1
            #else:
            #    t = self.max_len

        del pad_mask, timestep, x
        tail_class_preds = self.tail_head(out)  # (bs, n_tails)
        return tail_class_preds

    def compute_loss(self, out, y_rel, y_tail, w=1):
        return self.tail_head.compute_loss(out, y_tail)

    def reset_metrics(self):
        self.tail_head.reset_metrics()

    def get_metrics(self):
        return self.tail_head.get_metrics()


""" 
class GRU(nn.Module):
    def __init__(
        self,
        d_model,
        hidden_size,
        n_tails,
        num_layers,
        bidirectional = False,
        weight_init="skip",
    ):
        super(GRU, self).__init__()

        self.bidirectional = bidirectional
        self.token_embeddings = nn.Sequential(
            nn.Conv1d(1, d_model, 1), #nn.Embedding(vocab_size, d_model)
            nn.Conv1d(d_model, d_model, 3),
            nn.BatchNorm1d(d_model),
            nn.SiLU(),
            nn.Conv1d(d_model, d_model, 5),
            nn.BatchNorm1d(d_model),
            nn.SiLU(),
            nn.MaxPool1d(2, stride=2)
        )
        #self.token_embeddings = nn.Conv1d(1, d_model, 1)

        self.hidden_size = hidden_size
        num_dir = 2 if bidirectional else 1
        self.hidden0 = nn.Parameter(torch.zeros(num_layers*num_dir, 1, hidden_size), requires_grad=False)
        self.gru = nn.GRU(d_model, hidden_size, num_layers, bias=True, 
                          batch_first=True, dropout=0.0, bidirectional=bidirectional)
        self.featuredetector = nn.Linear(hidden_size*num_dir, hidden_size*num_dir* 2)
        self.act_feat = nn.SiLU()
        self.feature2Concept = nn.Linear(hidden_size*num_dir*2, d_model)
        #self.act = nn.Tanh()
        self.tail_head = TAILClassifier(d_model, n_tails)  # tail 

        if weight_init != "skip":
            self.init_weights()
        else:
            print("Random Normalization")

    def init_weights(self) -> None:
        for name, param in self.gru.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'bias' in name:
                param.data.fill_(0)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, input_tokens, token_type_ids, attention_mask):
        x = self.token_embeddings(input_tokens.unsqueeze(1).float())
        x = x.transpose(1,2) #(bs, seq_len, d_model)
        #x = F.one_hot(input_tokens, num_classes=self.vocab_size).float()
        hidden = self.hidden0.expand(-1, x.shape[0], -1).contiguous() #changes the memory format
        x, _ = self.gru(x, hidden) #output features from the last layer of the RNN, final hidden state for each element in the batch and each layer
        if self.bidirectional:
            # each output position will have 2*hidden_size features: first half forward and second backward
            #https://towardsdatascience.com/understanding-bidirectional-rnn-in-pytorch-5bd25a5dd66           
            x_back = x[:, 0, self.hidden_size :]
            x_forward = x[:, -1, : self.hidden_size]
            x = torch.cat((x_forward, x_back), dim=1)
            #x = (x_forward + x_back) / 2
            del x_forward, x_back
        else:
            x = x[
                :, -1, :
            ]
        x = self.act_feat(self.featuredetector(x)) #last token
        x = self.feature2Concept(x)
        #x = self.act(x)
        tail_class_preds = self.tail_head(x)  # (bs, n_tails)
        if torch.all(tail_class_preds == 0):
            print("it sucks 0")
        elif torch.any(torch.isnan(tail_class_preds)):
            print("it sucks nan")
        elif torch.any(torch.isinf(tail_class_preds)):
            print("it sucks inf")
        del hidden, x, input_tokens, token_type_ids, attention_mask
        return tail_class_preds

    def compute_loss(self, out, y_rel, y_tail, w=1):
        return self.tail_head.compute_loss(out, y_tail)

    def reset_metrics(self):
        self.tail_head.reset_metrics()

    def get_metrics(self):
        return self.tail_head.get_metrics()


class torchRNN(nn.Module):
    def __init__(
        self,
        max_len,
        vocab_size,
        d_model,
        hidden_size,
        hrtproj_dim,
        n_tails,
        num_layers,
        bidirectional = False,
        weight_init="skip",
    ):
        super(torchRNN, self).__init__()

        self.hidden_size = hidden_size
        self.bidirectional = bidirectional
        self.max_len = max_len
        self.vocab_size = vocab_size
        self.token_embeddings = nn.Sequential(
            nn.Conv1d(1, d_model, 1), #nn.Embedding(vocab_size, d_model)
            nn.Conv1d(d_model, d_model, 3),
            nn.BatchNorm1d(d_model),
            nn.SiLU(),
            nn.Conv1d(d_model, d_model, 5),
            nn.BatchNorm1d(d_model),
            nn.SiLU(),
            nn.MaxPool1d(2, stride=2)
        )

        size_0_hidden = num_layers*2 if bidirectional else num_layers
        self.hidden0 = nn.Parameter(torch.zeros(size_0_hidden, 1, hidden_size), requires_grad=False)
        self.rnn = nn.RNN(d_model, hidden_size, num_layers, nonlinearity='relu', bias=True, 
                          batch_first=True, dropout=0.0, bidirectional=bidirectional)
        self.featuredetector = nn.Linear(hidden_size, hidden_size * 2)
        self.act_feat = nn.SiLU()
        self.feature2Concept = nn.Linear(hidden_size*2, hrtproj_dim)
        #self.act = nn.Tanh()
        self.tail_head = TAILClassifier(hrtproj_dim, n_tails)  # tail 

        if weight_init != "skip":
            self.init_weights()
        else:
            print("Random Normalization")

    def init_weights(self) -> None:
        for name, param in self.rnn.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'bias' in name:
                param.data.fill_(0)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def initHidden(self):
        return torch.zeros(1, self.hidden_size)

    def forward(self, input_tokens, token_type_ids, attention_mask):
        x = self.token_embeddings(input_tokens.unsqueeze(1).float())
        x = x.transpose(1,2) #(bs, seq_len, d_model)
        #x = F.one_hot(input_tokens, num_classes=self.vocab_size).float()
        hidden = self.hidden0.expand(-1, x.shape[0], -1).contiguous() #changes the memory format
        x, _ = self.rnn(x, hidden) #output features from the last layer of the RNN, final hidden state for each element in the batch and each layer
        if self.bidirectional:
            # each output position will have 2*hidden_size features: first half forward and second backward
            x_back = x[:, 0, self.hidden_size :]
            x_forward = x[:, -1, : self.hidden_size]
            # x = torch.cat((x_forward, x_back), dim=1)
            x = (x_forward + x_back) / 2
            del x_forward, x_back
        else:
            x = x[
                :, -1, :
            ]
        x = self.act_feat(self.featuredetector(x)) #last token
        x = self.feature2Concept(x)
        tail_class_preds = self.tail_head(x)  # (bs, n_tails)
        if torch.all(tail_class_preds == 0):
            print("it sucks 0")
        elif torch.any(torch.isnan(tail_class_preds)):
            print("it sucks nan")
        elif torch.any(torch.isinf(tail_class_preds)):
            print("it sucks inf")
        del hidden, x, input_tokens, token_type_ids, attention_mask
        return tail_class_preds

    def compute_loss(self, out, y_rel, y_tail, w=1):
        return self.tail_head.compute_loss(out, y_tail)

    def reset_metrics(self):
        self.tail_head.reset_metrics()

    def get_metrics(self):
        return self.tail_head.get_metrics()
"""


"""
class MyModel(nn.Module):
    def __init__(self, num_layers, d_model, num_heads, conv_hidden_dim,
                n_classes, att_dropout_rate=0.1, dropout_rate=0.1,
                max_seq_len=6, no_embed_classtoken=True, train_embedds=True, 
                standard1Dpe=True, vocab_size=10, add_pos_emb=True, 
                class_token=True, weight_init=True):
        
        super().__init__()

        self.transformer_encoder = EncoderTransformer(num_layers, d_model, num_heads, conv_hidden_dim,
                                                att_dropout_rate, dropout_rate,
                                                max_seq_len, no_embed_classtoken, train_embedds, 
                                                standard1Dpe, vocab_size, 
                                                add_pos_emb, class_token, weight_init)
        
        self.class_head = CLSClassifier(d_model, n_classes)
        self.token_head = TokenClassifier(d_model, vocab_size)


    def forward(self, x):
        x = self.transformer_encoder(x)
        out1 = self.class_head(x)
        out2 = self.token_head(x)
        return out1, out2 
    
    def compute_loss(self, out, y_class, y_tokens):
        c_loss = self.class_head.compute_loss(out[0], y_class)
        t_loss = self.token_head.compute_loss(out[1], y_tokens)
        return (100*t_loss + c_loss) / 2 

    def reset_metrics(self):
        self.token_head.reset_metrics()
        self.class_head.reset_metrics()

    def get_metrics(self):
        mc = self.class_head.get_metrics()
        m = self.token_head.get_metrics()
        return mc | m
"""
