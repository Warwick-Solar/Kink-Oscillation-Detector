import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics.classification import MulticlassAccuracy, Accuracy
from torchvision.models import resnet18
import pytorch_lightning as pl


class CNNExtractor(pl.LightningModule):
    def __init__(self, in_channels=1, out_features=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=5, stride=2, padding=2),  # 500 → 250
            nn.BatchNorm2d(16),
            nn.ReLU(),

            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),  # 250 → 125
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 125 → 63
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),  # 63 → 32
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1))  # Output: (batch, 128, 1, 1)
        )
        self.fc = nn.Linear(128, out_features)

    def forward(self, x):
        x = self.encoder(x)  # (batch, channels, H, W)
        x = x.view(x.size(0), -1)  # flatten
        return self.fc(x)  # (batch, out_features)


class LSTMClassifier(pl.LightningModule):
    def __init__(self, input_dim=128, hidden_dim=128, num_layers=1, num_classes=2, lr=1e-3):
        super().__init__()
        
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_classes)
        )
        
    def forward(self, x):  # x shape: (B, T, input_dim)
        lstm_out, _ = self.lstm(x)
        return self.classifier(lstm_out[:, -1, :])  # Use last hidden state


class KinkOscDetector(pl.LightningModule):
    def __init__(self, num_classes=2, in_channels=1, lr=1e-3, class_weights=None):
        super().__init__()
        self.save_hyperparameters()

        self.backbone = CNNExtractor(in_channels=in_channels, out_features=128)
        self.classifier = LSTMClassifier(input_dim=128)

        if (class_weights is not None) and (num_classes == len(class_weights)):
            self.class_weights = torch.tensor(class_weights, dtype=torch.float)
        else:
            self.class_weights = None
        
        self.train_acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.val_acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.test_acc = Accuracy(task="multiclass", num_classes=num_classes)

        self.backbone_frozen = False  # track freezing

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)
        
        feats = self.backbone(x)  # (B*T, 128)
        feats = feats.view(B, T, -1)  # (B, T, 128)
        return self.classifier(feats)

    def predict_step(self, batch, batch_idx=None):
        x, _ = batch
        logits = self(x)
        probs = torch.softmax(logits, dim=-1)
        return probs

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss_fn = self.configure_loss()
        loss = loss_fn(logits, y)
        acc = self.train_acc(logits, y)   
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        self.log("train_acc", acc, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss_fn = self.configure_loss()
        loss = loss_fn(logits, y)
        acc = self.val_acc(logits, y)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        self.log("val_acc", acc, on_step=False, on_epoch=True, prog_bar=True, logger=True)

    def test_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss_fn = self.configure_loss()
        loss = loss_fn(logits, y)
        acc = self.test_acc(logits, y)
        self.log("test_loss", loss, prog_bar=True)
        self.log("test_acc", acc, prog_bar=True)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)

    def configure_loss(self):
        if self.class_weights is not None:
            return nn.CrossEntropyLoss(weight=self.class_weights.to(self.device))
        else:
            return nn.CrossEntropyLoss()

    def freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.classifier.lstm.parameters():
            param.requires_grad = False
        self.backbone_frozen = True
        self.lstm_frozen = True



class FreezeBackboneCallback(pl.Callback):
    def on_train_epoch_end(self, trainer, pl_module):
        if trainer.current_epoch == 1 and not pl_module.backbone_frozen:
            print(">> Freezing CNN backbone")
            pl_module.freeze_backbone()


class FreezeBackboneCallback2(pl.Callback):
    def on_train_start(self, trainer, pl_module):
        print(">> Initially freezing CNN backbone and LSTM")
        pl_module.freeze_backbone()

    def on_train_epoch_end(self, trainer, pl_module):
        if trainer.current_epoch == 4 and pl_module.backbone_frozen:
            print(">> Unfreezing CNN backbone")
            for param in pl_module.backbone.parameters():
                param.requires_grad = True
            pl_module.backbone_frozen = False
        if trainer.current_epoch == 2 and pl_module.lstm_frozen:
            print(">> Unfreezing LSTM")
            for param in pl_module.classifier.lstm.parameters():
                param.requires_grad = True
            pl_module.lstm_frozen = False




