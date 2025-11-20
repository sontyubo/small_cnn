import random

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

from .dataset import StringImageDataset


class Simple_CNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            # 入力1チャネル、出力16チャネル、カーネル3*3
            # 出力チャネル = 16種類の特徴量を抽出する（ex. 水平の線を強調するチャネル、斜めを強調するチャネル）
            # 16種類のウィンドウで抽出された情報群
            # このチャネル数は人間の決めたハイパーパラメータ
            # 意味論的には、直線・斜め線・点などの 基本的な特徴を16種類抽出する
            nn.Conv2d(1, 16, 3, padding=1),
            # 非線形
            nn.ReLU(),
            # 空間のダウンサンプリング、強い特徴部分だけ残す、半分のピクセルサイズにする
            nn.MaxPool2d(2),

            # 出力チャネルを2倍ずつ増やすのはセオリー
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        # 画像のサイズ（28 -> 14 -> 7）
        # 特徴量（32種類のウィンドウで抽出した特徴量）
        # 1次元のベクトルにする
        self.fc = nn.Linear(32 * 7 * 7, num_classes)
    
    def forward(self, x):
        x = self.net(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


def predict(model, transform, text, strings):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image = StringImageDataset(strings=strings)
    img_tensor = transform(image[0][0]).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(img_tensor)
        pred = out.argmax(dim=1).item()
    
    print(f"Input text: {text} -> Predicted: {strings[pred]}")


def train():
    strings = ["ABC", "BAC", "CAB"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # PIL imageを(C, H, W) = (1, 28, 28)の形式のテンソルに変換する
    transform = transforms.Compose([
        transforms.ToTensor(),
        ])

    dataset = StringImageDataset(strings, transform=transform)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    model = Simple_CNN(num_classes=len(strings)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(20):
        total_loss = 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            preds = model(images)
            loss = criterion(preds, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
        print(f"Epoch {epoch + 1}, Loss: {total_loss/len(loader):.4f}")
    return model, strings, transform, device