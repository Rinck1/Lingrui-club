import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torchvision
import torch.nn.modules
import cv2
from mpmath.identification import transforms
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.data import random_split
from torchvision import datasets, transforms, models

full_data = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())
train_ratio = 0.8
test_ratio = 0.1
train_size = int(train_ratio * len(full_data))
test_size = len(full_data) - train_size
torch.manual_seed(42)
train_data, test_data = random_split(full_data, [train_size, test_size])
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64, shuffle=True)

class Net(torch.nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )

        self.fc = nn.Linear( 6272,10)
    def forward(self, x):
         out = self.conv(x)
         out = out.view(out.size(0), -1)
         out = self.fc(out)
         return out

cnn = Net()
optimizer = torch.optim.Adam(cnn.parameters(), lr=0.001)
loss_func = torch.nn.CrossEntropyLoss()
for epoch in range(10):
    number =0
    for idx,(image,label) in enumerate(train_loader):

        optimizer.zero_grad()
        output = cnn(image)
        loss = loss_func(output, label)
        loss.backward()
        optimizer.step()
        number += 1
        print(idx+1)
        print(number,"/",len(train_loader))
        print(epoch,"The loss is :",loss.item())
    cnn.eval()
    loss_test = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for idx, (image, label) in enumerate(test_loader):
            output = cnn(image)  # 模型预测
            loss     = loss_func(output, label)
            loss_test += loss.item()  # 累加测试损失
            _, pred = torch.max(output, 1)
            correct = (pred == label).sum().item()

            total_correct += correct
            total_samples += label.size(0)

        acc = total_correct / total_samples
        avg_test_loss = loss_test / len(test_loader)

        print(f"Epoch {epoch}  测试损失: {avg_test_loss:.4f} 测试准确率: {acc:.4f}")


