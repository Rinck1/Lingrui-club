import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
import matplotlib.pyplot as plt

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.RandomVerticalFlip(p=0.3),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

def custom_loader(path):
    try:
        with Image.open(path) as img:
            return img.convert('RGB')
    except Exception as e:
        print(f"跳过文件")
        return Image.new('RGB', (224, 224), color=(0, 0, 0))

train_dataset = datasets.ImageFolder(root="flower/train",
                                     transform=train_transform,
                                     loader=custom_loader)
test_dataset = datasets.ImageFolder(root="flower/test",
                                    transform=test_transform,
                                    loader=custom_loader)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 96, 11, stride=4),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(96, 256, 5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(256, 384, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 384, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Linear(6*6*256, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, 5)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net = Net().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
acc_history = {"train": [], "test": []}
num_epochs = 10
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

for epoch in range(num_epochs):
    net.train()
    train_correct, train_total = 0, 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = net(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        _, preds = torch.max(outputs, 1)
        train_correct += (preds == labels).sum().item()
        train_total += labels.size(0)
    train_acc = 100 * train_correct / train_total
    acc_history["train"].append(train_acc)

    net.eval()
    test_correct, test_total = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = net(images)
            _, preds = torch.max(outputs, 1)
            test_correct += (preds == labels).sum().item()
            test_total += labels.size(0)
    test_acc = 100 * test_correct / test_total
    acc_history["test"].append(test_acc)

    print(f"Epoch {epoch+1}/{num_epochs} "
          f"训练准确率: {train_acc:.2f}% ， 测试准确率: {test_acc:.2f}%")

plt.figure(figsize=(10,6))
x = range(1, num_epochs+1)
plt.plot(x, acc_history["train"], 'b-', linewidth=2, label='训练准确率')
plt.plot(x, acc_history["test"], 'r-', linewidth=2, label='测试准确率')
plt.xlabel("训练轮次 (Epoch)")
plt.ylabel("准确率 (%)")
plt.title("训练/测试准确率变化曲线")
plt.legend()
plt.grid(alpha=0.3)
plt.ylim(0,100)
plt.show()
torch.save(net, "net.pth")#保存文件