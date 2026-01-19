import torch 
import torch.nn as nn
from d2l import torch as d2l
from torchvision import datasets,transforms
from torch.utils.data import DataLoader,Dataset
import matplotlib.pyplot as plt
import numpy as np
datafolder='A:\AI_learning\dive_into_deep_learning-main\dive_into_deep_learning-main\ch04'
minst_train=datasets.MNIST(datafolder,train=True,download=True,transform=transforms.ToTensor())#转换成Tensor
minst_test=datasets.MNIST(datafolder,train=False,download=True,transform=transforms.ToTensor())
print(minst_train)
print(minst_test)
train_images=minst_train.data
train_labels=minst_train.targets
val_images=minst_test.data
val_labels=minst_test.targets
class MNISTDataset(Dataset):
    def __init__(self,x,y):
        x=x.float()/(255.0)
        x=x.view(-1,28*28)
        self.x=x
        self.y=y
    def __len__(self):
        return len(self.x)
    def __getitem__(self,idx):
        x=self.x[idx]
        y=self.y[idx]
        return x.to(device),y.to(device)
def data_loader():
    dataset=MNISTDataset(train_images,train_labels)
    dataloader=DataLoader(dataset,batch_size=32,shuffle=True)
    va_dataset=MNISTDataset(val_images,val_labels)
    val_dataloader=DataLoader(va_dataset,batch_size=len(val_images),shuffle=False)
    '''
    for ix,(img,labels) in enumerate(val_dataloader):
        print(ix)
        print(f'{img}')
        print(labels)
    '''
    return dataloader,val_dataloader
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
class Reshape(nn.Module):

    def forward(self, x):
        return x.reshape((-1,1,28,28))
lenet=nn.Sequential(
    Reshape(),
    nn.Conv2d(1,6,kernel_size=5,padding=2),
    nn.Sigmoid(),
    nn.AvgPool2d(kernel_size=2,stride=2),
    nn.Conv2d(6,16,kernel_size=5),
    nn.Sigmoid(),
    nn.AvgPool2d(kernel_size=2,stride=2),
    nn.Flatten(),
    nn.Linear(16*5*5,120),
    nn.Sigmoid(),
    nn.Linear(120,84),
    nn.Sigmoid(),
    nn.Linear(84,10)
).to(device)
data_loader,val_dataloader=data_loader()
print(len(data_loader))
loss_fn=nn.CrossEntropyLoss()
optimizer=torch.optim.Adam(lenet.parameters(),lr=1e-3)
num_epochs = 10
train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []

# 训练和验证函数
def evaluate(model, data_loader, criterion):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in data_loader:
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            total_loss += loss.item() * labels.size(0)
    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total
    return accuracy, avg_loss

# 训练循环
for epoch in range(num_epochs):
    # 训练阶段
    lenet.train()
    running_loss = 0.0
    correct_train = 0
    total_train = 0
    
    for inputs, labels in data_loader:
        inputs,labels=inputs.to(device),labels.to(device)
        optimizer.zero_grad()
        outputs = lenet(inputs)
        loss = loss_fn(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        
        _, predicted = torch.max(outputs.data, 1)
        total_train += labels.size(0)
        correct_train += (predicted == labels).sum().item()
    
    # 计算训练损失和精度
    train_loss = running_loss / len(data_loader)
    train_acc = 100 * correct_train / total_train
    train_losses.append(train_loss)
    train_accuracies.append(train_acc)
    
    # 验证阶段
    val_acc, val_loss = evaluate(lenet, val_dataloader, loss_fn)
    val_losses.append(val_loss)
    val_accuracies.append(val_acc)
    
    print(f"Epoch [{epoch+1}/{num_epochs}], "
          f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, "
          f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

# 可视化结果
plt.figure(figsize=(12, 5))

# 损失曲线
plt.subplot(1, 2, 1)
plt.plot(range(1, num_epochs + 1), train_losses, label='Train Loss', marker='o')
plt.plot(range(1, num_epochs + 1), val_losses, label='Validation Loss', marker='s')
plt.title('Training and Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

# 精度曲线
plt.subplot(1, 2, 2)
plt.plot(range(1, num_epochs + 1), train_accuracies, label='Train Accuracy', marker='o')
plt.plot(range(1, num_epochs + 1), val_accuracies, label='Validation Accuracy', marker='s')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
