import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import numpy as np

class CustomImageDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        
        # 递归收集所有图片文件路径
        self.image_paths = []
        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        
        for dirpath, _, filenames in os.walk(root_dir):
            # dirpath: 当前目录的路径（字符串）
            # dirnames: 当前目录下的子目录名列表（列表）
            # filenames: 当前目录下的文件名列表（列表）

            for filename in filenames:
                if os.path.splitext(filename)[1].lower() in valid_extensions:
                    self.image_paths.append(os.path.join(dirpath, filename))
        
        # 检查数据集是否为空
        if len(self.image_paths) == 0:
            raise RuntimeError(f"No images found in {root_dir} with supported extensions")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        
        try:
            # 加载图像并转换为RGB
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading {img_path}: {str(e)}")
            return self.__getitem__((idx + 1) % len(self))  # 跳过损坏文件
        
        # 应用数据变换
        if self.transform:
            image = self.transform(image)
            
        # 返回图像和伪标签（可修改为真实标签）
        return image, torch.tensor(0)  # 此处使用伪标签，需根据实际需求修改

def load_transformed_dataset(img_size=64, batch_size=128) -> DataLoader:
    # 定义数据变换
    data_transforms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Lambda(lambda t: (t * 2) - 1)
    ])
    
    # 创建自定义数据集
    dataset = CustomImageDataset(
        # root_dir="/root/autodl-fs/xian_yu/ddpm/datasets/micro_defect",
        root_dir="C:/Users/96198/Documents/WeChat Files/wxid_4mes9uzeiht312/FileStorage/File/2025-04/ddpm/ddpm/datasets/micro_defect",
        transform=data_transforms
    )
    
    print(f"总样本数: {len(dataset)}")
    
    # 创建DataLoader
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,        # 根据CPU核心数调整
        pin_memory=True,       # 加速GPU数据传输
        drop_last=True,
        persistent_workers=True
    )

# 辅助函数修改（需支持返回图像数组）
def show_tensor_image(image, return_array=False):
    """展示/返回张量图像"""
    reverse_transforms = transforms.Compose([
        transforms.Lambda(lambda t: (t + 1) / 2),  # [-1,1] → [0,1]
        transforms.Lambda(lambda t: t.permute(1, 2, 0)),  # CHW → HWC
        transforms.Lambda(lambda t: t * 255.),        # [0,1] → [0,255]
        transforms.Lambda(lambda t: t.numpy().astype(np.uint8))
    ])
    
    if len(image.shape) == 4:
        image = image[0, :, :, :]
    image = reverse_transforms(image)
    
    if return_array:
        return image
    else:
        plt.imshow(image)
        plt.axis("off")

    
# # 使用示例

# dataloader = load_transformed_dataset(batch_size=2)

# for batch_idx, (images, labels) in enumerate(dataloader):
#     print(f"Batch {batch_idx+1}")
#     print(f"  Images shape: {images.shape}")  # 应输出 torch.Size([2, 3, 64, 64])
#     print(f"  Labels shape: {labels.shape}")   # 应输出 torch.Size([2])

#     # 验证数据范围是否符合预期 [-1, 1]
#     print(f"  Min value: {images.min().item():.2f}, Max value: {images.max().item():.2f}")