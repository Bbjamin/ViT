import os 
from torch.utils.data import Dataset, DataLoader, random_split
from PIL import Image 
import torchvision.transforms as transforms 
import json

class ViTDataset(Dataset):
    def __init__(self, root, split, transform=None, target_transform=None, img_size=224, has_labels=True):
        """
        初始化数据集
        
        参数详细说明：
        root: str
            - 数据集的根目录路径
            - 示例: '/path/to/dataset' 或 './data'
            - 目录下应包含 'train', 'test' 等子文件夹
            
        split: str  
            - 指定加载的数据集划分
            - 常用值: 'train', 'test'
            - 程序会在 root/split/ 下查找图像文件
            
        transform: callable, optional
            - 应用于图像的变换函数
            - 若为None，默认使用 transforms.ToTensor()
            - 推荐使用 transforms.Compose() 组合多个变换
            - 示例: transforms.Compose([transforms.Resize(256), transforms.ToTensor()])
            
        target_transform: callable, optional  
            - 应用于标签的变换函数
            - 若为None，标签保持原始整数形式
            - 可用于标签编码或其他转换
            
        img_size: int, default=224
            - 图像的目标尺寸（宽和高相等）
            - ViT通常使用224x224，也可使用384x384等
            - 必须是patch_size的整数倍（如16的倍数）
        """
        super().__init__()
        self.split = split 
        self.img_size = img_size  # 图像大小
        self.transform = transform if transform is not None else transforms.ToTensor()
        self.target_transform = target_transform  # 标签变换
        self.has_labels = has_labels
        # 构建数据集根目录
        self.data_dir = os.path.join(root, split)  # 训练集、验证集和测试集目录
        self.images = []
        self.labels = [] if has_labels else None
        
        if has_labels:
        # 获取所有类别
            self.classes = sorted(os.listdir(self.data_dir))
            self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}
            self.idx_to_class = {i: cls for cls, i in self.class_to_idx.items()}
            # 收集所有图像文件路径和对应的标签

            for class_name in self.classes:
                class_dir = os.path.join(self.data_dir, class_name) # 每个类别的目录
                if not os.path.isdir(class_dir):
                    continue
                for img_name in os.listdir(class_dir):
                    if img_name.endswith(('.jpg', '.jpeg', '.png')):
                        img_path = os.path.join(class_dir, img_name)
                        self.images.append(img_path)
                        self.labels.append(self.class_to_idx[class_name])
            print(f"加载了 {len(self.images)} 张图像用于{split}集，共{len(self.classes)}个类别")
        else:
            for img_name in os.listdir(self.data_dir):
                if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(self.data_dir, img_name)
                    self.images.append(img_path)
            print(f"加载了 {len(self.images)} 张无标签图像用于{split}集")
            

    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, index):
        """
        获取指定索引的样本
        
        参数:
        index: int - 样本索引（0到len(self)-1）
        
        返回:
        tuple: (image_tensor, label)
            - image_tensor: 预处理后的图像张量，形状为(C, H, W)
            - label: 对应的类别标签（整数）
        """
        img_path = self.images[index]
        image = Image.open(img_path).convert('RGB')
        image = image.resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
        image = self.transform(image)
        
        if self.has_labels:
            label = self.labels[index]
            if self.target_transform is not None:
                label = self.target_transform(label)
            return image, label
        else:
            # 测试集只返回图像，标签返回占位符
            return image, -1

    def save_mappings(self, filepath):
        """保存映射到JSON文件"""
        mappings = {
            "class_to_idx": self.class_to_idx,
            "idx_to_class": self.idx_to_class,
            "classes": self.classes
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(mappings, f, ensure_ascii=False, indent=2)
            
            
def ViTDataLoad(root, batch_size, num_workers, img_size, val_split):
    """
    创建训练和验证数据加载器
    
    参数详细说明：
    root: str
        - 数据集根目录路径
        - 应包含 'train' 和 'test' 子目录
        - 示例: '/path/to/dataset'
        
    batch_size: int
        - 每个批次包含的样本数量
        - 常用值: 32, 64, 128, 256
        - 较大批次需要更多显存
        - 较小批次可能导致训练不稳定
        
    num_workers: int
        - 用于数据加载的子进程数量
        - 0表示在主进程中加载（较慢）
        - 通常设置为CPU核心数的1-2倍
        - Windows系统建议设置为0以避免多进程问题
        
    img_size: int
        - 图像的目标尺寸（宽和高相等）
        - 应与ViT模型的输入要求一致
        - 常用值: 224（标准）, 384（高精度）
        - 必须是patch_size的整数倍
        
    返回:
    tuple: (train_loader, val_loader)
        - train_loader: 训练数据加载器 (DataLoader)
        - val_loader: 验证数据加载器 (DataLoader)
    """
    # 创建训练数据集
    full_train_dataset = ViTDataset(
        root=root,
        split='train',
        img_size=img_size,
        has_labels=True
    )
    
    # 分割训练集为训练和验证
    val_size = int(len(full_train_dataset) * val_split)
    train_size = len(full_train_dataset) - val_size
    train_dataset, val_dataset = random_split(
        full_train_dataset, 
        [train_size, val_size]
    )
    
    # 创建测试集
    test_dataset = ViTDataset(
        root=root,
        split='test',
        img_size=img_size,
        has_labels=False
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,  # 随机打乱数据
        num_workers=num_workers,  # 多线程加载
        pin_memory=True,  # 数据预加载到固定内存，加速GPU传输
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,  
        num_workers=num_workers,  # 多线程加载
        pin_memory=True,  # 数据预加载到固定内存，加速GPU传输
    )
    
    # 创建册数数据加载器
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,  
        num_workers=num_workers,  # 多线程加载
        pin_memory=True,  # 数据预加载到固定内存，加速GPU传输
    )
    
    return train_loader, val_loader, test_loader