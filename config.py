import os

class Config:
    """主配置类"""
    class Model:
        """模型配置子类"""
        def __init__(
            self,
            # 图像参数
            img_size: int = 224,
            in_channels: int = 3,
            patch_size: int = 16,
            
            # 嵌入参数
            embed_dim: int = 768,
            flatter: bool = True,
            num_tokens: int = 1,
            
            # Transformer参数
            num_layers: int = 12,
            nhead: int = 12,
            dim_feedforward: int = 3072,
            activation: str = 'gelu',
            batch_first: bool = True,
            norm_first: bool = True,
            dropout: float = 0.1,
            
            # 分类头参数
            num_classes: int = 1000,
            
            # 模型名称（可选）
            model_name: str = None
        ):
            # 图像参数
            self.img_size = img_size
            self.in_channels = in_channels
            self.patch_size = patch_size
            
            # 嵌入参数
            self.embed_dim = embed_dim
            self.flatter = flatter
            self.num_tokens = num_tokens
            
            # Transformer参数
            self.num_layers = num_layers
            self.nhead = nhead
            self.dim_feedforward = dim_feedforward
            self.activation = activation
            self.batch_first = batch_first
            self.norm_first = norm_first
            self.dropout = dropout
            
            # 分类头参数
            self.num_classes = num_classes
            
            # 模型名称
            self.model_name = model_name
            
            # 派生参数 (自动计算)
            self.num_patches = (img_size // patch_size) ** 2
        
        def to_dict(self):
            """将配置转换为字典格式"""
            return {k: v for k, v in self.__dict__.items() 
                    if not k.startswith('_')}
        
        def get_weights_path(self, weights_dir="./weights"):
            """获取模型权重文件的完整路径"""
            if self.model_name:
                filename = f"{self.model_name}.pth"
            else:
                # 自动生成文件名
                filename = (
                    f"vit_{self.embed_dim}"
                    f"_d{self.num_layers}"
                    f"_h{self.nhead}"
                    f"_ff{self.dim_feedforward}"
                    f"_p{self.patch_size}"
                    f"_i{self.img_size}.pth"
                )
            return os.path.join(weights_dir, filename)
    
    class Train:
        """训练配置子类 - 精简版，仅保留原train函数使用的参数"""
        def __init__(
            self,
            # 数据配置
            root: str = "./data",
            batch_size: int = 64,
            num_workers: int = 4,
            
            # 训练超参数
            num_epochs: int = 50,
            learning_rate: float = 1e-4,
            weight_decay: float = 0.01,
            optimizer: str = "adamw",
            beta1: float = 0.9,
            beta2: float = 0.999,
            eps: float = 1e-8,
            
            # 学习率调度
            warmup_ratio: float = 0.1,
            min_lr: float = 1e-7,
            
            # 正则化
            gradient_clip: float = 1.0,
            
            # 早停与保存
            patience: int = 3,
            checkpoint_dir: str = "./checkpoints",
            best_model_name: str = "best_model_Transformer.pth",
            weights_dir: str = "./weights",  # 新增权重目录
            
            # 设备管理
            device: str = "auto",
            
            # 模型配置引用
            model_config: 'Config.Model' = None  # 添加对模型配置的引用
        ):
            # 数据配置
            self.root = root
            self.batch_size = batch_size
            self.num_workers = num_workers
            
            # 训练超参数
            self.num_epochs = num_epochs
            self.learning_rate = learning_rate
            self.weight_decay = weight_decay
            self.optimizer = optimizer.lower()
            self.beta1 = beta1
            self.beta2 = beta2
            self.eps = eps
            
            # 学习率调度
            self.warmup_ratio = warmup_ratio
            self.min_lr = min_lr
            
            # 正则化
            self.gradient_clip = gradient_clip
            
            # 早停与保存
            self.patience = patience
            self.checkpoint_dir = checkpoint_dir
            self.best_model_name = best_model_name
            self.weights_dir = weights_dir  # 权重保存目录
            
            # 设备管理
            self.device = device.lower()
            
            # 模型配置引用
            self.model_config = model_config
            
            # 确保目录存在
            os.makedirs(self.checkpoint_dir, exist_ok=True)
            os.makedirs(self.weights_dir, exist_ok=True)
        
        def to_dict(self):
            """将配置转换为字典格式"""
            return {k: v for k, v in self.__dict__.items() 
                    if not k.startswith('_')}
        
        def get_optimizer_params(self):
            """获取优化器参数字典"""
            params = {
                'lr': self.learning_rate,
                'weight_decay': self.weight_decay
            }
            
            if self.optimizer in ["adam", "adamw"]:
                params.update({
                    'betas': (self.beta1, self.beta2),
                    'eps': self.eps
                })
                
            return params
        
        def get_best_model_path(self):
            """获取最佳模型保存路径"""
            if self.model_config:
                return self.model_config.get_weights_path(self.weights_dir)
            elif self.best_model_name:
                return os.path.join(self.weights_dir, self.best_model_name)
            else:
                return os.path.join(self.weights_dir, "best_model.pth")
    
    # 预设模型配置
    @staticmethod
    def vit_tiny():
        return Config.Model(
            img_size=224,
            patch_size=16,
            embed_dim=192,
            num_layers=12,
            nhead=3,
            dim_feedforward=768,
            num_classes=1000,
            model_name="vit_tiny"
        )
    
    @staticmethod
    def vit_small():
        return Config.Model(
            img_size=224,
            patch_size=16,
            embed_dim=384,
            num_layers=12,
            nhead=6,
            dim_feedforward=1536,
            num_classes=1000,
            model_name="vit_small"
        )
    
    @staticmethod
    def vit_base():
        return Config.Model(
            img_size=224,
            patch_size=16,
            embed_dim=768,
            num_layers=12,
            nhead=12,
            dim_feedforward=3072,
            num_classes=1000,
            model_name="vit_base"
        )
    
    @staticmethod
    def vit_large():
        return Config.Model(
            img_size=224,
            patch_size=16,
            embed_dim=1024,
            num_layers=24,
            nhead=16,
            dim_feedforward=4096,
            num_classes=1000,
            model_name="vit_large"
        )
    
    @staticmethod
    def vit_huge():
        return Config.Model(
            img_size=224,
            patch_size=16,
            embed_dim=1280,
            num_layers=32,
            nhead=16,
            dim_feedforward=5120,
            num_classes=1000,
            model_name="vit_huge"
        )
    
    @staticmethod
    def vit_large_patch32():
        return Config.Model(
            img_size=384,
            patch_size=32,
            embed_dim=1024,
            num_layers=24,
            nhead=16,
            dim_feedforward=4096,
            num_classes=1000,
            model_name="vit_large_patch32"
        )
    
    # 预设训练配置
    @staticmethod
    def default_train(model_config=None):
        """默认训练配置 - 完全匹配原train函数参数"""
        return Config.Train(
            root="./data",
            batch_size=64,
            num_workers=4,
            num_epochs=50,
            learning_rate=1e-4,
            weight_decay=0.01,
            optimizer="adamw",
            beta1=0.9,
            beta2=0.999,
            eps=1e-8,
            warmup_ratio=0.1,
            min_lr=1e-7,
            gradient_clip=1.0,
            patience=3,
            checkpoint_dir="./checkpoints",
            best_model_name="best_model_Transformer.pth",
            weights_dir="./weights",
            device="auto",
            model_config=model_config  # 传入模型配置
        )
    
    @staticmethod
    def cifar10_train(model_config=None):
        """CIFAR-10专用训练配置"""
        return Config.Train(
            root="data/cifar-10-batches-py",
            batch_size=128,
            num_workers=2,
            num_epochs=100,
            learning_rate=3e-4,
            weight_decay=0.05,
            optimizer="adamw",
            beta1=0.9,
            beta2=0.999,
            eps=1e-8,
            warmup_ratio=0.1,
            min_lr=1e-6,
            gradient_clip=1.0,
            patience=5,
            checkpoint_dir="./cifar10_checkpoints",
            best_model_name="best_model_cifar10.pth",
            weights_dir="./weights/cifar10",
            device="auto",
            model_config=model_config  # 传入模型配置
        )