import torch
from torch import nn
from torch.nn import init
from config import Config
from torchinfo import summary

class ViTPatchEmbedding(nn.Module):
    def __init__(self, patch_size, in_channels, embed_dim, flatter=True):
        super().__init__()
        self.project = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size
            )
        self.norm = nn.LayerNorm(embed_dim)
        self.flatter = nn.Flatten()
        
        self._init_weights()
        
    def _init_weights(self):
        # 卷积层使用 Kaiming 正态初始化
        init.kaiming_normal_(self.project.weight, mode='fan_out', nonlinearity='relu')
        if self.project.bias is not None:
            init.constant_(self.project.bias, 0)
        
        # LayerNorm 使用标准初始化
        init.constant_(self.norm.weight, 1.0)
        init.constant_(self.norm.bias, 0)
        
    def forward(self, x):
        x = self.project(x)
        if self.flatter:
            x = x.flatten(2).transpose(1, 2)  # [B, C, H, W] -> [B, N, C]
        x = self.norm(x)
        return x
    
class AddCLSToken(nn.Module):
    """
    专门用于添加 CLS Token 的模块
    
    功能：
    1. 创建可学习的 CLS Token
    2. 将 CLS Token 添加到输入序列的开头
    3. 支持多种添加方式（前缀、后缀、特定位置）
    4. 可选的位置编码集成
    """
    def __init__(self, embed_dim, num_tokens=1):
        super().__init__()
        """
        参数:
        embed_dim: 嵌入维度
        num_tokens: 要添加的 token 数量 (默认为1，即CLS token)

        """
        self.ClS = nn.Parameter(torch.zeros(1, num_tokens, embed_dim))
        self.num_tokens = num_tokens
        nn.init.trunc_normal_(self.ClS, std=0.02)
        
        self._init_weights()
        
    def _init_weights(self):
        # 使用截断正态分布初始化 CLS Token
        init.trunc_normal_(self.ClS, std=0.02)
        
    def forward(self, x):
        B, N, D = x.shape
        ClS = self.ClS.expand(B,-1,-1)
        return torch.cat((ClS, x), dim=1)

    def get_token(self, x):
        """
        获取添加的 token 的输出
        
        参数:
        x: 经过完整模型处理后的输出张量，形状为 [B, N + num_tokens, D]
        
        返回:
        token 的输出，形状为 [B, num_tokens, D]
        """
        return x[:, :self.num_tokens, :]

    
class ViTPositionalEncoding(nn.Module):
    def __init__(self, num_patches, embed_dim):
        super().__init__()
        # 可学习的位置编码矩阵
        self.position_embeddings = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self._init_weights()
        
    def _init_weights(self):
        # 使用截断正态分布初始化位置编码
        init.trunc_normal_(self.position_embeddings, std=0.02)
        
    def forward(self, x):
        return x + self.position_embeddings
    
class ViTEncoder(nn.Module):
    def __init__(self, embed_dim, num_layers, nhead, dim_feedforward, activation='gelu', batch_first=True, norm_first=True, dropout=0.1):
        """
        Vision Transformer 编码器模块
        
        参数:
        embed_dim: 嵌入维度
        num_layers: Transformer 层数
        nhead: 注意力头数
        dim_feedforward: 前馈网络隐藏层维度
        activation: 激活函数 ('relu' 或 'gelu')
        batch_first: 输入输出是否以 batch 为第一维
        norm_first: 是否先归一化 (Pre-LN 结构)
        dropout: Dropout 概率
        
        """
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            activation=activation,
            batch_first=batch_first,
            norm_first=norm_first,
            dropout=dropout
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers
        )
        
        self._init_weights()
        
    def _init_weights(self):
        # 初始化 Transformer 编码器的所有层
        for module in self.encoder.modules():
            if isinstance(module, nn.Linear):
                # 线性层使用 Kaiming 正态初始化
                init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    init.constant_(module.bias, 0)
            elif isinstance(module, nn.LayerNorm):
                # LayerNorm 使用标准初始化
                init.constant_(module.weight, 1.0)
                init.constant_(module.bias, 0)
            elif isinstance(module, nn.MultiheadAttention):
                # 多头注意力层初始化
                if module.in_proj_weight is not None:
                    init.normal_(module.in_proj_weight, std=0.02)
                if module.in_proj_bias is not None:
                    init.constant_(module.in_proj_bias, 0)
                if module.out_proj.weight is not None:
                    init.normal_(module.out_proj.weight, std=0.02)
                if module.out_proj.bias is not None:
                    init.constant_(module.out_proj.bias, 0)
        
    def forward(self, x):
        return self.encoder(x)

class ViT(nn.Module):
    def __init__(self, patch_size, img_size, in_channels, embed_dim, num_layers, nhead, num_classes, dim_feedforward, flatter=True, num_tokens=1, activation='gelu', batch_first=True, norm_first=True, dropout=0.1):
        super().__init__()
        
        # 计算 patch 数量
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        
        # 1. Patch 嵌入层
        self.patch_embedding = ViTPatchEmbedding(
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
            flatter=flatter
        )
        
        # 2. 添加 CLS Token
        self.add_cls_token = AddCLSToken(
            embed_dim=embed_dim,
            num_tokens=num_tokens,
        )
        
        # 3. 位置编码
        self.positional_encoding = ViTPositionalEncoding(
            num_patches=self.num_patches,  # 注意参数顺序
            embed_dim=embed_dim
        )
        
        # 4. Dropout
        self.dropout = nn.Dropout(dropout)
        
        # 5. Transformer 编码器
        self.encoder = ViTEncoder(
            embed_dim=embed_dim,
            num_layers=num_layers,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            activation=activation,
            batch_first=batch_first,
            norm_first=norm_first,
            dropout=dropout
        )
        
        # 6. 分类头
        self.norm = nn.LayerNorm(embed_dim)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, num_classes)
        )
        
        self._init_classifier_weights()
        
    def _init_classifier_weights(self):
        # 初始化分类头的线性层
        for module in self.classifier.modules():
            if isinstance(module, nn.Linear):
                # 最后一层使用较小的初始化范围
                if module.out_features == self.classifier[-1].out_features:
                    init.normal_(module.weight, std=0.01)
                else:
                    init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    init.constant_(module.bias, 0)
            elif isinstance(module, nn.LayerNorm):
                init.constant_(module.weight, 1.0)
                init.constant_(module.bias, 0)
        
        # 初始化最后的 LayerNorm
        init.constant_(self.norm.weight, 1.0)
        init.constant_(self.norm.bias, 0)
        
    def forward(self, x):
        # 1. Patch 嵌入
        x = self.patch_embedding(x)  # [B, num_patches, embed_dim]
        
        # 2. 添加 CLS token
        x = self.add_cls_token(x)  # [B, num_patches+1, embed_dim]
        
        # 3. 添加位置编码
        x = self.positional_encoding(x)  # [B, num_patches+1, embed_dim]
        x = self.dropout(x)
        
        # 4. Transformer 编码器
        x = self.encoder(x)  # [B, num_patches+1, embed_dim]
        
        # 5. 提取 CLS token 输出
        cls_output = self.add_cls_token.get_token(x)  # [B, num_tokens, embed_dim]
        cls_output = cls_output.squeeze(1)  # [B, embed_dim] (如果 num_tokens=1)
        
        # 6. 层归一化
        cls_output = self.norm(cls_output)
        
        # 7. 分类
        out = self.classifier(cls_output)  # [B, num_classes]
        return out
    
if __name__ == '__main__':
    
    """
    利用torchinfo测试模型可行性
    """
    # 使用预设配置
    custom_config = Config.vit_base()

    # 实例化模型
    model = ViT(
        patch_size=custom_config.patch_size,
        img_size=custom_config.img_size,
        in_channels=custom_config.in_channels,
        embed_dim=custom_config.embed_dim,
        num_layers=custom_config.num_layers,
        nhead=custom_config.nhead,
        num_classes=custom_config.num_classes,
        dim_feedforward=custom_config.dim_feedforward,
        flatter=custom_config.flatter,
        num_tokens=custom_config.num_tokens,
        activation=custom_config.activation,
        batch_first=custom_config.batch_first,
        norm_first=custom_config.norm_first,
        dropout=custom_config.dropout
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(summary(model, input_size=(256, custom_config.in_channels, custom_config.img_size, custom_config.img_size)))