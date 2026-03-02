import torch
from model import ViT
import torchvision.transforms as transforms
from PIL import Image
import sys
import os
from config import Config

# 需要根据实际任务设置类别名称
classes = ["class1", "class2", "class3"]  # 替换为实际类别名称

def load_model(
    model_config: Config.Model = Config.vit_base(),
    device: str = "cpu",
    weights_dir: str = "./weights"
):
    # 创建模型实例
    model = ViT(
        img_size=model_config.img_size,
        in_channels=model_config.in_channels,
        patch_size=model_config.patch_size,
        embed_dim=model_config.embed_dim,
        num_layers=model_config.num_layers,
        num_heads=model_config.nhead,
        mlp_dim=model_config.dim_feedforward,
        num_classes=model_config.num_classes,
        dropout=model_config.dropout
    ).to(device)
    
    # 加载预训练权重
    weights_path = model_config.get_weights_path(weights_dir)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    return model

def predict(img_path, model, device, img_size=224):
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # 添加标准化
    ])
    
    img = Image.open(img_path).convert('RGB')
    img = transform(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(img)
        pred = output.argmax(dim=1).item()
    
    return classes[pred]

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("请提供图片路径作为参数")
        sys.exit(1)
        
    img_path = sys.argv[1]
    if not os.path.exists(img_path):
        print(f"图片不存在: {img_path}") 
        sys.exit(1)
        
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_config = Config.vit_base()  # 使用基础ViT配置
    model = load_model(model_config, device)
    
    # 获取模型期望的图像尺寸
    img_size = model_config.img_size
    
    pred_class = predict(img_path, model, device, img_size)
    print(f"图片 {img_path} 的预测类别为: {pred_class}")