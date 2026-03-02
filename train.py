import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR, CosineAnnealingLR, SequentialLR
from tqdm import tqdm
import os
from config import Config
from model import ViT
from CIFAR10_loader import CIFAR10DataLoad
import matplotlib.pyplot as plt
import numpy as np

def warmup_lambda(current_step, warmup_steps, total_steps):
    if current_step < warmup_steps:
        return float(current_step) / float(max(1, warmup_steps))
    return max(0.0, float(total_steps - current_step) / float(max(1, total_steps - warmup_steps)))

def train(
    model_config: Config.Model = Config.vit_base(),
    train_config: Config.Train = Config.default_train()
):
    
    # 设备设置
    if train_config.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(train_config.device)
    print(f"使用设备: {device}")
    
    # 创建检查点目录
    os.makedirs(train_config.checkpoint_dir, exist_ok=True)
    os.makedirs(train_config.weights_dir, exist_ok=True)
    
    # 数据加载 (使用模型配置的img_size)
    print("正在加载数据...")
    train_loader, val_loader = CIFAR10DataLoad(
        root=train_config.root,
        batch_size=train_config.batch_size,
        num_workers=train_config.num_workers,
        img_size=model_config.img_size
    )
    
    # 模型实例化
    model = ViT(
        patch_size=model_config.patch_size,
        img_size=model_config.img_size,
        in_channels=model_config.in_channels,
        embed_dim=model_config.embed_dim,
        num_layers=model_config.num_layers,
        nhead=model_config.nhead,
        num_classes=model_config.num_classes,
        dim_feedforward=model_config.dim_feedforward,
        flatter=model_config.flatter,
        num_tokens=model_config.num_tokens,
        activation=model_config.activation,
        batch_first=model_config.batch_first,
        norm_first=model_config.norm_first,
        dropout=model_config.dropout
    ).to(device)
    
    criterion = nn.CrossEntropyLoss()
    
    # 优化器
    optim_params = train_config.get_optimizer_params()
    if train_config.optimizer == "adamw":
        optimizer = AdamW(model.parameters(), **optim_params)
    else:
        raise ValueError(f"不支持的优化器: {train_config.optimizer}")
    
    # 学习率调度器
    total_steps = train_config.num_epochs * len(train_loader)
    warmup_steps = int(total_steps * train_config.warmup_ratio)
    
    def warmup_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        return max(0.0, float(total_steps - step) / float(max(1, total_steps - warmup_steps)))
    
    scheduler1 = LambdaLR(optimizer, lr_lambda=warmup_lambda)
    scheduler2 = CosineAnnealingLR(optimizer, T_max=total_steps-warmup_steps, eta_min=train_config.min_lr)
    combined_scheduler = SequentialLR(optimizer, [scheduler1, scheduler2], [warmup_steps])
    
    # 训练状态跟踪
    best_val_acc = 0.0  # 改为跟踪最佳准确率
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []  # 添加准确率跟踪
    patience_counter = 0
    
    print(f"开始训练，共 {train_config.num_epochs} 个epoch")
    
    # 训练循环
    for epoch in range(train_config.num_epochs):
        # 训练阶段
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        train_progress = tqdm(
            train_loader,
            total=len(train_loader),
            desc=f'Epoch {epoch+1}/{train_config.num_epochs}',
            leave=False,
            unit='batch'
        )
        
        for batch_idx, (images, labels) in enumerate(train_progress):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=train_config.gradient_clip)
            
            optimizer.step()
            combined_scheduler.step()
            current_lr = optimizer.param_groups[0]['lr']
            
            total_loss += loss.item()
            
            # 计算训练准确率
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            train_progress.set_postfix({
                'batch_loss': f'{loss.item():.4f}',
                'avg_loss': f'{total_loss/(batch_idx+1):.4f}',
                'acc': f'{100*correct/total:.2f}%',
                'lr': f'{current_lr:.2e}'
            })
        
        # 验证阶段
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                # 计算验证准确率
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        avg_train_loss = total_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        train_acc = 100 * correct / total
        val_acc = 100 * val_correct / val_total
        
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        
        print(f'Epoch {epoch+1}/{train_config.num_epochs}')
        print(f'Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.2f}%')
        print(f'Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.2f}%')
        
        # 基于准确率保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_path = train_config.get_best_model_path()
            torch.save(model.state_dict(), best_model_path)
            patience_counter = 0
            print(f'✨ 新最佳模型! 验证准确率: {best_val_acc:.2f}%')
            print(f'💾 已保存到: {best_model_path}')
        else:
            patience_counter += 1
            print(f'⏳ 准确率未提升: {patience_counter}/{train_config.patience} epochs')
            if patience_counter >= train_config.patience:
                print("🛑 早停触发")
                break
    
    # 加载最佳模型
    best_model_path = train_config.get_best_model_path()
    model.load_state_dict(torch.load(best_model_path))
    print(f"✅ 已加载最佳模型: {best_model_path} (验证准确率: {best_val_acc:.2f}%)")
    
    return model, train_losses, val_losses, train_accs, val_accs

def plot_metrics(train_losses, val_losses, train_accs, val_accs, save_path='training_metrics.png'):
    """
    绘制训练和验证的损失曲线及准确率曲线
    
    参数:
        train_losses: 训练损失列表
        val_losses: 验证损失列表
        train_accs: 训练准确率列表
        val_accs: 验证准确率列表
        save_path: 图片保存路径
    """
    # 输入验证
    if not all([train_losses, val_losses, train_accs, val_accs]):
        raise ValueError("所有指标列表都不能为空")
    
    if len(train_losses) != len(val_losses) or len(train_losses) != len(train_accs) or len(train_losses) != len(val_accs):
        raise ValueError("所有指标列表长度必须一致")
    
    epochs = range(1, len(train_losses) + 1)
    
    # 创建包含两个子图的图形
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # ==================== 损失曲线 ====================
    # 绘制损失曲线
    ax1.plot(epochs, train_losses, 'b-', linewidth=2, label='Train Loss')
    ax1.plot(epochs, val_losses, 'r-', linewidth=2, label='Validation Loss')
    
    # 标记最佳验证损失点
    best_epoch_loss = np.argmin(val_losses) + 1
    best_loss = min(val_losses)
    ax1.scatter(best_epoch_loss, best_loss, s=100, c='red', marker='o', 
                label=f'Best Loss (Epoch {best_epoch_loss})')
    
    # 添加标签和标题
    ax1.set_xlabel('Epochs', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training and Validation Loss', fontsize=14)
    ax1.grid(True, linestyle='--', alpha=0.7)
    ax1.legend(fontsize=11)
    
    # 添加数值标注
    ax1.annotate(f'{best_loss:.4f}', 
                 xy=(best_epoch_loss, best_loss),
                 xytext=(best_epoch_loss+1, best_loss+0.05),
                 arrowprops=dict(facecolor='black', shrink=0.05, width=1.5))
    
    # ==================== 准确率曲线 ====================
    # 绘制准确率曲线
    ax2.plot(epochs, train_accs, 'b-', linewidth=2, label='Train Accuracy')
    ax2.plot(epochs, val_accs, 'r-', linewidth=2, label='Validation Accuracy')
    
    # 标记最佳验证准确率点
    best_epoch_acc = np.argmax(val_accs) + 1
    best_acc = max(val_accs)
    ax2.scatter(best_epoch_acc, best_acc, s=100, c='green', marker='o', 
                label=f'Best Acc (Epoch {best_epoch_acc})')
    
    # 添加标签和标题
    ax2.set_xlabel('Epochs', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.set_title('Training and Validation Accuracy', fontsize=14)
    ax2.grid(True, linestyle='--', alpha=0.7)
    ax2.legend(fontsize=11)
    
    # 设置y轴范围（0-100%）
    ax2.set_ylim(0, 100)
    
    # 添加数值标注
    ax2.annotate(f'{best_acc:.2f}%', 
                 xy=(best_epoch_acc, best_acc),
                 xytext=(best_epoch_acc+1, best_acc-10),
                 arrowprops=dict(facecolor='black', shrink=0.05, width=1.5))
    
    # 调整布局并保存
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    try:
        plt.show()
    except:
        pass
    plt.close()
    
    print(f"训练指标图表已保存至: {save_path}")
    print(f"最佳验证损失: {best_loss:.4f} (Epoch {best_epoch_loss})")
    print(f"最佳验证准确率: {best_acc:.2f}% (Epoch {best_epoch_acc})")
    
if __name__ == '__main__':
    _, train_losses, val_losses, train_accs, val_accs = train(
        model_config=Config.vit_base(),
        train_config=Config.cifar10_train()
    )
    plot_metrics(train_losses, val_losses, train_accs, val_accs, save_path='training_metrics.png')
    